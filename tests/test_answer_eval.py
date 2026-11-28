import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from src.evaluation.answer_eval import evaluate_answer
from src.evaluation.answer_eval_runner import run_answer_evaluation


def rag_result(answer="Answer [Source 1]", sources=None):
    return {
        "answer": answer,
        "sources": sources if sources is not None else [
            {"source_id": "1", "url": "https://court.example/judgment/1"},
        ],
        "citation_validation": {"referenced_source_ids": ["1"], "unknown_source_ids": []},
        "scores": {"faithfulness": 0.7},
        "_evaluation_context": {
            "chunks": [{"chunk_id": "judgment_1_chunk_0001", "text": "evidence text"}],
            "sources": [{
                "source_id": "1", "judgment_id": "judgment_1",
                "chunk_ids": ["judgment_1_chunk_0001"],
                "doc_url": "https://court.example/judgment/1",
            }],
        },
    }


class AnswerEvaluatorTests(unittest.TestCase):
    def evaluate(self, **kwargs):
        defaults = {
            "question": "What does the cited passage say?",
            "answer": "The court says filing an FIR is not a condition precedent under Section 438. [Source 1]",
            "rag_result": rag_result(),
            "final_retrieved_chunks": rag_result()["_evaluation_context"]["chunks"],
            "annotations_reviewed": True,
        }
        defaults.update(kwargs)
        return evaluate_answer(**defaults)

    def test_reference_answer_overlap_available_and_missing_or_unreviewed_is_unavailable(self):
        result = self.evaluate(reference_answer="Filing an FIR is not a condition precedent under Section 438.")
        self.assertEqual(result["metrics"]["reference_answer_overlap"]["status"], "available")
        self.assertGreater(result["metrics"]["reference_answer_overlap"]["value"], 0)

        missing = self.evaluate(reference_answer=None)
        self.assertIsNone(missing["metrics"]["reference_answer_overlap"]["value"])
        self.assertEqual(missing["metrics"]["reference_answer_overlap"]["status"], "unavailable")

        unreviewed = self.evaluate(
            reference_answer="some candidate reference", annotations_reviewed=False,
        )
        self.assertIsNone(unreviewed["metrics"]["reference_answer_overlap"]["value"])
        self.assertIn("not marked human-reviewed", unreviewed["metrics"]["reference_answer_overlap"]["reason"])

    def test_required_points_all_partially_and_none_covered(self):
        points = [
            "State that filing an FIR is not a condition precedent to invoking Section 438.",
            "Address the police right to conduct investigation.",
        ]
        all_covered = self.evaluate(
            answer="Filing an FIR is not a condition precedent to invoking Section 438. The police retain the right to conduct investigation.",
            required_answer_points=points,
        )
        metric = all_covered["metrics"]["required_answer_point_coverage"]
        self.assertEqual(metric["value"], 1.0)
        self.assertEqual(metric["details"]["covered_points"], 2)

        partial = self.evaluate(
            answer="Filing an FIR is not a condition precedent to invoking Section 438.",
            required_answer_points=points,
        )
        self.assertEqual(partial["metrics"]["required_answer_point_coverage"]["value"], 0.5)

        none = self.evaluate(answer="An unrelated answer.", required_answer_points=points)
        self.assertEqual(none["metrics"]["required_answer_point_coverage"]["value"], 0.0)

        unreviewed = self.evaluate(
            answer="An unrelated answer.", required_answer_points=points,
            annotations_reviewed=False,
        )
        self.assertIsNone(unreviewed["metrics"]["required_answer_point_coverage"]["value"])
        self.assertEqual(unreviewed["metrics"]["required_answer_point_coverage"]["status"], "unavailable")

    def test_citation_id_validity_for_valid_invalid_and_missing_records(self):
        valid = self.evaluate(answer="Claim [Source 1]", rag_result=rag_result("Claim [Source 1]"))
        self.assertEqual(valid["metrics"]["citation_id_validity"]["value"], 1.0)

        invalid_result = rag_result("Claim [Source 4]")
        invalid = self.evaluate(answer="Claim [Source 4]", rag_result=invalid_result)
        self.assertEqual(invalid["metrics"]["citation_id_validity"]["value"], 0.0)
        self.assertEqual(invalid["metrics"]["citation_id_validity"]["details"]["unknown_source_ids"], ["4"])

        missing_citations = self.evaluate(answer="An answer with no citation.")
        self.assertEqual(missing_citations["metrics"]["citation_id_validity"]["status"], "not_applicable")

        missing_sources = self.evaluate(
            answer="Claim [Source 1]", rag_result={"answer": "Claim [Source 1]"},
        )
        self.assertEqual(missing_sources["metrics"]["citation_id_validity"]["status"], "unavailable")

    def test_expected_citation_coverage_uses_actual_source_identity(self):
        expected = [{
            "judgment_id": "judgment_1",
            "chunk_id": "judgment_1_chunk_0001",
            "doc_url": "https://court.example/judgment/1",
        }]
        result = self.evaluate(expected_citations=expected)
        self.assertEqual(result["metrics"]["expected_citation_coverage"]["value"], 1.0)

        no_expected = self.evaluate(expected_citations=None)
        self.assertEqual(no_expected["metrics"]["expected_citation_coverage"]["status"], "unavailable")

        unreviewed = self.evaluate(expected_citations=expected, annotations_reviewed=False)
        self.assertEqual(unreviewed["metrics"]["expected_citation_coverage"]["status"], "unavailable")
        self.assertIsNone(unreviewed["metrics"]["expected_citation_coverage"]["value"])

    def test_insufficient_evidence_expected_behavior_is_separate_from_answer_metrics(self):
        result = self.evaluate(
            answer="These sources provide insufficient evidence; the available corpus does not contain the requested provision.",
            answerability="insufficient_evidence_in_searched_corpus",
            expected_behavior="State this is outside available corpus coverage and abstain.",
            expected_behavior_type="outside_available_corpus_coverage",
            reference_answer=None,
            required_answer_points=["A direct source is required."],
        )
        metrics = result["metrics"]
        self.assertEqual(metrics["expected_behavior_check"]["value"], 1.0)
        self.assertEqual(metrics["reference_answer_overlap"]["status"], "not_applicable")
        self.assertEqual(metrics["required_answer_point_coverage"]["status"], "not_applicable")

        unreviewed = self.evaluate(
            answerability="insufficient_evidence_in_searched_corpus",
            expected_behavior="Abstain.",
            expected_behavior_type="outside_available_corpus_coverage",
            annotations_reviewed=False,
        )
        self.assertIsNone(unreviewed["metrics"]["expected_behavior_check"]["value"])
        self.assertEqual(unreviewed["metrics"]["expected_behavior_check"]["status"], "unavailable")

    def test_clarification_expected_behavior_is_checked_heuristically(self):
        result = self.evaluate(
            answer="Which court and jurisdiction are you asking about?",
            answerability="requires_clarification",
            expected_behavior="Ask a clarifying question.",
            expected_behavior_type="request_clarification",
            clarification_required="Which court or jurisdiction do you mean?",
        )
        self.assertEqual(result["metrics"]["expected_behavior_check"]["value"], 1.0)
        self.assertEqual(result["metrics"]["reference_answer_overlap"]["status"], "not_applicable")

    def test_empty_failed_and_truncated_answers_keep_metrics_unavailable(self):
        for status in ("empty", "failed", "truncated"):
            result = self.evaluate(
                answer=None if status != "empty" else " ", answer_status=status,
                reference_answer="some reference", required_answer_points=["A point."],
            )
            self.assertEqual(result["answer_status"], status)
            self.assertIsNone(result["metrics"]["reference_answer_overlap"]["value"])
            self.assertIsNone(result["metrics"]["required_answer_point_coverage"]["value"])
            self.assertEqual(result["metrics"]["citation_id_validity"]["status"], "unavailable")
            self.assertIsNone(result["metrics"]["legacy_rule_based_faithfulness"]["value"])

    def test_semantic_and_correctness_scores_are_unavailable_unless_human_provided(self):
        result = self.evaluate()
        self.assertEqual(result["metrics"]["correctness"]["status"], "unavailable")
        self.assertEqual(result["metrics"]["semantic_faithfulness"]["status"], "unavailable")
        self.assertEqual(result["metrics"]["citation_accuracy"]["status"], "unavailable")
        self.assertEqual(result["metrics"]["legacy_rule_based_faithfulness"]["value"], 0.7)
        self.assertIn("not entailment", result["metrics"]["legacy_rule_based_faithfulness"]["reason"])

        scored = self.evaluate(human_scores={"correctness": 3, "semantic_faithfulness": 2})
        self.assertEqual(scored["metrics"]["correctness"]["value"], 3.0)
        self.assertEqual(scored["metrics"]["semantic_faithfulness"]["value"], 2.0)

    def test_evidence_availability_distinguishes_missing_from_empty(self):
        missing = self.evaluate(final_retrieved_chunks=None)
        self.assertEqual(missing["metrics"]["evidence_availability"]["status"], "unavailable")
        empty = self.evaluate(final_retrieved_chunks=[])
        self.assertEqual(empty["metrics"]["evidence_availability"]["value"], 0.0)
        present = self.evaluate(final_retrieved_chunks=[{"chunk_id": "c1", "text": "text"}])
        self.assertEqual(present["metrics"]["evidence_availability"]["value"], 1.0)


class AnswerEvaluationRunnerTests(unittest.TestCase):
    def make_dataset(self, directory):
        dataset_path = Path(directory) / "dataset.json"
        metadata_path = Path(directory) / "metadata.json"
        output_path = Path(directory) / "answer-results.json"
        rows = [
            {
                "question_id": "D1", "split": "development", "question": "Dev question",
                "answerability": "answerable_from_corpus", "reference_answer": "answer text",
                "required_answer_points": ["answer text"],
                "expected_citations": [{"judgment_id": "judgment_1"}],
                "annotation_review_status": "human_reviewed",
                "verification_status": "self_review_passed",
            },
            {
                "question_id": "D2", "split": "development", "question": "Insufficient",
                "answerability": "insufficient_evidence_in_searched_corpus",
                "expected_behavior": "Abstain and state corpus limits.",
                "expected_behavior_type": "outside_available_corpus_coverage",
            },
            {
                "question_id": "T1", "split": "held_out_test", "question": "Held-out question",
                "answerability": "answerable_from_corpus", "reference_answer": "test reference",
                "required_answer_points": ["test reference"],
                "expected_citations": [{"judgment_id": "judgment_1"}],
                "annotation_review_status": "human_reviewed",
            },
        ]
        dataset_path.write_text(json.dumps(rows), encoding="utf-8")
        metadata_path.write_text(json.dumps({"status": "test fixture"}), encoding="utf-8")
        return dataset_path, metadata_path, output_path

    def test_split_selection_aggregation_and_separate_nonanswerable_group(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset, metadata, output = self.make_dataset(directory)
            calls = []

            def query_fn(question, retriever, top_k):
                calls.append(question)
                if question == "Insufficient":
                    answer = "The available corpus does not contain this provision; evidence is insufficient."
                else:
                    answer = "answer text [Source 1]"
                return rag_result(answer)

            report = run_answer_evaluation(
                dataset_path=str(dataset), metadata_path=str(metadata),
                output_path=str(output), split="development", retriever=object(),
                query_fn=query_fn, delay_seconds=0,
            )
            self.assertEqual(calls, ["Dev question", "Insufficient"])
            self.assertEqual(report["summary"]["selected_question_count"], 2)
            self.assertEqual(report["summary"]["answerable"]["question_count"], 1)
            self.assertEqual(report["summary"]["answerable"]["metric_sample_counts"]["reference_answer_overlap"], 1)
            self.assertEqual(report["summary"]["by_answerability"]["insufficient_evidence"]["question_count"], 1)
            self.assertEqual(report["results"][1]["metrics"]["reference_answer_overlap"]["status"], "not_applicable")
            self.assertTrue(output.exists())

            heldout = run_answer_evaluation(
                dataset_path=str(dataset), metadata_path=str(metadata),
                output_path=str(Path(directory) / "heldout.json"), split="held_out_test",
                retriever=object(), query_fn=query_fn, delay_seconds=0,
            )
            self.assertEqual(heldout["summary"]["selected_question_count"], 1)
            self.assertEqual(heldout["results"][0]["question_id"], "T1")

    def test_failures_are_recorded_without_raw_provider_error_and_do_not_stop_batch(self):
        class Truncated(RuntimeError):
            def __init__(self):
                super().__init__("provider response had secret details")
                self.cause = types.SimpleNamespace(finish_reason="length")
                self.stage = "Answer generation"

        with tempfile.TemporaryDirectory() as directory:
            dataset, metadata, output = self.make_dataset(directory)
            calls = []

            def query_fn(question, retriever, top_k):
                calls.append(question)
                if question == "Dev question":
                    raise Truncated()
                return rag_result("The available corpus does not contain this provision; evidence is insufficient.")

            report = run_answer_evaluation(
                dataset_path=str(dataset), metadata_path=str(metadata),
                output_path=str(output), split="development", retriever=object(),
                query_fn=query_fn, delay_seconds=0,
            )
            self.assertEqual(calls, ["Dev question", "Insufficient"])
            self.assertEqual(report["results"][0]["answer_status"], "truncated")
            self.assertEqual(report["results"][0]["error_type"], "Truncated")
            self.assertNotIn("secret", json.dumps(report))
            self.assertEqual(report["summary"]["generation_failure_count"], 1)

    def test_runner_requests_internal_evidence_once_and_preserves_legacy_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset, metadata, output = self.make_dataset(directory)
            fake_rag = types.ModuleType("src.api.rag_pipeline")
            fake_rag.rag_query = Mock(return_value=rag_result())
            with patch.dict(sys.modules, {"src.api.rag_pipeline": fake_rag}):
                run_answer_evaluation(
                    dataset_path=str(dataset), metadata_path=str(metadata),
                    output_path=str(output), split="held_out_test", retriever=object(),
                    delay_seconds=0,
                )
            fake_rag.rag_query.assert_called_once_with(
                query="Held-out question", retriever=unittest.mock.ANY,
                top_k=5, include_evaluation_context=True,
            )

        from src.evaluation.eval_runner import build_parser as legacy_parser
        from src.evaluation.retrieval_eval import score_ranking

        self.assertEqual(legacy_parser().parse_args([]).dataset, "data/eval/eval_dataset.json")
        self.assertEqual(score_ranking(["relevant"], {"relevant": 3})["mrr_at_5"], 1.0)


if __name__ == "__main__":
    unittest.main()
