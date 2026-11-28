import json
import math
import tempfile
import unittest
from pathlib import Path

from src.evaluation.retrieval_eval import (
    run_retrieval_evaluation,
    score_ranking,
)


def make_chunk(chunk_id):
    return {"metadata": {"chunk_id": chunk_id}}


class RetrievalMetricTests(unittest.TestCase):
    def test_fully_judged_metrics_use_binary_cutoff_and_graded_ndcg(self):
        grades = {"a": 3, "b": 1, "c": 2, "d": 0, "e": 3}
        result = score_ranking(["a", "b", "c", "d", "e"], grades, k=5)

        self.assertEqual(result["precision_at_5"], 3 / 5)
        self.assertEqual(result["precision_at_5_judged_only"], 3 / 5)
        self.assertEqual(result["recall_at_5_judged_pool"], 1.0)
        self.assertEqual(result["mrr_at_5"], 1.0)
        self.assertEqual(result["hit_rate_at_5"], 1.0)
        dcg = sum(
            (2**grade - 1) / math.log2(rank + 1)
            for rank, grade in enumerate([3, 1, 2, 0, 3], start=1)
        )
        ideal = sum(
            (2**grade - 1) / math.log2(rank + 1)
            for rank, grade in enumerate([3, 3, 2, 1, 0], start=1)
        )
        self.assertAlmostEqual(result["ndcg_at_5_judged_pool"], dcg / ideal)
        self.assertEqual(result["judged_coverage_at_5"], 1.0)

    def test_partial_judgments_keep_unknowns_unknown(self):
        result = score_ranking(
            ["unknown", "a", "background", "irrelevant", "b"],
            {"a": 3, "background": 1, "irrelevant": 0, "b": 2},
            k=5,
        )

        self.assertIsNone(result["precision_at_5"])
        self.assertEqual(result["precision_at_5_judged_only"], 2 / 4)
        self.assertIsNone(result["ndcg_at_5_judged_pool"])
        self.assertEqual(result["judged_coverage_at_5"], 4 / 5)
        self.assertEqual(result["recall_at_5_judged_pool"], 1.0)
        self.assertIsNone(result["mrr_at_5"])
        self.assertIn("unjudged result precedes", result["mrr_at_5_status"])
        self.assertEqual(result["hit_rate_at_5"], 1.0)
        self.assertEqual(result["hit_rate_at_5_status"], "available: known relevant result retrieved")

    def test_grade_one_is_background_not_binary_relevant(self):
        result = score_ranking(["background"], {"background": 1}, k=5)

        self.assertIsNone(result["recall_at_5_judged_pool"])
        self.assertIsNone(result["mrr_at_5"])
        self.assertIsNone(result["hit_rate_at_5"])
        self.assertEqual(result["precision_at_5"], 0.0)
        self.assertGreater(result["ndcg_at_5_judged_pool"], 0.0)

    def test_no_relevant_retrieved_is_zero_when_judged_pool_has_relevant(self):
        result = score_ranking(["background", "none"], {
            "background": 1, "none": 0, "positive_elsewhere": 3,
        }, k=5)

        self.assertEqual(result["precision_at_5"], 0.0)
        self.assertEqual(result["recall_at_5_judged_pool"], 0.0)
        self.assertEqual(result["mrr_at_5"], 0.0)
        self.assertEqual(result["hit_rate_at_5"], 0.0)

    def test_no_known_relevant_result_with_unjudged_chunk_is_uncertain(self):
        result = score_ranking(
            ["unknown", "judged_background"],
            {"judged_background": 1, "positive_elsewhere": 3},
            k=5,
        )

        self.assertIsNone(result["mrr_at_5"])
        self.assertIsNone(result["hit_rate_at_5"])
        self.assertIn("unjudged", result["mrr_at_5_status"])
        self.assertIn("unjudged", result["hit_rate_at_5_status"])

    def test_known_relevant_before_unjudged_chunk_has_exact_mrr(self):
        result = score_ranking(
            ["background", "relevant", "unknown"],
            {"background": 1, "relevant": 2},
            k=5,
        )

        self.assertEqual(result["mrr_at_5"], 0.5)
        self.assertEqual(result["hit_rate_at_5"], 1.0)
        self.assertIn("available", result["mrr_at_5_status"])

    def test_no_qrels_makes_metrics_unavailable(self):
        result = score_ranking(["unknown"], {}, k=5)

        for metric in (
            "precision_at_5", "precision_at_5_judged_only",
            "recall_at_5_judged_pool", "mrr_at_5",
            "ndcg_at_5_judged_pool", "hit_rate_at_5",
        ):
            self.assertIsNone(result[metric], metric)
        self.assertIn("no grade-2-or-higher", result["mrr_at_5_status"])
        self.assertIn("no grade-2-or-higher", result["hit_rate_at_5_status"])


class RetrievalRunnerTests(unittest.TestCase):
    def write_inputs(self, directory, dataset, qrels):
        dataset_path = Path(directory) / "dataset.json"
        qrels_path = Path(directory) / "qrels.json"
        output_path = Path(directory) / "output.json"
        dataset_path.write_text(json.dumps(dataset), encoding="utf-8")
        qrels_path.write_text(json.dumps({"qrels": qrels}), encoding="utf-8")
        return dataset_path, qrels_path, output_path

    def test_insufficient_evidence_metrics_are_diagnostic_and_not_aggregated(self):
        dataset = [
            {
                "question_id": "A1", "question": "answerable?",
                "answerability": "answerable_from_corpus", "split": "development",
            },
            {
                "question_id": "I1", "question": "outside coverage?",
                "answerability": "insufficient_evidence_in_searched_corpus",
                "split": "development",
            },
            {
                "question_id": "C1", "question": "ambiguous?",
                "answerability": "requires_clarification", "split": "development",
            },
        ]
        qrels = [
            {"question_id": "A1", "chunk_id": "a", "relevance_grade": 3},
            {"question_id": "I1", "chunk_id": "related", "relevance_grade": 1},
        ]
        with tempfile.TemporaryDirectory() as directory:
            dataset_path, qrels_path, output_path = self.write_inputs(
                directory, dataset, qrels
            )
            calls = []

            def retrieve(question, item, top_k):
                calls.append(item["question_id"])
                return [make_chunk("a" if item["question_id"] == "A1" else "related")]

            report = run_retrieval_evaluation(
                str(dataset_path), str(qrels_path), str(output_path),
                split="development", retrieval_fn=retrieve,
            )
            self.assertTrue(output_path.exists())

        self.assertEqual(calls, ["A1", "I1"])
        self.assertEqual(report["summary"]["answerable_question_count"], 1)
        self.assertEqual(report["summary"]["insufficient_evidence_question_count"], 1)
        self.assertEqual(report["summary"]["clarification_question_count"], 1)
        self.assertEqual(report["summary"]["metric_sample_counts"]["ndcg_at_5_judged_pool"], 1)
        insufficient = report["results"][1]
        self.assertTrue(insufficient["metric_status"].startswith("diagnostic_only"))
        self.assertEqual(insufficient["metrics"]["ndcg_at_5_judged_pool"], 1.0)
        self.assertEqual(report["results"][2]["retrieval_latency_ms"], None)

    def test_split_selection_is_independent(self):
        dataset = [
            {"question_id": "D", "question": "dev", "answerability": "answerable_from_corpus", "split": "development"},
            {"question_id": "T", "question": "test", "answerability": "answerable_from_corpus", "split": "held_out_test"},
        ]
        qrels = [
            {"question_id": qid, "chunk_id": qid, "relevance_grade": 3}
            for qid in ("D", "T")
        ]
        with tempfile.TemporaryDirectory() as directory:
            dataset_path, qrels_path, output_path = self.write_inputs(directory, dataset, qrels)
            report = run_retrieval_evaluation(
                str(dataset_path), str(qrels_path), str(output_path),
                split="held_out_test",
                retrieval_fn=lambda question, item, top_k: [make_chunk(item["question_id"])],
            )
        self.assertEqual([item["question_id"] for item in report["results"]], ["T"])

    def test_retrieval_records_ranked_ids_latency_and_unjudged_state(self):
        dataset = [{
            "question_id": "Q", "question": "q", "answerability": "answerable_from_corpus",
            "split": "development",
        }]
        qrels = [{"question_id": "Q", "chunk_id": "known", "relevance_grade": 3}]
        with tempfile.TemporaryDirectory() as directory:
            dataset_path, qrels_path, output_path = self.write_inputs(directory, dataset, qrels)
            report = run_retrieval_evaluation(
                str(dataset_path), str(qrels_path), str(output_path),
                retrieval_fn=lambda question, item, top_k: [
                    make_chunk("unjudged"), make_chunk("known")
                ],
            )
        record = report["results"][0]
        self.assertEqual(record["retrieved_chunk_ids"], ["unjudged", "known"])
        self.assertEqual(record["retrieved_ranking"][0]["judgment_status"], "unjudged")
        self.assertIsNotNone(record["retrieval_latency_ms"])
        self.assertIsNone(record["metrics"]["precision_at_5"])
        self.assertIsNone(record["metrics"]["mrr_at_5"])
        self.assertEqual(record["metrics"]["hit_rate_at_5"], 1.0)
        self.assertIn("unjudged result precedes", record["metric_availability"]["mrr_at_5"])
        self.assertEqual(report["summary"]["metric_sample_counts"]["mrr_at_5"], 0)
        self.assertEqual(report["summary"]["metric_sample_counts"]["hit_rate_at_5"], 1)

    def test_query_without_qrels_is_recorded_but_not_scored(self):
        dataset = [{
            "question_id": "Q", "question": "q",
            "answerability": "answerable_from_corpus", "split": "development",
        }]
        with tempfile.TemporaryDirectory() as directory:
            dataset_path, qrels_path, output_path = self.write_inputs(
                directory, dataset, []
            )
            report = run_retrieval_evaluation(
                str(dataset_path), str(qrels_path), str(output_path),
                retrieval_fn=lambda question, item, top_k: [make_chunk("unjudged")],
            )
        record = report["results"][0]
        self.assertEqual(record["metric_status"], "unavailable: no qrels for question")
        for metric in (
            "precision_at_5", "precision_at_5_judged_only",
            "recall_at_5_judged_pool", "mrr_at_5",
            "ndcg_at_5_judged_pool", "hit_rate_at_5",
        ):
            self.assertIsNone(record["metrics"][metric], metric)


if __name__ == "__main__":
    unittest.main()
