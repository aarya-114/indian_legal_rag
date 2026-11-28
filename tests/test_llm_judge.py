import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from src.evaluation.answer_eval_runner import run_answer_evaluation
from src.evaluation.llm_judge import JUDGE_DIMENSIONS, evaluate_with_groq_judge


def valid_content():
    return json.dumps({
        name: {"score": 3, "reason": f"Evidence-based estimate for {name}."}
        for name in JUDGE_DIMENSIONS
    })


def response(content, finish_reason="stop"):
    return types.SimpleNamespace(choices=[types.SimpleNamespace(
        finish_reason=finish_reason,
        message=types.SimpleNamespace(content=content),
    )])


def fake_rag(answer="Answer [Source 1]"):
    return {
        "answer": answer,
        "sources": [{
            "source_id": "1", "title": "Example judgment", "court": "High Court",
            "year": "2020", "url": "https://court.example/case",
        }],
        "_evaluation_context": {
            "chunks": [{"chunk_id": "judgment_1_chunk_0001", "text": "The evidence passage."}],
            "sources": [{
                "source_id": "1", "judgment_id": "judgment_1",
                "chunk_ids": ["judgment_1_chunk_0001"],
                "doc_url": "https://court.example/case",
            }],
        },
    }


class LLMJudgeTests(unittest.TestCase):
    def invoke(self, content, *, finish_reason="stop", env=None, answer="Answer [Source 1]", chunks=None):
        create = Mock(return_value=response(content, finish_reason))
        fake_client = types.SimpleNamespace(chat=types.SimpleNamespace(
            completions=types.SimpleNamespace(create=create),
        ))
        factory = Mock(return_value=fake_client)
        result = evaluate_with_groq_judge(
            "Question", answer,
            fake_rag()["_evaluation_context"]["chunks"] if chunks is None else chunks,
            fake_rag(answer), client_factory=factory,
            environ=env or {
                "GROQ_JUDGE_API_KEY": "judge-dummy", "GROQ_JUDGE_MODEL": "configured-judge",
                "LLM_REQUEST_TIMEOUT_SECONDS": "17",
            },
        )
        return result, factory, create

    def test_valid_json_returns_all_five_scores_and_uses_bounded_same_execution_evidence(self):
        result, factory, create = self.invoke(valid_content())
        self.assertEqual(result["judge_status"], "available")
        self.assertEqual(result["judge_model"], "configured-judge")
        self.assertEqual(result["judge_scores"], {name: 3 for name in JUDGE_DIMENSIONS})
        factory.assert_called_once_with(
            api_key="judge-dummy", base_url="https://api.groq.com/openai/v1", timeout=17.0,
        )
        kwargs = create.call_args.kwargs
        self.assertEqual(kwargs["model"], "configured-judge")
        payload = json.loads(kwargs["messages"][1]["content"])
        self.assertEqual(payload["retrieved_evidence"][0]["passage"], "The evidence passage.")
        self.assertEqual(payload["retrieved_evidence"][0]["source"]["source_id"], "1")
        self.assertEqual(payload["source_records"][0]["url"], "https://court.example/case")

    def test_invalid_json_missing_dimensions_and_invalid_scores_are_rejected(self):
        cases = [
            "not json",
            json.dumps({"answer_relevance": {"score": 2, "reason": "partial"}}),
            json.dumps({
                name: {"score": 5 if name == "correctness" else 3, "reason": "reason"}
                for name in JUDGE_DIMENSIONS
            }),
            json.dumps({
                name: {"score": 2, "reason": " " if name == "faithfulness" else "reason"}
                for name in JUDGE_DIMENSIONS
            }),
        ]
        for content in cases:
            with self.subTest(content=content[:30]):
                result, _, _ = self.invoke(content)
                self.assertEqual(result["judge_status"], "failed")
                self.assertTrue(all(value is None for value in result["judge_scores"].values()))

    def test_truncated_and_empty_model_responses_are_failed_not_zero(self):
        for content, finish_reason in ((valid_content(), "length"), ("", "stop")):
            with self.subTest(finish_reason=finish_reason):
                result, _, _ = self.invoke(content, finish_reason=finish_reason)
                self.assertEqual(result["judge_status"], "failed")
                self.assertEqual(set(result["judge_scores"].values()), {None})

    def test_missing_credentials_or_model_and_missing_evidence_are_unavailable(self):
        cases = [
            ({"GROQ_JUDGE_MODEL": "model"}, [
                {"chunk_id": "c1", "text": "evidence"}
            ], "No judge credential"),
            ({"GROQ_JUDGE_API_KEY": "key"}, [
                {"chunk_id": "c1", "text": "evidence"}
            ], "GROQ_JUDGE_MODEL"),
            ({"GROQ_JUDGE_API_KEY": "key", "GROQ_JUDGE_MODEL": "model"}, [], "No usable retrieved passage"),
        ]
        for env, chunks, expected_reason in cases:
            with self.subTest(expected_reason=expected_reason):
                result, factory, _ = self.invoke(valid_content(), env=env, chunks=chunks)
                self.assertEqual(result["judge_status"], "unavailable")
                self.assertIn(expected_reason, result["judge_failure_reason"])
                self.assertTrue(all(value is None for value in result["judge_scores"].values()))
                factory.assert_not_called()

    def test_judge_key_falls_back_to_normal_groq_key_without_exposing_it(self):
        result, factory, _ = self.invoke(valid_content(), env={
            "GROQ_API_KEY": "normal-dummy", "GROQ_JUDGE_MODEL": "configured-judge",
        })
        factory.assert_called_once()
        self.assertEqual(factory.call_args.kwargs["api_key"], "normal-dummy")
        self.assertNotIn("normal-dummy", json.dumps(result))

    def test_default_client_initialization_is_lazy_and_uses_judge_configuration(self):
        create = Mock(return_value=response(valid_content()))
        client = types.SimpleNamespace(chat=types.SimpleNamespace(
            completions=types.SimpleNamespace(create=create),
        ))
        openai_module = types.ModuleType("openai")
        openai_module.OpenAI = Mock(return_value=client)
        with patch.dict(sys.modules, {"openai": openai_module}):
            result = evaluate_with_groq_judge(
                "Question", "Answer", fake_rag()["_evaluation_context"]["chunks"], fake_rag(),
                environ={
                    "GROQ_JUDGE_API_KEY": "separate-dummy",
                    "GROQ_JUDGE_MODEL": "configured-model",
                    "LLM_REQUEST_TIMEOUT_SECONDS": "11",
                },
            )
        self.assertEqual(result["judge_status"], "available")
        openai_module.OpenAI.assert_called_once_with(
            api_key="separate-dummy", base_url="https://api.groq.com/openai/v1", timeout=11.0,
        )

    def test_provider_failure_and_timeout_return_null_scores(self):
        for exc in (RuntimeError("sensitive provider body"), TimeoutError("sensitive timeout body")):
            client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(
                create=Mock(side_effect=exc),
            )))
            result = evaluate_with_groq_judge(
                "Question", "Answer", fake_rag()["_evaluation_context"]["chunks"], fake_rag(),
                client_factory=Mock(return_value=client),
                environ={"GROQ_JUDGE_API_KEY": "dummy", "GROQ_JUDGE_MODEL": "model"},
            )
            self.assertEqual(result["judge_status"], "failed")
            self.assertTrue(all(value is None for value in result["judge_scores"].values()))
            self.assertNotIn("sensitive", json.dumps(result))

    def test_evaluation_runner_continues_after_one_question_judge_failure_and_aggregates_samples(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "dataset.json"
            output = Path(directory) / "report.json"
            dataset.write_text(json.dumps([
                {"question_id": "Q1", "split": "development", "question": "one"},
                {"question_id": "Q2", "split": "development", "question": "two"},
            ]), encoding="utf-8")
            calls = []

            def query_fn(question, retriever, top_k):
                calls.append(question)
                return fake_rag()

            judge_calls = []

            def judge_fn(**kwargs):
                judge_calls.append(kwargs["question"])
                if kwargs["question"] == "one":
                    raise TimeoutError("raw timeout details")
                return {
                    "judge_provider": "groq", "judge_model": "mock-model",
                    "judge_status": "available",
                    "judge_scores": {name: 4 for name in JUDGE_DIMENSIONS},
                    "judge_explanations": {name: "mock estimate" for name in JUDGE_DIMENSIONS},
                    "judge_failure_reason": None,
                }

            report = run_answer_evaluation(
                dataset_path=str(dataset), metadata_path="", output_path=str(output),
                split="development", retriever=object(), query_fn=query_fn,
                judge_fn=judge_fn, llm_judge=True, delay_seconds=0,
            )
        self.assertEqual(calls, ["one", "two"])
        self.assertEqual(judge_calls, ["one", "two"])
        self.assertEqual([row["judge_status"] for row in report["results"]], ["failed", "available"])
        self.assertEqual(report["judge"]["aggregate_all_selected"]["correctness"]["mean"], 4.0)
        self.assertEqual(report["judge"]["aggregate_all_selected"]["correctness"]["successful_count"], 1)
        self.assertEqual(report["judge"]["aggregate_all_selected"]["correctness"]["failed_count"], 1)
        self.assertNotIn("raw timeout", json.dumps(report))


if __name__ == "__main__":
    unittest.main()
