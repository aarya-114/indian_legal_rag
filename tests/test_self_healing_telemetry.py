import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


# This focused test exercises orchestration without loading models or retrieval
# dependencies. It does not replace the self-heal/relevance logic under test.
dotenv = types.ModuleType("dotenv")
dotenv.load_dotenv = lambda: None
sys.modules.setdefault("dotenv", dotenv)

openai = types.ModuleType("openai")
openai.OpenAI = Mock(return_value=Mock())
sys.modules.setdefault("openai", openai)
openai = sys.modules["openai"]

retrieval = types.ModuleType("src.retrieval.hybrid_retriever")
retrieval.HybridRetriever = object
retrieval.print_results = lambda *args, **kwargs: None
sys.modules.setdefault("src.retrieval.hybrid_retriever", retrieval)
os.environ["GROQ_API_KEY"] = "test-key"
os.environ["LLM_REQUEST_TIMEOUT_SECONDS"] = "37"
os.environ["LLM_MAX_OUTPUT_TOKENS"] = "1024"
os.environ["LLM_MAX_REWRITE_TOKENS"] = "2048"
os.environ.setdefault("LLM_MODEL", "test-model")

from src.api import rag_pipeline
from src.evaluation.eval_runner import run_evaluation


def chunk(score):
    return {
        "text": "Test judgment",
        "metadata": {
            "judgment_title": "Test case", "court_type": "HC",
            "year": "2024", "case_type": "General", "doc_url": "",
        },
        "rerank_score": score,
    }


class SequenceRetriever:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = 0
        self.requests = []

    def retrieve(self, **kwargs):
        self.calls += 1
        self.requests.append(kwargs)
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


class SelfHealingTelemetryTests(unittest.TestCase):
    def test_shared_groq_client_uses_configured_timeout(self):
        openai.OpenAI.assert_called_once_with(
            api_key="test-key",
            base_url="https://api.groq.com/openai/v1",
            timeout=37.0,
        )


    def run_query(self, retriever, rewrite):
        rewrite_patch = (
            {"side_effect": rewrite}
            if isinstance(rewrite, BaseException)
            else {"return_value": rewrite}
        )
        with (
            patch.object(rag_pipeline, "rewrite_query", **rewrite_patch),
            patch.object(rag_pipeline, "generate_answer", return_value="Answer"),
            patch.object(rag_pipeline, "score_faithfulness", return_value=0.8),
        ):
            return rag_pipeline.rag_query("A legal question", retriever)

    def test_successful_retry_is_reported_as_recovery(self):
        retriever = SequenceRetriever([chunk(-1)], [chunk(2)])
        result = self.run_query(retriever, "rewritten question")

        self.assertEqual(retriever.calls, 2)
        self.assertEqual(result["scores"]["relevance"], 0.6)
        self.assertEqual(result["metadata"]["rewrite_attempted"], True)
        self.assertEqual(result["metadata"]["retry_attempted"], True)
        self.assertEqual(result["metadata"]["self_healed"], True)

    def test_query_result_includes_rewrite_and_case_filter_diagnostics(self):
        retriever = SequenceRetriever([chunk(-1)], [chunk(2)])
        with (
            patch.object(rag_pipeline, "rewrite_query", return_value="rewritten bail question"),
            patch.object(rag_pipeline, "generate_answer", return_value="Answer"),
            patch.object(rag_pipeline, "score_faithfulness", return_value=0.8),
        ):
            result = rag_pipeline.rag_query(
                "What bail conditions apply to an accused person?", retriever,
            )

        metadata = result["metadata"]
        self.assertEqual(metadata["rewritten_query"], "rewritten bail question")
        self.assertEqual(metadata["initial_chunk_ids"], [None])
        self.assertEqual(metadata["final_chunk_ids"], [None])
        self.assertEqual(metadata["case_type_filter"]["initial_status"], "applied_inferred")
        self.assertEqual(metadata["case_type_filter"]["retry_status"], "removed_inferred")
        self.assertTrue(metadata["retry_succeeded"])
        rewrite_trace = result["execution_trace"]["rewrite"]
        self.assertEqual(rewrite_trace["attempted"], True)
        self.assertEqual(rewrite_trace["provider_succeeded"], True)
        self.assertEqual(rewrite_trace["changed"], True)
        self.assertEqual(rewrite_trace["validation_status"], "accepted")
        self.assertEqual(rewrite_trace["retry_executed"], True)
        self.assertEqual(rewrite_trace["retrieval_outcome"], "completed")

    def test_unchanged_rewrite_is_valid_but_not_reported_as_changed(self):
        retriever = SequenceRetriever([chunk(-1)], [chunk(2)])
        result = self.run_query(retriever, "A legal question")
        rewrite_trace = result["execution_trace"]["rewrite"]
        self.assertTrue(rewrite_trace["provider_succeeded"])
        self.assertEqual(rewrite_trace["validation_status"], "accepted")
        self.assertFalse(rewrite_trace["changed"])
        self.assertEqual(rewrite_trace["rewritten_query"], "A legal question")
        self.assertTrue(rewrite_trace["retry_executed"])
        self.assertEqual(rewrite_trace["retrieval_outcome"], "completed")

    def test_valid_changed_rewrite_reports_change_without_claiming_improvement(self):
        retriever = SequenceRetriever([chunk(-1)], [chunk(1)])
        with (
            patch.object(rag_pipeline, "rewrite_query", return_value="What is bail process?"),
            patch.object(rag_pipeline, "score_relevance", side_effect=[0.45, 0.45]),
            patch.object(rag_pipeline, "generate_answer", return_value="Answer"),
            patch.object(rag_pipeline, "score_faithfulness", return_value=0.8),
        ):
            result = rag_pipeline.rag_query("What is the bail process?", retriever)
        trace = result["execution_trace"]["rewrite"]
        self.assertTrue(trace["provider_succeeded"])
        self.assertTrue(trace["changed"])
        self.assertEqual(trace["validation_status"], "accepted")
        self.assertEqual(trace["retrieval_outcome"], "completed")
        self.assertFalse(result["metadata"]["self_healed"])

    def test_rewrite_validation_rejection_falls_back_to_original_and_retries(self):
        response = types.SimpleNamespace(choices=[types.SimpleNamespace(
            message=types.SimpleNamespace(content="What is bail under CrPC?", refusal=None),
            finish_reason="stop",
        )])
        client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(
            create=Mock(return_value=response),
        )))
        retriever = SequenceRetriever([chunk(-1)], [chunk(2)])
        with (
            patch.object(rag_pipeline, "groq_client", client),
            patch.object(rag_pipeline, "generate_answer", return_value="Answer"),
            patch.object(rag_pipeline, "score_faithfulness", return_value=0.8),
        ):
            result = rag_pipeline.rag_query("What is bail?", retriever)
        trace = result["execution_trace"]["rewrite"]
        self.assertTrue(trace["provider_succeeded"])
        self.assertEqual(trace["validation_status"], "rejected")
        self.assertIsNone(trace["rewritten_query"])
        self.assertEqual(retriever.requests[1]["query"], "What is bail?")
        self.assertEqual(trace["retrieval_outcome"], "completed")

    def test_rewrite_provider_failure_is_distinct_from_validation_failure(self):
        retriever = SequenceRetriever([chunk(-1)], [chunk(2)])
        client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(
            create=Mock(side_effect=TimeoutError("provider timeout")),
        )))
        with (
            patch.object(rag_pipeline, "groq_client", client),
            patch.object(rag_pipeline, "generate_answer", return_value="Answer"),
            patch.object(rag_pipeline, "score_faithfulness", return_value=0.8),
        ):
            result = rag_pipeline.rag_query("What is bail?", retriever)
        trace = result["execution_trace"]["rewrite"]
        self.assertFalse(trace["provider_succeeded"])
        self.assertEqual(trace["validation_status"], "not_run")
        self.assertTrue(trace["retry_executed"])
        self.assertEqual(retriever.requests[1]["query"], "What is bail?")

    def test_answer_generation_accepts_complete_and_rejects_truncated_output(self):
        good_response = types.SimpleNamespace(
            id="answer-ok",
            choices=[types.SimpleNamespace(
                message=types.SimpleNamespace(content="Grounded legal answer", refusal=None),
                finish_reason="stop",
            )],
        )
        client = types.SimpleNamespace(
            chat=types.SimpleNamespace(
                completions=types.SimpleNamespace(create=Mock(return_value=good_response)),
            ),
        )
        source_chunk = chunk(1)
        with patch.object(rag_pipeline, "groq_client", client):
            answer = rag_pipeline.generate_answer(
                "A legal question", [source_chunk], {"detected_intent": "General"},
            )
        self.assertEqual(answer, "Grounded legal answer")
        request = client.chat.completions.create.call_args.kwargs
        self.assertEqual(request["model"], rag_pipeline.LLM_MODEL)
        self.assertEqual(rag_pipeline.LLM_MAX_OUTPUT_TOKENS, 1024)
        self.assertEqual(rag_pipeline.LLM_MAX_REWRITE_TOKENS, 2048)
        self.assertEqual(
            request["max_completion_tokens"],
            rag_pipeline.LLM_MAX_OUTPUT_TOKENS,
        )
        self.assertEqual(request["reasoning_effort"], "low")
        self.assertIn("no more than 400 words", request["messages"][0]["content"])

        truncated_response = types.SimpleNamespace(
            id="answer-truncated",
            choices=[types.SimpleNamespace(
                message=types.SimpleNamespace(content="Partial answer", refusal=None),
                finish_reason="length",
            )],
        )
        client.chat.completions.create.return_value = truncated_response
        with patch.object(rag_pipeline, "groq_client", client):
            with self.assertRaises(rag_pipeline.LLMResponseError) as caught:
                rag_pipeline.generate_answer(
                    "A legal question", [source_chunk], {"detected_intent": "General"},
                )
        self.assertEqual(caught.exception.finish_reason, "length")

    def test_rag_query_preserves_truncation_as_generation_failure(self):
        retriever = SequenceRetriever([chunk(1)])
        truncated = rag_pipeline.LLMResponseError(
            "token limit reached", finish_reason="length",
        )
        with patch.object(rag_pipeline, "generate_answer", side_effect=truncated):
            with self.assertRaises(rag_pipeline.RAGGenerationError) as caught:
                rag_pipeline.rag_query("A legal question", retriever)

        self.assertEqual(caught.exception.stage, "Answer generation")
        self.assertEqual(caught.exception.cause.finish_reason, "length")
        self.assertEqual(caught.exception.relevance_score, 0.55)

    def test_rag_query_wraps_provider_timeout_as_generation_failure(self):
        retriever = SequenceRetriever([chunk(1)])
        client = types.SimpleNamespace(
            chat=types.SimpleNamespace(
                completions=types.SimpleNamespace(
                    create=Mock(side_effect=TimeoutError("provider timed out")),
                ),
            ),
        )
        with patch.object(rag_pipeline, "groq_client", client):
            with self.assertRaises(rag_pipeline.RAGGenerationError) as caught:
                rag_pipeline.rag_query("A legal question", retriever)

        self.assertEqual(caught.exception.stage, "Answer generation")
        self.assertIsInstance(caught.exception.cause, TimeoutError)
        self.assertFalse(caught.exception.retry_attempted)

    def test_missing_or_non_numeric_optional_retrieval_timings_default_to_zero(self):
        retriever = Mock()
        retriever.retrieve.return_value = [chunk(1)]
        retriever.get_stage_timings.return_value = Mock()

        result = self.run_query(retriever, None)

        timings = result["metadata"]["timings_ms"]
        for stage in (
            "initial_dense_retrieval_ms",
            "initial_sparse_retrieval_ms",
            "initial_rrf_fusion_ms",
            "initial_cross_encoder_reranking_ms",
        ):
            self.assertEqual(timings[stage], 0.0)

    def test_rewrite_returns_short_assistant_query_with_bounded_request(self):
        response = types.SimpleNamespace(
                id="rewrite-ok",
                choices=[types.SimpleNamespace(
                    message=types.SimpleNamespace(
                    content="anticipatory bail", refusal=None,
                ),
                finish_reason="stop",
            )],
        )
        client = types.SimpleNamespace(
            chat=types.SimpleNamespace(
                completions=types.SimpleNamespace(create=Mock(return_value=response)),
            ),
        )
        with patch.object(rag_pipeline, "groq_client", client):
            rewritten = rag_pipeline.rewrite_query("anticipatory bail", "")

        self.assertEqual(rewritten, "anticipatory bail")
        request = client.chat.completions.create.call_args.kwargs
        self.assertEqual(request["model"], rag_pipeline.LLM_MODEL)
        self.assertEqual(
            request["max_completion_tokens"], rag_pipeline.LLM_MAX_REWRITE_TOKENS,
        )
        self.assertEqual(request["reasoning_effort"], "low")
        self.assertIn("at most 20 words", request["messages"][0]["content"])

    def test_unsupported_crpc_addition_is_rejected_and_falls_back_to_original(self):
        response = types.SimpleNamespace(
            id="rewrite-unsupported-statute",
            choices=[types.SimpleNamespace(
                message=types.SimpleNamespace(
                    content="CrPC anticipatory bail conditions", refusal=None,
                ),
                finish_reason="stop",
            )],
        )
        client = types.SimpleNamespace(
            chat=types.SimpleNamespace(
                completions=types.SimpleNamespace(create=Mock(return_value=response)),
            ),
        )
        retriever = SequenceRetriever([chunk(-1)], [chunk(2)])
        with (
            patch.object(rag_pipeline, "groq_client", client),
            patch.object(rag_pipeline, "generate_answer", return_value="Answer"),
            patch.object(rag_pipeline, "score_faithfulness", return_value=0.8),
        ):
            result = rag_pipeline.rag_query("anticipatory bail", retriever)

        with patch.object(rag_pipeline, "groq_client", client):
            with self.assertRaisesRegex(
                rag_pipeline.LLMResponseError, "not one safe, concise query",
            ):
                rag_pipeline.rewrite_query("anticipatory bail", "")

        self.assertEqual(retriever.requests[1]["query"], "anticipatory bail")
        self.assertIsNone(retriever.requests[1]["filter_case_type"])
        self.assertIsNone(retriever.requests[1]["filter_court_type"])
        self.assertFalse(result["metadata"]["rewrite_succeeded"])
        self.assertTrue(result["metadata"]["rewrite_failed"])
        self.assertTrue(result["metadata"]["self_healed"])

    def test_empty_or_truncated_rewrite_response_fails_explicitly(self):
        cases = [
            (None, "length", "truncated at the token limit"),
            ("partial query", "length", "truncated at the token limit"),
            ("   ", "stop", "contained no assistant text"),
        ]
        for content, finish_reason, message in cases:
            with self.subTest(content=content, finish_reason=finish_reason):
                response = types.SimpleNamespace(
                    id="rewrite-failed",
                    choices=[types.SimpleNamespace(
                        message=types.SimpleNamespace(content=content, refusal=None),
                        finish_reason=finish_reason,
                    )],
                )
                client = types.SimpleNamespace(
                    chat=types.SimpleNamespace(
                        completions=types.SimpleNamespace(
                            create=Mock(return_value=response),
                        ),
                    ),
                )
                with patch.object(rag_pipeline, "groq_client", client):
                    with self.assertRaisesRegex(
                        rag_pipeline.LLMResponseError, message,
                    ) as caught:
                        rag_pipeline.rewrite_query("anticipatory bail", "")
                self.assertNotIn("OpenRouter", str(caught.exception))

    def test_answer_empty_or_truncated_response_is_never_successful(self):
        source_chunk = chunk(1)
        cases = [
            (None, "stop", "contained no assistant text"),
            ("partial answer", "length", "truncated at the token limit"),
        ]
        for content, finish_reason, message in cases:
            with self.subTest(content=content, finish_reason=finish_reason):
                response = types.SimpleNamespace(
                    id="answer-invalid",
                    choices=[types.SimpleNamespace(
                        message=types.SimpleNamespace(content=content, refusal=None),
                        finish_reason=finish_reason,
                    )],
                )
                client = types.SimpleNamespace(
                    chat=types.SimpleNamespace(
                        completions=types.SimpleNamespace(create=Mock(return_value=response)),
                    ),
                )
                with patch.object(rag_pipeline, "groq_client", client):
                    with self.assertRaisesRegex(rag_pipeline.LLMResponseError, message):
                        rag_pipeline.generate_answer(
                            "A legal question", [source_chunk],
                            {"detected_intent": "General"},
                        )

    def test_invalid_rewrite_is_rejected(self):
        for content in (
            "First query\nSecond query",
            "- Criminal dismissal query",
            "Query: employee dismissal",
            "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty one",
            "Section 438 employee dismissal",
            "Kesavananda Bharati v State of Kerala",
        ):
            with self.subTest(content=content):
                response = types.SimpleNamespace(
                    choices=[types.SimpleNamespace(
                        message=types.SimpleNamespace(content=content, refusal=None),
                        finish_reason="stop",
                    )],
                )
                client = types.SimpleNamespace(
                    chat=types.SimpleNamespace(
                        completions=types.SimpleNamespace(create=Mock(return_value=response)),
                    ),
                )
                with patch.object(rag_pipeline, "groq_client", client):
                    with self.assertRaises(rag_pipeline.LLMResponseError):
                        rag_pipeline.rewrite_query("employee dismissal", "")

    def test_failed_rewrite_falls_back_to_original_and_wider_retry(self):
        retriever = SequenceRetriever([chunk(-1)], [chunk(2)])
        result = self.run_query(retriever, RuntimeError("rewrite API unavailable"))

        self.assertEqual(retriever.calls, 2)
        self.assertEqual(retriever.requests[1]["query"], "A legal question")
        self.assertIsNone(retriever.requests[1]["filter_case_type"])
        self.assertIsNone(retriever.requests[1]["filter_court_type"])
        self.assertTrue(result["metadata"]["rewrite_attempted"])
        self.assertFalse(result["metadata"]["rewrite_succeeded"])
        self.assertTrue(result["metadata"]["rewrite_failed"])
        self.assertTrue(result["metadata"]["retry_succeeded"])
        self.assertTrue(result["metadata"]["self_healed"])

    def test_rewrite_failure_with_explicit_case_filter_preserves_caller_filter(self):
        retriever = SequenceRetriever([chunk(-1)], [chunk(2)])
        with (
            patch.object(rag_pipeline, "rewrite_query", side_effect=RuntimeError("API")),
            patch.object(rag_pipeline, "generate_answer", return_value="Answer"),
            patch.object(rag_pipeline, "score_faithfulness", return_value=0.8),
        ):
            result = rag_pipeline.rag_query(
                "A legal question", retriever, filter_case_type="Criminal",
            )

        self.assertEqual(retriever.requests[1]["query"], "A legal question")
        self.assertEqual(retriever.requests[1]["filter_case_type"], "Criminal")
        self.assertIsNone(retriever.requests[1]["filter_court_type"])
        self.assertTrue(result["metadata"]["self_healed"])

    def test_failed_rewrite_and_failed_retry_preserve_attempt_state(self):
        rewrite_failure = SequenceRetriever([chunk(-1)])
        with self.assertRaises(rag_pipeline.RAGGenerationError) as caught:
            self.run_query(rewrite_failure, RuntimeError("rewrite failed"))
        self.assertTrue(caught.exception.rewrite_attempted)
        self.assertTrue(caught.exception.retry_attempted)
        self.assertFalse(caught.exception.self_healed)
        self.assertTrue(caught.exception.rewrite_failed)
        self.assertTrue(caught.exception.retry_failed)

        retry_failure = SequenceRetriever([chunk(-1)], RuntimeError("retry failed"))
        with self.assertRaises(rag_pipeline.RAGGenerationError) as caught:
            self.run_query(retry_failure, "rewritten question")
        self.assertTrue(caught.exception.rewrite_attempted)
        self.assertTrue(caught.exception.retry_attempted)
        self.assertFalse(caught.exception.self_healed)
        self.assertTrue(caught.exception.retry_failed)

        unrecovered = SequenceRetriever([chunk(-1)], [chunk(0)])
        result = self.run_query(unrecovered, "rewritten question")
        self.assertTrue(result["metadata"]["retry_attempted"])
        self.assertFalse(result["metadata"]["self_healed"])

    def test_question_above_threshold_does_not_trigger_self_healing(self):
        retriever = SequenceRetriever([chunk(1)])
        result = self.run_query(retriever, AssertionError("rewrite must not run"))

        self.assertEqual(retriever.calls, 1)
        self.assertFalse(result["metadata"]["rewrite_attempted"])
        self.assertFalse(result["metadata"]["retry_attempted"])
        self.assertFalse(result["metadata"]["self_healed"])

    def test_retry_success_is_distinct_from_successful_recovery(self):
        retriever = SequenceRetriever([chunk(-1)], [chunk(-2)])
        result = self.run_query(retriever, "rewritten question")

        self.assertTrue(result["metadata"]["retry_attempted"])
        # Retrieval returned successfully, though its relevance stayed below
        # the recovery threshold and self_healed therefore remains false.
        self.assertTrue(result["metadata"]["retry_succeeded"])
        self.assertFalse(result["metadata"]["self_healed"])

    def test_diagnostics_log_filter_state_bounded_provenance_and_timings(self):
        retrieved = chunk(1)
        retrieved["text"] = "Evidence " + ("x" * 500)
        retrieved["metadata"].update({
            "chunk_id": "judgment_123_chunk_0001",
            "doc_url": "HTTPS://user:private@EXAMPLE.COM/case/123/?token=private#section",
            "case_type": "Criminal",
        })
        retriever = SequenceRetriever([chunk(-1)], [retrieved])
        with patch.dict(os.environ, {"RAG_DIAGNOSTICS": "true"}):
            with self.assertLogs(rag_pipeline.logger, level="INFO") as captured:
                with (
                    patch.object(rag_pipeline, "rewrite_query", return_value="rewritten legal question"),
                    patch.object(rag_pipeline, "generate_answer", return_value="Answer"),
                    patch.object(rag_pipeline, "score_faithfulness", return_value=0.8),
                ):
                    result = rag_pipeline.rag_query("anticipatory bail", retriever)

        trace_line = next(
            line for line in captured.output if "rag_diagnostics=" in line
        )
        trace = json.loads(trace_line.split("rag_diagnostics=", 1)[1])
        self.assertEqual(trace["rewritten_query"], "rewritten legal question")
        self.assertEqual(
            trace["case_type_filter"],
            {
                "initial_status": "applied_inferred",
                "initial_value": "Criminal",
                "retry_status": "removed_inferred",
                "retry_value": None,
            },
        )
        final_chunk = trace["final_chunks"][0]
        self.assertEqual(final_chunk["chunk_id"], "judgment_123_chunk_0001")
        self.assertEqual(final_chunk["document_url"], "https://example.com/case/123")
        self.assertEqual(final_chunk["case_type"], "Criminal")
        self.assertEqual(final_chunk["rerank_score"], 1)
        self.assertLessEqual(len(final_chunk["excerpt"]), 240)
        self.assertNotIn("token=private", trace_line)
        self.assertNotIn("user:private", trace_line)
        self.assertEqual(trace["initial_chunks"][0]["chunk_id"], None)

        expected_timings = {
            "initial_dense_retrieval_ms", "initial_sparse_retrieval_ms",
            "initial_rrf_fusion_ms", "initial_cross_encoder_reranking_ms",
            "query_rewriting_ms", "retry_retrieval_ms",
            "retry_dense_retrieval_ms", "retry_sparse_retrieval_ms",
            "retry_rrf_fusion_ms", "retry_cross_encoder_reranking_ms",
            "answer_generation_ms", "faithfulness_check_ms", "total_pipeline_ms",
        }
        self.assertTrue(expected_timings.issubset(result["metadata"]["timings_ms"]))
        self.assertGreaterEqual(result["metadata"]["timings_ms"]["total_pipeline_ms"], 0)

    def test_explicit_case_type_filter_is_retained_in_retry_diagnostics(self):
        retriever = SequenceRetriever([chunk(-1)], [chunk(2)])
        with patch.dict(os.environ, {"RAG_DIAGNOSTICS": "true"}):
            with self.assertLogs(rag_pipeline.logger, level="INFO") as captured:
                with (
                    patch.object(rag_pipeline, "rewrite_query", side_effect=RuntimeError("rewrite")),
                    patch.object(rag_pipeline, "generate_answer", return_value="Answer"),
                    patch.object(rag_pipeline, "score_faithfulness", return_value=0.8),
                ):
                    rag_pipeline.rag_query(
                        "A legal question", retriever, filter_case_type="Criminal",
                    )
        trace_line = next(
            line for line in captured.output if "rag_diagnostics=" in line
        )
        trace = json.loads(trace_line.split("rag_diagnostics=", 1)[1])
        self.assertEqual(trace["case_type_filter"]["initial_status"], "retained_explicit")
        self.assertEqual(trace["case_type_filter"]["retry_status"], "retained_explicit")
        self.assertEqual(trace["case_type_filter"]["retry_value"], "Criminal")

    def test_faithfulness_zero_means_no_extracted_reference_matched(self):
        source = [{"text": "The court considered Section 12 of the relevant Act."}]
        self.assertEqual(
            rag_pipeline.score_faithfulness(
                "The requested power is under Section 11A.", source,
            ),
            0.0,
        )
        self.assertEqual(
            rag_pipeline.score_faithfulness("A general explanation.", source),
            0.7,
        )

    def test_evaluation_counts_attempts_separately_from_recoveries(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "eval.json"
            output = Path(directory) / "results.json"
            dataset.write_text(json.dumps([
                {"question": "Failed recovery", "ground_truth": "answer"},
                {"question": "Recovered", "ground_truth": "answer"},
                {"question": "Rewrite error", "ground_truth": "answer"},
                {"question": "Low relevance and generation error", "ground_truth": "answer"},
                {"question": "Fallback recovered", "ground_truth": "answer"},
            ]), encoding="utf-8")

            def query(question, retriever, top_k):
                if question == "Rewrite error":
                    raise rag_pipeline.RAGGenerationError(
                        "Query rewrite", 0.4, False, RuntimeError("rewrite failed"),
                        rewrite_attempted=True, retry_attempted=False,
                        rewrite_failed=True,
                    )
                if question == "Low relevance and generation error":
                    raise rag_pipeline.RAGGenerationError(
                        "Answer generation", 0.468, False,
                        RuntimeError("generation failed"),
                        rewrite_attempted=True, retry_attempted=True,
                        rewrite_succeeded=True, retry_succeeded=True,
                    )
                if question == "Fallback recovered":
                    return {
                        "answer": "answer",
                        "scores": {"relevance": 0.6, "faithfulness": 0.8},
                        "metadata": {
                            "self_healed": True,
                            "rewrite_attempted": True,
                            "rewrite_succeeded": False,
                            "rewrite_failed": True,
                            "retry_attempted": True,
                            "retry_succeeded": True,
                            "retry_failed": False,
                        },
                        "sources": [],
                    }
                recovered = question == "Recovered"
                return {
                    "answer": "answer",
                    "scores": {"relevance": 0.6, "faithfulness": 0.8},
                    "metadata": {
                        "self_healed": recovered,
                        "rewrite_attempted": True,
                        "rewrite_succeeded": recovered,
                        "rewrite_failed": not recovered,
                        "retry_attempted": True,
                        "retry_succeeded": True,
                    },
                    "sources": [],
                }

            with patch("src.evaluation.eval_runner.time.sleep"):
                summary = run_evaluation(
                    str(dataset), str(output), retriever=object(), query_fn=query,
                )
            records = json.loads(output.read_text(encoding="utf-8"))["results"]

        self.assertEqual(summary["rewrite_attempt_count"], 5)
        self.assertEqual(summary["rewrite_success_count"], 2)
        self.assertEqual(summary["rewrite_failed_count"], 3)
        self.assertEqual(summary["retry_attempt_count"], 4)
        self.assertEqual(summary["retry_success_count"], 4)
        self.assertEqual(summary["retry_failed_count"], 0)
        self.assertEqual(summary["self_heal_count"], 2)
        self.assertEqual(summary["self_heal_questions"], 5)
        self.assertEqual(summary["self_heal_eligible_questions"], 5)
        self.assertEqual(summary["successful_recovery_count"], 2)
        self.assertEqual(summary["failed_recovery_count"], 3)
        self.assertEqual(summary["self_heal_rate"], 0.4)
        self.assertEqual(records[3]["self_heal_status"], "failed")
        self.assertFalse(records[3]["self_healed"])
        self.assertEqual(records[4]["self_heal_status"], "recovered")
        self.assertFalse(records[4]["rewrite_succeeded"])
        self.assertTrue(records[4]["rewrite_failed"])

    def test_evaluation_persists_reference_fallback_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "eval.json"
            output = Path(directory) / "results.json"
            dataset.write_text(json.dumps([{
                "question": "Section 11A powers", "ground_truth": "answer",
            }]), encoding="utf-8")
            query = lambda *args, **kwargs: {
                "answer": "answer",
                "scores": {"relevance": 0.7, "faithfulness": 0.8},
                "metadata": {
                    "self_healed": True,
                    "fallback_activated": True,
                    "reference_recovered": True,
                    "retry_attempted": True,
                    "retry_succeeded": True,
                    "initial_chunk_ids": ["initial"],
                    "fallback_candidate_ids": ["candidate"],
                    "fallback_chunk_ids": ["recovered"],
                    "final_chunk_ids": ["recovered"],
                },
                "sources": [],
            }
            with patch("src.evaluation.eval_runner.time.sleep"):
                summary = run_evaluation(
                    str(dataset), str(output), retriever=object(), query_fn=query,
                )
            record = json.loads(output.read_text(encoding="utf-8"))["results"][0]

        self.assertEqual(summary["retry_attempt_count"], 1)
        self.assertEqual(summary["successful_recovery_count"], 1)
        self.assertEqual(record["initial_chunk_ids"], ["initial"])
        self.assertEqual(record["fallback_candidate_ids"], ["candidate"])
        self.assertEqual(record["fallback_chunk_ids"], ["recovered"])
        self.assertEqual(record["final_chunk_ids"], ["recovered"])
        self.assertTrue(record["fallback_activated"])
        self.assertTrue(record["reference_recovered"])


if __name__ == "__main__":
    unittest.main()


class CitationIntegrityTests(unittest.TestCase):
    @staticmethod
    def chunk(chunk_id, text, url, title="Same title"):
        return {
            "text": text,
            "metadata": {
                "chunk_id": chunk_id,
                "doc_url": url,
                "judgment_title": title,
                "court_type": "HC",
                "year": "2024",
                "case_type": "General",
            },
            "rerank_score": 0.75,
        }

    def test_valid_source_reference_maps_to_returned_judgment(self):
        chunks = [self.chunk("judgment_1_chunk_0001", "Evidence A", "https://court/a")]
        sources = rag_pipeline.build_judgment_sources(chunks)
        response_sources = [{key: value for key, value in sources[0].items()
                             if key not in {"passages", "chunk_ids"}}]

        self.assertEqual(sources[0]["source_id"], "1")
        self.assertEqual(
            rag_pipeline.validate_source_references("Supported [Source 1]", response_sources),
            {"referenced_source_ids": ["1"], "unknown_source_ids": []},
        )

    def test_rag_result_uses_same_ids_in_answer_validation_and_sources(self):
        retrieved = self.chunk(
            "judgment_1_chunk_0001", "Evidence A", "https://court/a",
        )
        with (
            patch.object(rag_pipeline, "score_relevance", return_value=0.8),
            patch.object(rag_pipeline, "generate_answer", return_value="Answer [Source 1]"),
            patch.object(rag_pipeline, "score_faithfulness", return_value=0.5),
        ):
            result = rag_pipeline.rag_query("Question", SequenceRetriever([retrieved]))

        self.assertEqual(result["sources"][0]["source_id"], "1")
        self.assertEqual(
            result["citation_validation"],
            {"referenced_source_ids": ["1"], "unknown_source_ids": []},
        )
        self.assertIn("Answer [Source 1]", result["answer"])

    def test_rag_result_warns_for_generated_unknown_source_id(self):
        retrieved = self.chunk(
            "judgment_1_chunk_0001", "Evidence A", "https://court/a",
        )
        with (
            patch.object(rag_pipeline, "score_relevance", return_value=0.8),
            patch.object(rag_pipeline, "generate_answer", return_value="Answer [Source 5]"),
            patch.object(rag_pipeline, "score_faithfulness", return_value=0.8),
        ):
            result = rag_pipeline.rag_query("Question", SequenceRetriever([retrieved]))

        self.assertEqual(result["citation_validation"]["unknown_source_ids"], ["5"])
        self.assertIn("unknown source ID(s): 5", result["warning"])

    def test_unknown_source_reference_is_reported_not_remapped(self):
        sources = [{"source_id": "1"}]
        self.assertEqual(
            rag_pipeline.validate_source_references("Claim [Source 2]", sources),
            {"referenced_source_ids": ["2"], "unknown_source_ids": ["2"]},
        )

    def test_multiple_chunks_for_judgment_share_prompt_and_response_id(self):
        chunks = [
            self.chunk("judgment_1_chunk_0001", "First passage", "https://court/a"),
            self.chunk("judgment_1_chunk_0002", "Second passage", "https://court/a"),
            self.chunk("judgment_2_chunk_0001", "Other judgment", "https://court/b"),
        ]
        groups = rag_pipeline.build_judgment_sources(chunks)
        self.assertEqual([group["source_id"] for group in groups], ["1", "2"])
        self.assertEqual(groups[0]["passages"], ["First passage", "Second passage"])
        self.assertEqual(groups[0]["chunk_ids"], [
            "judgment_1_chunk_0001", "judgment_1_chunk_0002",
        ])

        response = types.SimpleNamespace(choices=[types.SimpleNamespace(
            message=types.SimpleNamespace(content="Answer [Source 1]", refusal=None),
            finish_reason="stop",
        )])
        client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(
            create=Mock(return_value=response),
        )))
        with patch.object(rag_pipeline, "groq_client", client):
            rag_pipeline.generate_answer("Question", chunks, {})
        prompt = client.chat.completions.create.call_args.kwargs["messages"][0]["content"]
        self.assertEqual(prompt.count("[Source 1:"), 1)
        self.assertIn("First passage", prompt)
        self.assertIn("Second passage", prompt)
        self.assertIn("[Source 2:", prompt)
        self.assertIn("Judgment ID: judgment_1", prompt)
        self.assertIn("Passage chunk IDs: judgment_1_chunk_0001, judgment_1_chunk_0002", prompt)
        self.assertIn("Case type metadata: General", prompt)
        self.assertIn("Document URL metadata: https://court/a", prompt)

    def test_answer_prompt_rejects_unsupported_statutory_claim_and_abstains(self):
        evidence = self.chunk(
            "judgment_17_chunk_0004",
            "The judgment records the parties' submissions concerning release.",
            "https://court.example/judgment/17",
        )
        response = types.SimpleNamespace(choices=[types.SimpleNamespace(
            message=types.SimpleNamespace(
                content=("The retrieved judgment evidence does not establish the requested "
                         "statutory provision, so I cannot state its requirements from these passages."),
                refusal=None,
            ),
            finish_reason="stop",
        )])
        client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(
            create=Mock(return_value=response),
        )))
        with patch.object(rag_pipeline, "groq_client", client):
            answer = rag_pipeline.generate_answer(
                "What does Section 438 provide?", [evidence], {},
            )

        prompt = client.chat.completions.create.call_args.kwargs["messages"][0]["content"]
        source_context = prompt.split("Legal Sources:", 1)[1].split("Answer:", 1)[0]
        self.assertIn("Do not invent, infer, or import statutory provisions or section numbers", prompt)
        self.assertIn("available retrieved judgment evidence is insufficient", prompt)
        self.assertIn("Distinguish the court's holding and reasoning from a party's submission", prompt)
        self.assertIn("A source label, title, metadata, or topical similarity alone is not evidence", prompt)
        self.assertIn("Judgment ID: judgment_17", source_context)
        self.assertNotIn("Section 438", source_context)
        self.assertIn("does not establish the requested statutory provision", answer)

    def test_supported_claim_can_be_answered_with_a_valid_returned_source_id(self):
        evidence = self.chunk(
            "judgment_23_chunk_0002",
            "The court held that the application should be considered on the material placed before it.",
            "https://court.example/judgment/23",
        )
        answer = "The court said the application should be assessed using the material before it [Source 1]."
        response = types.SimpleNamespace(choices=[types.SimpleNamespace(
            message=types.SimpleNamespace(content=answer, refusal=None),
            finish_reason="stop",
        )])
        client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(
            create=Mock(return_value=response),
        )))
        with patch.object(rag_pipeline, "groq_client", client):
            generated = rag_pipeline.generate_answer("How did the court assess it?", [evidence], {})

        sources = rag_pipeline.build_judgment_sources([evidence])
        api_sources = [{key: value for key, value in sources[0].items()
                        if key not in {"passages", "chunk_ids"}}]
        self.assertEqual(generated, answer)
        self.assertEqual(
            rag_pipeline.validate_source_references(generated, api_sources),
            {"referenced_source_ids": ["1"], "unknown_source_ids": []},
        )

    def test_missing_or_empty_metadata_does_not_merge_by_title_or_invent_link(self):
        chunks = [
            {"text": "Passage one", "metadata": {
                "chunk_id": "judgment_1_chunk_0001", "judgment_title": "",
            }},
            {"text": "Passage two", "metadata": {
                "chunk_id": "judgment_2_chunk_0001",
            }},
        ]
        groups = rag_pipeline.build_judgment_sources(chunks)
        self.assertEqual(len(groups), 2)
        self.assertEqual([group["source_id"] for group in groups], ["1", "2"])
        self.assertEqual([group["url"] for group in groups], ["", ""])
        self.assertEqual([group["title"] for group in groups], ["", ""])
        self.assertEqual(
            rag_pipeline.build_judgment_sources([{"text": "   ", "metadata": {}}]),
            [],
        )
        self.assertEqual(
            rag_pipeline.build_judgment_sources([{"text": "No identity", "metadata": {}}]),
            [],
        )
        self.assertEqual(
            rag_pipeline.validate_source_references("Claim [Source 1]", []),
            {"referenced_source_ids": ["1"], "unknown_source_ids": ["1"]},
        )

    def test_valid_citation_id_does_not_mark_unsupported_claim_verified(self):
        answer = "Section 99 of Act 2099 permits dismissal [Source 1]."
        sources = [{"source_id": "1"}]
        validation = rag_pipeline.validate_source_references(answer, sources)
        faithfulness = rag_pipeline.score_faithfulness(
            answer, [{"text": "A passage with no such provision."}],
        )
        self.assertEqual(validation["unknown_source_ids"], [])
        self.assertEqual(faithfulness, 0.0)
        self.assertNotIn("legally_verified", validation)

    def test_final_evaluation_evidence_is_opt_in_and_keeps_text_internal(self):
        retrieved = self.chunk(
            "judgment_1_chunk_0001", "Internal evidence passage", "https://court/a",
        )
        with (
            patch.object(rag_pipeline, "score_relevance", return_value=0.8),
            patch.object(rag_pipeline, "generate_answer", return_value="Answer [Source 1]"),
            patch.object(rag_pipeline, "score_faithfulness", return_value=0.8),
        ):
            ordinary_result = rag_pipeline.rag_query(
                "Question", SequenceRetriever([retrieved]),
            )
            evaluator_result = rag_pipeline.rag_query(
                "Question", SequenceRetriever([retrieved]),
                include_evaluation_context=True,
            )

        self.assertNotIn("_evaluation_context", ordinary_result)
        context = evaluator_result["_evaluation_context"]
        self.assertEqual(context["chunks"][0]["chunk_id"], "judgment_1_chunk_0001")
        self.assertEqual(context["chunks"][0]["text"], "Internal evidence passage")
        self.assertEqual(context["sources"][0]["source_id"], "1")
        self.assertEqual(context["sources"][0]["judgment_id"], "judgment_1")


class QueryDecompositionTests(unittest.TestCase):
    @staticmethod
    def evidence(chunk_id, text, case_type="General"):
        return {
            "text": text,
            "metadata": {
                "chunk_id": chunk_id,
                "doc_url": f"https://court.example/{chunk_id.split('_chunk_')[0]}",
                "judgment_title": chunk_id.split("_chunk_")[0],
                "court_type": "HC",
                "year": "2024",
                "case_type": case_type,
            },
            "rerank_score": 2.0,
        }

    @staticmethod
    def response(answer="Structured answer [Source 1] [Source 2]"):
        return types.SimpleNamespace(choices=[types.SimpleNamespace(
            message=types.SimpleNamespace(content=answer, refusal=None),
            finish_reason="stop",
        )])

    def test_deterministic_analysis_candidates_cover_complex_signals_but_not_simple_queries(self):
        simple = rag_pipeline.analyze_query_complexity("What is anticipatory bail?")
        comparison = rag_pipeline.analyze_query_complexity("Compare bail and parole rules.")
        multi_issue = rag_pipeline.analyze_query_complexity(
            "What is a warrant in a rape case, what punishment applies, and how does bail work?"
        )
        implicit_multi_hop = rag_pipeline.analyze_query_complexity(
            "How does conduct before arrest affect bail, and what happens after a breach?"
        )
        coordinated_actions = rag_pipeline.analyze_query_complexity(
            "Explain how a court may modify dismissal punishment and reinstate a worker."
        )
        incidental_and = rag_pipeline.analyze_query_complexity(
            "What happens when bail and arrest are discussed?"
        )
        self.assertFalse(simple["candidate"])
        self.assertTrue(comparison["candidate"])
        self.assertIn("explicit_comparison", comparison["signals"])
        self.assertTrue(multi_issue["candidate"])
        self.assertIn("multiple_interrogative_clauses", multi_issue["signals"])
        self.assertTrue(implicit_multi_hop["candidate"])
        self.assertIn("multi_hop_relationship", implicit_multi_hop["signals"])
        self.assertTrue(coordinated_actions["candidate"])
        self.assertIn("coordinated_legal_actions", coordinated_actions["signals"])
        self.assertFalse(incidental_and["candidate"])

    def test_all_five_reported_examples_have_expected_candidate_detection(self):
        cases = [
            ("What are the conditions for anticipatory bail under Indian law?", False),
            ("Compare regular bail and anticipatory bail.", True),
            ("Can bail be granted again after cancellation for failure to appear?", True),
            ("Explain the legal principles governing attachment of immovable property and recovery of fines through a criminal court warrant.", True),
            ("what is bail warrant process and land related cases", True),
        ]
        for query, expected_candidate in cases:
            with self.subTest(query=query):
                self.assertEqual(
                    rag_pipeline.analyze_query_complexity(query)["candidate"],
                    expected_candidate,
                )

    def test_candidate_examples_request_a_conditional_decision_without_forcing_decomposition(self):
        cases = [
            "Compare regular bail and anticipatory bail.",
            "Can bail be granted again after cancellation for failure to appear?",
            "Explain the legal principles governing attachment of immovable property and recovery of fines through a criminal court warrant.",
            "what is bail warrant process and land related cases",
        ]
        for query in cases:
            with self.subTest(query=query):
                retriever = SequenceRetriever([self.evidence("judgment_1_chunk_0001", "Evidence")])
                with (
                    patch.object(rag_pipeline, "decompose_query", return_value={
                        "decision": "single", "reason": "Retain one retrieval unit.",
                        "sub_questions": [],
                    }) as decide,
                    patch.object(rag_pipeline, "score_relevance", return_value=0.8),
                    patch.object(rag_pipeline, "generate_answer", return_value="Answer"),
                    patch.object(rag_pipeline, "score_faithfulness", return_value=0.8),
                ):
                    result = rag_pipeline.rag_query(query, retriever)
                decide.assert_called_once_with(query)
                trace = result["execution_trace"]["decomposition"]
                self.assertTrue(trace["candidate"])
                self.assertTrue(trace["decision_requested"])
                self.assertEqual(trace["llm_decision"], "single")
                self.assertEqual(trace["status"], "single")
                self.assertEqual(retriever.calls, 1)

    def test_classifier_preserves_single_intent_and_reports_mixed_topics(self):
        criminal = rag_pipeline.classify_query_intent("What are anticipatory bail conditions?")
        property = rag_pipeline.classify_query_intent("How is land acquisition compensation assessed?")
        mixed = rag_pipeline.classify_query_intent(
            "What is the bail warrant process and what applies to land related cases?"
        )
        self.assertEqual(criminal["case_type"], "Criminal")
        self.assertEqual(criminal["case_types"], ["Criminal"])
        self.assertEqual(property["case_type"], "Land&Property")
        self.assertEqual(property["case_types"], ["Land&Property"])
        self.assertIsNone(mixed["case_type"])
        self.assertEqual(mixed["case_types"], ["Criminal", "Land&Property"])
        self.assertEqual(mixed["detected_intent"], "Criminal + Land&Property")

    def test_mixed_topic_query_does_not_apply_only_the_first_inferred_filter(self):
        query = "what is bail warrant process and land related cases"
        retriever = SequenceRetriever([self.evidence("judgment_1_chunk_0001", "Evidence")])
        with (
            patch.object(rag_pipeline, "decompose_query", return_value={
                "decision": "single", "reason": "Keep the request intact.", "sub_questions": [],
            }),
            patch.object(rag_pipeline, "score_relevance", return_value=0.8),
            patch.object(rag_pipeline, "generate_answer", return_value="Answer"),
            patch.object(rag_pipeline, "score_faithfulness", return_value=0.8),
        ):
            result = rag_pipeline.rag_query(query, retriever)
        self.assertIsNone(retriever.requests[0]["filter_case_type"])
        self.assertEqual(result["metadata"]["detected_intent"], "Criminal + Land&Property")
        self.assertEqual(result["execution_trace"]["retrieval_units"][0]["case_type_filter"], None)
        self.assertEqual(result["execution_trace"]["decomposition"]["llm_decision"], "single")

    def test_llm_single_decision_keeps_original_as_one_retrieval_unit(self):
        query = "Compare bail and parole rules."
        retriever = SequenceRetriever([self.evidence("judgment_1_chunk_0001", "Evidence")])
        decision = {"decision": "single", "reason": "One combined issue is sufficient.", "sub_questions": []}
        with (
            patch.object(rag_pipeline, "decompose_query", return_value=decision) as decide,
            patch.object(rag_pipeline, "score_relevance", return_value=0.8),
            patch.object(rag_pipeline, "generate_answer", return_value="Answer [Source 1]"),
            patch.object(rag_pipeline, "score_faithfulness", return_value=0.8),
        ):
            result = rag_pipeline.rag_query(query, retriever)
        decide.assert_called_once_with(query)
        trace = result["execution_trace"]
        self.assertEqual(trace["decomposition"]["llm_decision"], "single")
        self.assertEqual(trace["decomposition"]["status"], "single")
        self.assertEqual([unit["query"] for unit in trace["retrieval_units"]], [query])

    def test_llm_clarify_decision_returns_clarification_without_retrieval_or_generation(self):
        query = "Compare the treatment of these issues in my case."
        retriever = SequenceRetriever()
        with (
            patch.object(rag_pipeline, "decompose_query", return_value={
                "decision": "clarify", "reason": "The legal issues are not identified.",
                "sub_questions": [],
            }),
            patch.object(rag_pipeline, "generate_answer") as generate,
        ):
            result = rag_pipeline.rag_query(query, retriever)
        self.assertEqual(retriever.calls, 0)
        generate.assert_not_called()
        self.assertIn("Please clarify", result["answer"])
        self.assertIsNone(result["scores"]["relevance"])
        self.assertEqual(result["execution_trace"]["decomposition"]["llm_decision"], "clarify")
        self.assertEqual(result["execution_trace"]["decomposition"]["status"], "clarify")
        self.assertEqual(result["execution_trace"]["retrieval_units"], [])

    def test_invalid_json_and_invalid_decisions_fall_back_to_original(self):
        query = "Compare bail and parole rules."
        retriever = SequenceRetriever([self.evidence("judgment_1_chunk_0001", "Evidence")])
        invalid_response = types.SimpleNamespace(choices=[types.SimpleNamespace(
            message=types.SimpleNamespace(content="not json", refusal=None), finish_reason="stop",
        )])
        client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(
            create=Mock(return_value=invalid_response),
        )))
        with (
            patch.object(rag_pipeline, "groq_client", client),
            patch.object(rag_pipeline, "score_relevance", return_value=0.8),
            patch.object(rag_pipeline, "generate_answer", return_value="Answer"),
            patch.object(rag_pipeline, "score_faithfulness", return_value=0.8),
        ):
            result = rag_pipeline.rag_query(query, retriever)
        trace = result["execution_trace"]["decomposition"]
        self.assertEqual(trace["status"], "fallback")
        self.assertEqual(trace["validation_status"], "failed")
        self.assertIsNone(trace["llm_decision"])
        self.assertEqual(result["execution_trace"]["retrieval_units"][0]["query"], query)

    def test_duplicate_and_irrelevant_subquestions_are_rejected(self):
        query = "Compare bail and parole rules."
        base = {"decision": "decompose", "reason": "Two issues.", "sub_questions": []}
        for questions in (
            ["What are bail rules?", "What are bail rules?"],
            ["What are bail rules?", "How is tax assessed?"],
        ):
            with self.subTest(questions=questions), self.assertRaises(rag_pipeline.LLMResponseError):
                rag_pipeline._validate_query_decision({**base, "sub_questions": questions}, query)

    def test_provider_structured_decision_accepts_relevant_subquestions(self):
        response = self.response(
            '{"decision":"decompose","reason":"Two independently searchable topics.",'
            '"sub_questions":["What rules apply to bail?", "What rules apply to parole?"]}'
        )
        client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(
            create=Mock(return_value=response),
        )))
        with patch.object(rag_pipeline, "groq_client", client):
            result = rag_pipeline.decompose_query("Compare bail and parole rules.")
        self.assertEqual(result["decision"], "decompose")
        self.assertEqual(len(result["sub_questions"]), 2)
        request = client.chat.completions.create.call_args.kwargs
        self.assertEqual(request["model"], rag_pipeline.LLM_MODEL)
        self.assertLessEqual(request["max_completion_tokens"], rag_pipeline.MAX_DECOMPOSITION_OUTPUT_TOKENS)

    def test_normal_single_question_skips_decomposition(self):
        retriever = SequenceRetriever([
            self.evidence("judgment_1_chunk_0001", "Evidence one"),
        ])
        with (
            patch.object(rag_pipeline, "decompose_query") as decompose,
            patch.object(rag_pipeline, "score_relevance", return_value=0.8),
            patch.object(rag_pipeline, "generate_answer", return_value="Answer [Source 1]"),
            patch.object(rag_pipeline, "score_faithfulness", return_value=0.8),
        ):
            result = rag_pipeline.rag_query("What is anticipatory bail?", retriever)

        decompose.assert_not_called()
        self.assertEqual(retriever.calls, 1)
        self.assertEqual(retriever.requests[0]["query"], "What is anticipatory bail?")
        self.assertEqual(result["execution_trace"]["decomposition"]["status"], "not_applicable")
        self.assertFalse(result["execution_trace"]["decomposition"]["triggered"])
        self.assertEqual(len(result["execution_trace"]["retrieval_units"]), 1)
        self.assertEqual(result["execution_trace"]["retrieval_units"][0]["query"], "What is anticipatory bail?")
        self.assertEqual(
            result["execution_trace"]["retrieval_units"][0]["case_type_filter"],
            retriever.requests[0]["filter_case_type"],
        )

    def test_decomposition_failure_falls_back_to_original_single_query(self):
        query = "What is a warrant in a criminal case, and how does bail work?"
        retriever = SequenceRetriever([
            self.evidence("judgment_1_chunk_0001", "Evidence one"),
        ])
        with (
            patch.object(rag_pipeline, "decompose_query", side_effect=TimeoutError),
            patch.object(rag_pipeline, "score_relevance", return_value=0.8),
            patch.object(rag_pipeline, "generate_answer", return_value="Answer [Source 1]"),
            patch.object(rag_pipeline, "score_faithfulness", return_value=0.8),
        ):
            result = rag_pipeline.rag_query(query, retriever)

        self.assertEqual(retriever.calls, 1)
        self.assertEqual(retriever.requests[0]["query"], query)
        self.assertEqual(result["query"], query)
        decomposition = result["execution_trace"]["decomposition"]
        self.assertTrue(decomposition["triggered"])
        self.assertEqual(decomposition["status"], "fallback")
        self.assertIn("TimeoutError", decomposition["fallback_reason"])
        self.assertGreaterEqual(decomposition["duration_ms"], 0)
        self.assertEqual(result["execution_trace"]["retrieval_units"][0]["query"], query)

    def test_invalid_decomposition_result_falls_back_without_added_statute(self):
        query = "What is anticipatory bail, and when may it be granted?"
        invalid = self.response(
            '{"questions":["What is anticipatory bail?", '
            '"When may anticipatory bail be granted under Section 438 CrPC?"]}'
        )
        retriever = SequenceRetriever([
            self.evidence("judgment_1_chunk_0001", "Evidence one", "Criminal"),
        ])
        client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(
            create=Mock(return_value=invalid),
        )))
        with (
            patch.object(rag_pipeline, "groq_client", client),
            patch.object(rag_pipeline, "score_relevance", return_value=0.8),
            patch.object(rag_pipeline, "generate_answer", return_value="Answer [Source 1]"),
            patch.object(rag_pipeline, "score_faithfulness", return_value=0.8),
        ):
            result = rag_pipeline.rag_query(query, retriever)

        self.assertEqual(retriever.calls, 1)
        self.assertEqual(retriever.requests[0]["query"], query)
        self.assertEqual(client.chat.completions.create.call_count, 1)
        self.assertEqual(result["query"], query)
        self.assertEqual(result["execution_trace"]["decomposition"]["status"], "fallback")
        self.assertEqual(result["execution_trace"]["retrieval_units"][0]["query"], query)

    def test_three_part_query_classifies_each_retrieval_and_covers_prompt(self):
        query = "How is land compensation calculated, what affects anticipatory bail, and how are worker dismissals reviewed?"
        sub_questions = [
            "How is land compensation calculated?",
            "What affects anticipatory bail?",
            "How are worker dismissals reviewed?",
        ]
        retriever = SequenceRetriever(
            [self.evidence("judgment_1_chunk_0001", "Land evidence", "Land&Property")],
            [self.evidence("judgment_2_chunk_0001", "Bail evidence", "Criminal")],
            [self.evidence("judgment_3_chunk_0001", "Worker evidence", "Industrial&Labour")],
        )
        client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(
            create=Mock(return_value=self.response()),
        )))
        with (
            patch.object(rag_pipeline, "decompose_query", return_value={
                "decision": "decompose", "reason": "Three independent legal issues.",
                "sub_questions": sub_questions,
            }),
            patch.object(rag_pipeline, "score_faithfulness", return_value=0.8),
            patch.object(rag_pipeline, "groq_client", client),
        ):
            result = rag_pipeline.rag_query(query, retriever, top_k=5)

        self.assertEqual([request["query"] for request in retriever.requests], sub_questions)
        self.assertEqual(
            [request["filter_case_type"] for request in retriever.requests],
            ["Land&Property", "Criminal", "Industrial&Labour"],
        )
        prompt = client.chat.completions.create.call_args.kwargs["messages"][0]["content"]
        for index, sub_question in enumerate(sub_questions, start=1):
            self.assertIn(f"Sub-question {index}: {sub_question}", prompt)
        self.assertEqual(result["citation_validation"]["unknown_source_ids"], [])
        self.assertEqual([source["source_id"] for source in result["sources"]], ["1", "2", "3"])
        decomposition = result["execution_trace"]["decomposition"]
        self.assertTrue(decomposition["triggered"])
        self.assertEqual(decomposition["status"], "success")
        self.assertEqual(decomposition["sub_questions"], sub_questions)
        units = result["execution_trace"]["retrieval_units"]
        self.assertEqual([unit["query"] for unit in units], sub_questions)
        self.assertEqual([unit["detected_intent"] for unit in units], [
            rag_pipeline.classify_query_intent(question)["detected_intent"]
            for question in sub_questions
        ])
        self.assertEqual([unit["case_type_filter"] for unit in units], [
            "Land&Property", "Criminal", "Industrial&Labour",
        ])
        self.assertTrue(all("filters" in unit for unit in units))

    def test_duplicate_chunks_are_merged_with_subquestion_associations(self):
        query = "What is bail, and how are bail conditions determined?"
        shared = self.evidence("judgment_shared_chunk_0001", "Shared bail evidence", "Criminal")
        first = self.evidence("judgment_first_chunk_0001", "First evidence", "Criminal")
        second = self.evidence("judgment_second_chunk_0001", "Second evidence", "Criminal")
        retriever = SequenceRetriever([shared, first], [shared, second])
        client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(
            create=Mock(return_value=self.response("Answer [Source 1]")),
        )))
        with (
            patch.object(rag_pipeline, "decompose_query", return_value={
                "decision": "decompose", "reason": "Two related legal questions.",
                "sub_questions": ["What is bail?", "How are bail conditions determined?"],
            }),
            patch.object(rag_pipeline, "score_faithfulness", return_value=0.8),
            patch.object(rag_pipeline, "groq_client", client),
        ):
            result = rag_pipeline.rag_query(query, retriever, top_k=5)

        self.assertEqual(result["metadata"]["final_chunk_ids"].count("judgment_shared_chunk_0001"), 1)
        prompt = client.chat.completions.create.call_args.kwargs["messages"][0]["content"]
        self.assertEqual(prompt.count("Shared bail evidence"), 1)
        self.assertIn("Relevant to: Sub-question 1: What is bail?", prompt)
        self.assertIn("Sub-question 2: How are bail conditions determined?", prompt)
        self.assertEqual(result["citation_validation"]["unknown_source_ids"], [])
