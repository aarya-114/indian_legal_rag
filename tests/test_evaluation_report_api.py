import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException

from src.api import main


class EvaluationReportApiTests(unittest.TestCase):
    def test_reads_allowlisted_report_without_running_evaluator(self):
        report = {
            "evaluation": "retrieval_only",
            "summary": {"metrics": {"precision_at_5": None}},
            "results": [{"question_id": "C01"}],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "saved.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            with patch.dict(
                main.EVALUATION_REPORT_FILES,
                {"retrieval": {"development": str(path)}},
            ):
                result = asyncio.run(
                    main.get_evaluation_report("retrieval", "development")
                )

        self.assertEqual(result["evaluation_type"], "retrieval")
        self.assertEqual(result["split"], "development")
        self.assertTrue(result["artifact_modified_at"].endswith("+00:00"))
        self.assertEqual(result["report"], report)

    def test_missing_report_is_reported_without_running_evaluator(self):
        with patch.dict(
            main.EVALUATION_REPORT_FILES,
            {"answer": {"held_out_test": "missing-answer-report.json"}},
        ):
            with self.assertRaises(HTTPException) as caught:
                asyncio.run(
                    main.get_evaluation_report("answer", "held_out_test")
                )

        self.assertEqual(caught.exception.status_code, 404)
        self.assertEqual(
            caught.exception.detail,
            "No saved report is available for this evaluation and split.",
        )

    def test_unknown_evaluation_type_or_split_cannot_select_a_file(self):
        with self.assertRaises(HTTPException) as caught:
            asyncio.run(main.get_evaluation_report("../../data", "eval_results"))
        self.assertEqual(caught.exception.status_code, 404)

    def test_live_query_schema_includes_existing_recovery_provenance(self):
        metadata = main.QueryMetadata(
            detected_intent="Criminal",
            self_healed=False,
            chunks_retrieved=2,
            model="test-model",
            latency_ms=12.0,
            cost_usd=0.0,
            rewritten_query="bail conditions",
            rewrite_attempted=True,
            retry_attempted=True,
            retry_succeeded=False,
            retry_failed=True,
            fallback_activated=False,
            initial_chunk_ids=["chunk-a"],
            final_chunk_ids=["chunk-b"],
            case_type_filter={"initial_status": "applied_inferred"},
        )
        self.assertEqual(metadata.rewritten_query, "bail conditions")
        self.assertEqual(metadata.initial_chunk_ids, ["chunk-a"])
        self.assertEqual(metadata.final_chunk_ids, ["chunk-b"])
        self.assertTrue(metadata.retry_failed)


if __name__ == "__main__":
    unittest.main()
