import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from src.retrieval import bm25_index


class FakeBM25Okapi:
    """Tiny pickleable stand-in so persistence tests need no corpus/deps."""

    __module__ = "rank_bm25"

    def __init__(self, corpus):
        self.corpus_size = len(corpus)
        self.doc_freqs = [dict.fromkeys(tokens, 1) for tokens in corpus]
        self.doc_len = [len(tokens) for tokens in corpus]
        self.idf = {token: 1.0 for doc in corpus for token in doc}


FakeBM25Okapi.__name__ = "BM25Okapi"


class BM25IndexPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.chunks_path = self.root / "chunks.json"
        self.index_path = self.root / "bm25_index.pkl"
        self.chunks = [
            {"chunk_id": "c1", "text": "anticipatory bail conditions"},
            {"chunk_id": "c2", "text": "Section 11A punishment"},
        ]
        self.chunks_path.write_text(
            json.dumps(self.chunks), encoding="utf-8"
        )
        self.rank_module = types.ModuleType("rank_bm25")
        self.rank_module.BM25Okapi = FakeBM25Okapi
        self.rank_module.FakeBM25Okapi = FakeBM25Okapi
        self.modules_patch = patch.dict(
            sys.modules, {"rank_bm25": self.rank_module}
        )
        self.modules_patch.start()
        self.addCleanup(self.modules_patch.stop)
        self.addCleanup(self.temp_dir.cleanup)

    def build_with_fake(self):
        with patch.object(bm25_index, "get_bm25_class", return_value=FakeBM25Okapi):
            return bm25_index.build_bm25_index(
                self.chunks_path, self.index_path
            )

    def test_build_and_load_round_trip_for_synthetic_chunks(self):
        self.build_with_fake()

        loaded = bm25_index.load_bm25_index(
            self.index_path, self.chunks_path, len(self.chunks)
        )

        self.assertEqual(loaded.corpus_size, 2)
        self.assertEqual(loaded.doc_freqs[0], {"anticipatory": 1, "bail": 1, "conditions": 1})
        self.assertTrue(self.index_path.is_file())

    def test_changed_corpus_fingerprint_rejects_saved_index(self):
        self.build_with_fake()
        self.chunks_path.write_text(
            json.dumps(self.chunks + [{"chunk_id": "c3", "text": "new corpus"}]),
            encoding="utf-8",
        )

        with self.assertRaisesRegex(bm25_index.BM25IndexError, "chunks_sha256"):
            bm25_index.load_bm25_index(
                self.index_path, self.chunks_path, len(self.chunks) + 1
            )

    def test_chunk_count_mismatch_rejects_saved_index(self):
        self.build_with_fake()

        with self.assertRaisesRegex(bm25_index.BM25IndexError, "chunk_count"):
            bm25_index.load_bm25_index(
                self.index_path, self.chunks_path, len(self.chunks) + 1
            )

    def test_old_tokenizer_index_is_rejected_before_deserialization(self):
        with patch.object(bm25_index, "TOKENIZER_VERSION", "legacy_tokenizer_v0"):
            self.build_with_fake()

        with (
            patch.object(bm25_index.pickle, "load") as deserialize,
            self.assertRaisesRegex(bm25_index.BM25IndexError, "tokenizer_version"),
        ):
            bm25_index.load_bm25_index(
                self.index_path, self.chunks_path, len(self.chunks)
            )

        deserialize.assert_not_called()

    def test_corrupt_index_fails_with_rebuild_guidance(self):
        self.index_path.write_bytes(b"not a bm25 index")

        with self.assertRaisesRegex(bm25_index.BM25IndexError, "unknown file format"):
            bm25_index.load_bm25_index(
                self.index_path, self.chunks_path, len(self.chunks)
            )

    def test_failed_write_keeps_previous_index_and_removes_temporary_file(self):
        self.index_path.write_bytes(b"previous index")
        index = FakeBM25Okapi([["one"]])

        with patch.object(bm25_index.pickle, "dump", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                bm25_index.save_bm25_index(index, self.index_path, "abc", 1)

        self.assertEqual(self.index_path.read_bytes(), b"previous index")
        self.assertEqual(list(self.root.glob("*.tmp")), [])

    def test_existing_index_is_not_rebuilt_without_force(self):
        self.build_with_fake()
        previous_bytes = self.index_path.read_bytes()

        with self.assertRaisesRegex(bm25_index.BM25IndexError, "already exists"):
            bm25_index.build_bm25_index(self.chunks_path, self.index_path)

        self.assertEqual(self.index_path.read_bytes(), previous_bytes)

    def test_force_explicitly_replaces_existing_index(self):
        self.build_with_fake()
        with (
            patch.object(bm25_index, "get_bm25_class", return_value=FakeBM25Okapi),
            patch.object(
                bm25_index, "save_bm25_index", wraps=bm25_index.save_bm25_index
            ) as save_index,
        ):
            bm25_index.build_bm25_index(
                self.chunks_path, self.index_path, force=True
            )
        save_index.assert_called_once()
        self.assertTrue(self.index_path.is_file())


if __name__ == "__main__":
    unittest.main()
