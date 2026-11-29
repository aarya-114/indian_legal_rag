"""Build and persist the project's rank-bm25 index."""

import argparse
import hashlib
import importlib.metadata
import json
import logging
import os
import pickle
import re
import struct
import sys
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

INDEX_FORMAT_VERSION = 1
INDEX_MAGIC = b"ILRAGBM25\x01"
TOKENIZER_VERSION = "legal_reference_tokens_v1"
DEFAULT_CHUNKS_PATH = Path("data/processed/chunks.json")
DEFAULT_INDEX_PATH = Path("data/indexes/bm25_index.pkl")
HASH_BUFFER_BYTES = 1024 * 1024


class BM25IndexError(RuntimeError):
    """A saved BM25 index cannot be safely used with the current corpus."""


def preprocess_for_bm25(text: str) -> list[str]:
    """Tokenize prose normally while preserving identifiers in legal citations.

    Short English words remain filtered. Short numeric/alphabetic components
    are retained only when parsed as part of a section/article reference.
    """
    lowered = text.lower()
    tokens = [
        token for token in re.sub(r"[^\w\s]", " ", lowered).split()
        if len(token) > 2
    ]

    reference_pattern = re.compile(
        r"\b(?P<kind>sections?|articles?|secs?\.?)\s*"
        r"(?P<first>\d+[a-z]?(?:\s*\(\s*[a-z0-9]+\s*\))*)"
        r"(?P<more>(?:\s*(?:,|and|&)\s*"
        r"(?:(?:sections?|articles?|secs?\.?)\s*)?"
        r"\d+[a-z]?(?:\s*\(\s*[a-z0-9]+\s*\))*)*)",
        re.IGNORECASE,
    )
    for match in reference_pattern.finditer(lowered):
        kind = match.group("kind").rstrip(".")
        kind = "section" if kind.startswith("sec") or kind.startswith("section") else "article"
        references = [match.group("first")]
        references.extend(re.findall(
            r"(?:,|and|&)\s*(?:(?:sections?|articles?|secs?\.?)\s*)?"
            r"(\d+[a-z]?(?:\s*\(\s*[a-z0-9]+\s*\))*)",
            match.group("more"),
            flags=re.IGNORECASE,
        ))
        for reference in references:
            components = re.findall(r"[a-z0-9]+", reference.lower())
            if not components:
                continue
            # Longer components already survived ordinary tokenization;
            # append only short components that it intentionally filtered.
            tokens.extend(component for component in components if len(component) <= 2)
            # Prefixes retain useful partial matches (e.g. Section 13 and
            # Section 13(1)) while the final token preserves the full cite.
            tokens.extend(
                "_".join([kind, *components[:index]])
                for index in range(1, len(components) + 1)
            )
    return tokens


def get_bm25_class():
    """Import rank-bm25 lazily so the standalone index command stays isolated."""
    from rank_bm25 import BM25Okapi

    return BM25Okapi


def rank_bm25_version() -> str:
    try:
        return importlib.metadata.version("rank-bm25")
    except importlib.metadata.PackageNotFoundError:
        return "unavailable"


def resolve_index_path(index_path=None) -> Path:
    configured_path = index_path or os.getenv(
        "BM25_INDEX_PATH", str(DEFAULT_INDEX_PATH)
    )
    return Path(configured_path)


def corpus_fingerprint(chunks_path) -> str:
    """Return SHA-256 of the exact UTF-8 JSON file bytes using bounded memory."""
    digest = hashlib.sha256()
    with open(chunks_path, "rb") as source:
        while True:
            block = source.read(HASH_BUFFER_BYTES)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _header(chunks_sha256: str, chunk_count: int) -> dict:
    return {
        "format_version": INDEX_FORMAT_VERSION,
        "tokenizer_version": TOKENIZER_VERSION,
        "chunks_sha256": chunks_sha256,
        "chunk_count": chunk_count,
        "rank_bm25_version": rank_bm25_version(),
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
        "index_class": "rank_bm25.BM25Okapi",
    }


def _read_header(handle) -> dict:
    if handle.read(len(INDEX_MAGIC)) != INDEX_MAGIC:
        raise BM25IndexError("Saved BM25 index has an unknown file format.")
    length_bytes = handle.read(4)
    if len(length_bytes) != 4:
        raise BM25IndexError("Saved BM25 index header is incomplete.")
    header_length = struct.unpack(">I", length_bytes)[0]
    if header_length > 64 * 1024:
        raise BM25IndexError("Saved BM25 index header is invalid.")
    raw_header = handle.read(header_length)
    if len(raw_header) != header_length:
        raise BM25IndexError("Saved BM25 index header is incomplete.")
    try:
        return json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BM25IndexError("Saved BM25 index header is invalid.") from exc


def save_bm25_index(bm25, index_path, chunks_sha256: str, chunk_count: int) -> Path:
    """Write one self-describing index file and atomically replace its target."""
    destination = resolve_index_path(index_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    header_bytes = json.dumps(
        _header(chunks_sha256, chunk_count), sort_keys=True
    ).encode("utf-8")
    if len(header_bytes) > 64 * 1024:
        raise BM25IndexError("BM25 index metadata exceeds the supported size.")

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=destination.parent,
            prefix=f".{destination.name}.", suffix=".tmp", delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            temp_file.write(INDEX_MAGIC)
            temp_file.write(struct.pack(">I", len(header_bytes)))
            temp_file.write(header_bytes)
            # Pickle is only loaded from this application's trusted persistent
            # directory; never point BM25_INDEX_PATH at an untrusted file.
            pickle.dump(bm25, temp_file, protocol=pickle.HIGHEST_PROTOCOL)
            temp_file.flush()
            os.fsync(temp_file.fileno())
        os.replace(temp_path, destination)
    except Exception:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise
    return destination


def load_bm25_index(index_path, chunks_path, chunk_count: int):
    """Validate corpus/runtime metadata before deserializing the saved index."""
    source_path = Path(chunks_path)
    path = resolve_index_path(index_path)
    if not path.is_file():
        raise BM25IndexError(
            f"Saved BM25 index is missing: {path}. Build it with "
            "python -m src.retrieval.bm25_index --chunks "
            f"{source_path} --index {path}."
        )

    current_header = _header(corpus_fingerprint(source_path), chunk_count)
    try:
        with open(path, "rb") as index_file:
            saved_header = _read_header(index_file)
            for field in (
                "format_version", "tokenizer_version", "chunks_sha256", "chunk_count",
                "rank_bm25_version", "python_version", "index_class",
            ):
                if saved_header.get(field) != current_header[field]:
                    raise BM25IndexError(
                        f"Saved BM25 index validation failed: {field} does not "
                        "match the current corpus/runtime. Rebuild it explicitly "
                        "with python -m src.retrieval.bm25_index --force."
                    )
            bm25 = pickle.load(index_file)
    except BM25IndexError:
        raise
    except Exception as exc:
        raise BM25IndexError(
            "Saved BM25 index is corrupt or incompatible. Rebuild it explicitly "
            "with python -m src.retrieval.bm25_index --force."
        ) from exc

    if (
        type(bm25).__module__ != "rank_bm25"
        or type(bm25).__name__ != "BM25Okapi"
        or getattr(bm25, "corpus_size", None) != chunk_count
    ):
        raise BM25IndexError(
            "Saved BM25 index content does not match its metadata. Rebuild it "
            "explicitly with python -m src.retrieval.bm25_index --force."
        )
    return bm25


def build_bm25_index(chunks_path=None, index_path=None, force=False) -> Path:
    """Build an index explicitly from chunks JSON; never invoked implicitly."""
    source_path = Path(chunks_path or DEFAULT_CHUNKS_PATH)
    destination = resolve_index_path(index_path)
    if destination.exists() and not force:
        raise BM25IndexError(
            f"BM25 index already exists at {destination}; use --force to rebuild."
        )

    logger.info("Fingerprinting BM25 source corpus: %s", source_path)
    fingerprint = corpus_fingerprint(source_path)
    logger.info("Loading chunks for BM25 index creation: %s", source_path)
    with open(source_path, "r", encoding="utf-8") as chunks_file:
        chunks = json.load(chunks_file)
    if not isinstance(chunks, list) or any(
        not isinstance(chunk, dict)
        or not isinstance(chunk.get("text"), str)
        or not isinstance(chunk.get("chunk_id"), str)
        for chunk in chunks
    ):
        raise BM25IndexError(
            "Chunk data must be a JSON list with string text and chunk_id fields."
        )

    logger.warning(
        "Building BM25 index for %d chunks. This is a memory-intensive operation.",
        len(chunks),
    )
    tokenized_corpus = [preprocess_for_bm25(chunk["text"]) for chunk in chunks]
    bm25 = get_bm25_class()(tokenized_corpus)
    if corpus_fingerprint(source_path) != fingerprint:
        raise BM25IndexError(
            "Chunk data changed while the BM25 index was being built; no index "
            "was saved. Retry with a stable corpus file."
        )
    saved_path = save_bm25_index(bm25, destination, fingerprint, len(chunks))
    logger.info("Saved BM25 index for %d chunks to %s", len(chunks), saved_path)
    return saved_path


def main(argv=None):
    try:
        from dotenv import load_dotenv
    except ImportError:
        # Shell configuration remains usable; dotenv is optional for help and
        # otherwise part of the application's declared runtime dependencies.
        pass
    else:
        load_dotenv()
    parser = argparse.ArgumentParser(
        description="Build the persistent BM25 index from processed chunks."
    )
    parser.add_argument("--chunks", default=str(DEFAULT_CHUNKS_PATH))
    parser.add_argument(
        "--index", default=os.getenv("BM25_INDEX_PATH", str(DEFAULT_INDEX_PATH))
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Explicitly replace an existing saved BM25 index.",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        path = build_bm25_index(args.chunks, args.index, force=args.force)
    except Exception as exc:
        parser.exit(2, f"BM25 index build failed: {exc}\n")
    print(f"BM25 index ready: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
