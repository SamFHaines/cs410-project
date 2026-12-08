import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Iterable
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .retrieval.encoders import Encoder, EncoderConfig, encode_texts, load_encoder

FORMAT_VERSION = 1
DENSE_MANIFEST = "dense-index.json"  # fingerprint + informational build details
EMBEDDINGS_FILE = "embeddings.npy"  # float32, one row per document, corpus-file order
DOC_IDS_FILE = "doc_ids.json"  # row i -> doc id

IndexStatus = Literal["missing", "stale", "current"]

"""
INPUT: corpus.jsonl (same file BM25 indexes)
    {"id": "####", "contents": title and abstract combined together}
OUTPUT: <index_root>/<model name>/{embeddings.npy, doc_ids.json, dense-index.json}
    Rebuilt whenever the fingerprint (model settings + document text) changes.
"""


def read_collection(collection_file: Path) -> list[tuple[str, str]]:
    collection_file = Path(collection_file)
    if not collection_file.is_file():
        raise FileNotFoundError(f"Corpus not found: {collection_file}. Run prepare first.")

    documents = []
    seen = set()
    with collection_file.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Malformed JSON on line {line_num} of {collection_file}") from e
            if (
                not isinstance(record, dict)
                or type(record.get("id")) is not str
                or type(record.get("contents")) is not str
            ):
                raise ValueError(f"Expected string 'id' and 'contents' on line {line_num}")
            if record["id"] in seen:
                raise ValueError(f"Document {record['id']} appears twice in {collection_file}")
            seen.add(record["id"])
            documents.append((record["id"], record["contents"]))

    if not documents:
        raise ValueError(f"Corpus is empty: {collection_file}")
    return documents


def texts_sha256(documents: Iterable[tuple[str, str]]) -> str:
    digest = hashlib.sha256()
    for doc_id, text in documents:
        digest.update((json.dumps([doc_id, text]) + "\n").encode("utf-8"))
    return digest.hexdigest()


def fingerprint(config: EncoderConfig, texts_hash: str) -> dict[str, Any]:
    return {
        "format_version": FORMAT_VERSION,
        "texts_sha256": texts_hash,
        "name": config.name,
        "model_id": config.model_id,
        "revision": config.revision,
        "max_seq_length": config.max_seq_length,
        "dimension": config.dimension,
        "query_prefix": config.query_prefix,
        "document_prefix": config.document_prefix,
        "normalize": config.normalize,
    }


def library_versions() -> dict[str, str | None]:
    versions = {}
    for package in ("numpy", "torch", "transformers", "sentence-transformers"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def read_manifest(index_dir: Path) -> dict[str, Any] | None:
    path = Path(index_dir) / DENSE_MANIFEST
    if not path.is_file():
        return None
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return manifest if isinstance(manifest, dict) else {}


def _npy_shape(path: Path) -> tuple[int, ...]:
    with path.open("rb") as f:
        major, _ = np.lib.format.read_magic(f)
        if major == 1:
            shape, _, _ = np.lib.format.read_array_header_1_0(f)
        elif major == 2:
            shape, _, _ = np.lib.format.read_array_header_2_0(f)
        else:
            raise ValueError(f"Unsupported .npy version {major} in {path}")
    return shape


def _files_consistent(index_dir: Path, manifest: dict[str, Any]) -> bool:
    try:
        shape = _npy_shape(index_dir / EMBEDDINGS_FILE)
        doc_ids = json.loads((index_dir / DOC_IDS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    num_documents = manifest.get("num_documents")
    return (
        shape == (num_documents, manifest.get("dimension"))
        and isinstance(doc_ids, list)
        and len(doc_ids) == num_documents
    )


def _status(index_dir: Path, expected: dict[str, Any]) -> IndexStatus:
    manifest = read_manifest(index_dir)
    if manifest is None:
        return "missing"
    if any(manifest.get(key) != value for key, value in expected.items()):
        return "stale"
    if not _files_consistent(index_dir, manifest):
        return "stale"
    return "current"


def index_status(index_dir: Path, config: EncoderConfig, collection_file: Path) -> IndexStatus:
    documents = read_collection(collection_file)
    return _status(Path(index_dir), fingerprint(config, texts_sha256(documents)))


def _check_replaceable(index_dir: Path) -> None:
    if not index_dir.exists():
        return
    if not index_dir.is_dir():
        raise ValueError(f"Index path exists and is not a directory: {index_dir}")
    if (index_dir / DENSE_MANIFEST).is_file() or not any(index_dir.iterdir()):
        return
    raise ValueError(f"Refusing to overwrite {index_dir}: it is not a dense index directory.")


def _remove_leftovers(index_dir: Path) -> None:
    for old_dir in index_dir.parent.glob(f".{index_dir.name}.old-*"):
        shutil.rmtree(old_dir, ignore_errors=True)


def _swap_into_place(new_dir: Path, index_dir: Path) -> None:
    old_dir = None
    if index_dir.exists():
        old_dir = index_dir.with_name(f".{index_dir.name}.old-{os.getpid()}")
        index_dir.rename(old_dir)
    try:
        new_dir.rename(index_dir)
    except OSError as e:
        if old_dir is not None and not index_dir.exists():
            old_dir.rename(index_dir)
        raise RuntimeError(
            f"Could not move the new index into {index_dir}; is another index-dense running?"
        ) from e
    if old_dir is not None:
        shutil.rmtree(old_dir, ignore_errors=True)


def build_dense_index(
    collection_file: Path,
    index_dir: Path,
    config: EncoderConfig,
    *,
    model: Encoder | None = None,
    device: str | None = None,
    batch_size: int = 32,
    force: bool = False,
    show_progress: bool = False,
) -> tuple[Path, bool]:
    """Return (index_dir, rebuilt). Does nothing if the existing index is current."""
    return build_embeddings_index(
        read_collection(collection_file),
        index_dir,
        config,
        model=model,
        device=device,
        batch_size=batch_size,
        force=force,
        show_progress=show_progress,
    )


def build_embeddings_index(
    documents: list[tuple[str, str]],
    index_dir: Path,
    config: EncoderConfig,
    *,
    model: Encoder | None = None,
    device: str | None = None,
    batch_size: int = 32,
    force: bool = False,
    show_progress: bool = False,
) -> tuple[Path, bool]:
    index_dir = Path(index_dir).resolve()
    if not documents:
        raise ValueError("Cannot build an index from no documents.")
    if len({doc_id for doc_id, _ in documents}) != len(documents):
        raise ValueError("Document ids must be unique.")
    expected = fingerprint(config, texts_sha256(documents))

    if not force and _status(index_dir, expected) == "current":
        return index_dir, False

    _check_replaceable(index_dir)
    if model is None:
        model = load_encoder(config, device)

    index_dir.parent.mkdir(parents=True, exist_ok=True)
    _remove_leftovers(index_dir)
    temp_dir = Path(tempfile.mkdtemp(dir=index_dir.parent, prefix=f".{index_dir.name}.tmp-"))
    try:
        temp_dir.chmod(0o755)  # mkdtemp creates 0700; match the other index directories
        embeddings = encode_texts(
            model,
            [text for _, text in documents],
            prefix=config.document_prefix,
            normalize=config.normalize,
            batch_size=batch_size,
            show_progress=show_progress,
        )
        if embeddings.shape[1] != config.dimension:
            raise ValueError(
                f"Encoder produced {embeddings.shape[1]} dimensions; "
                f"config says {config.dimension}."
            )
        np.save(temp_dir / EMBEDDINGS_FILE, embeddings)
        (temp_dir / DOC_IDS_FILE).write_text(
            json.dumps([doc_id for doc_id, _ in documents]), encoding="utf-8"
        )
        manifest = {
            **expected,
            "num_documents": len(documents),
            "device": str(getattr(model, "device", device)),
            "batch_size": batch_size,
            "versions": library_versions(),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        (temp_dir / DENSE_MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        _swap_into_place(temp_dir, index_dir)
    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)

    return index_dir, True


def load_dense_index(index_dir: Path) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    index_dir = Path(index_dir)
    manifest = read_manifest(index_dir)
    if manifest is None:
        raise FileNotFoundError(f"Dense index not found: {index_dir}. Run index-dense first.")
    if not manifest or not _files_consistent(index_dir, manifest):
        raise ValueError(
            f"Dense index at {index_dir} is incomplete or corrupt. "
            f"Rebuild it with index-dense --force."
        )

    embeddings = np.load(index_dir / EMBEDDINGS_FILE, allow_pickle=False)
    doc_ids = json.loads((index_dir / DOC_IDS_FILE).read_text(encoding="utf-8"))
    if not all(type(doc_id) is str for doc_id in doc_ids) or len(set(doc_ids)) != len(doc_ids):
        raise ValueError(f"Invalid doc_ids in {index_dir}. Rebuild it with index-dense --force.")
    return embeddings, doc_ids, manifest
