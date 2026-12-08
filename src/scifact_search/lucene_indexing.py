import hashlib
import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

INDEX_MANIFEST = "bm25-index.json"  # corpus hash, Pyserini version, indexing order, etc.

"""
INPUT: corpus.jsonl
    corpus structure:
    {"id": ####, "contents": title and abstract combined together}
    contents -> indexing
OUTPUT: index files
"""


def build_index(collection_file: Path, index_dir: Path, *, reuse_existing: bool = False) -> Path:

    collection_file = Path(collection_file).resolve()
    index_dir = Path(index_dir).resolve()

    if not collection_file.is_file():
        raise FileNotFoundError(f"Corpus not found: {collection_file}.")

    pyserini_version = version("pyserini")

    with collection_file.open("rb") as source:
        corpus_hash = hashlib.file_digest(source, "sha256").hexdigest()  # fingerprint

    command = [
        sys.executable,
        "-B",
        "-m",
        "pyserini.index.lucene",
        "--collection",
        "JsonCollection",
        "--input",
        str(collection_file.parent),
        "--index",
        str(index_dir),
        "--generator",
        "DefaultLuceneDocumentGenerator",
        "--threads",
        "1",
        "--storePositions",
        "--storeDocvectors",
        "--storeRaw",
    ]

    manifest = {
        "collection_sha256": corpus_hash,
        "pyserini_version": pyserini_version,
        "analyzer": "Pyserini/Anserini default English analyzer",
        "command": command,
    }

    def _is_valid_manifest(manifest_path: Path) -> bool:
        if (
            not manifest_path.exists()
            or not manifest_path.is_file()
            or manifest_path.name != INDEX_MANIFEST
        ):
            return False
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest_str = f.read()
            decoded = json.loads(manifest_str)
        except (json.JSONDecodeError, OSError):
            return False
        if not isinstance(decoded, dict):
            return False
        return (
            manifest.get("collection_sha256") == decoded.get("collection_sha256")
            and manifest.get("pyserini_version") == decoded.get("pyserini_version")
            and manifest.get("analyzer") == decoded.get("analyzer")
        )

    reuse_existing = reuse_existing and index_dir.exists()

    if reuse_existing and not index_dir.is_dir():
        raise ValueError(f"Cannot reuse {index_dir!s} because it does not exist.")
    elif reuse_existing and len(tuple(x for x in index_dir.glob("segments_*") if x.is_file())) == 0:
        raise ValueError(
            f"Cannot reuse {index_dir!s} because it does not contain any valid segments."
        )
    elif reuse_existing and not _is_valid_manifest(index_dir / INDEX_MANIFEST):
        raise ValueError(
            f"Cannot reuse {index_dir!s} because the stored index was built under "
            "a different corpus or a different version of this program."
        )
    elif reuse_existing:
        return index_dir

    index_dir.mkdir(parents=True, exist_ok=False)

    log_path = index_dir / "indexing.log"
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)

    if result.returncode != 0 or not any(index_dir.glob("segments_*")):
        raise RuntimeError(f"Indexing failed; see {log_path}. Check Python/Pyserini/Java setup.")

    (index_dir / INDEX_MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return index_dir
