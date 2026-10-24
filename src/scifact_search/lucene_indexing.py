import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys


INDEX_MANIFEST = "bm25-index.json"  #corpus hash, Pyserini version, indexing order, etc.

'''
INPUT: corpus.jsonl
    corpus structure:
    {"id": ####, "contents": title and abstract combined together}
    contents -> indexing
OUTPUT: index files
'''

def build_index(collection_file: Path, index_dir: Path) -> Path:

    collection_file = Path(collection_file).resolve()
    index_dir = Path(index_dir).resolve()

    if not collection_file.is_file():
        raise FileNotFoundError(f"Corpus not found: {collection_file}.")
    
    pyserini_version = version("pyserini")
    
    with collection_file.open("rb") as source:
        corpus_hash = hashlib.file_digest(source, "sha256").hexdigest() #fingerprint

    command = [
        sys.executable, "-B", "-m", "pyserini.index.lucene",
        "--collection", "JsonCollection", 
        "--input", str(collection_file.parent),
        "--index", str(index_dir), 
        "--generator", "DefaultLuceneDocumentGenerator",
        "--threads", "1", 
        "--storePositions", "--storeDocvectors", "--storeRaw",
    ]

    index_dir.mkdir(parents=True, exist_ok=False)
    
    log_path = index_dir / "indexing.log"
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
    
    if result.returncode != 0 or not any(index_dir.glob("segments_*")):
        raise RuntimeError(f"Indexing failed; see {log_path}. Check Python/Pyserini/Java setup.")
    
    manifest = {
        "collection_sha256": corpus_hash,
        "pyserini_version": pyserini_version,
        "analyzer": "Pyserini/Anserini default English analyzer",
        "command": command,
    }
    (index_dir / INDEX_MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    
    return index_dir
