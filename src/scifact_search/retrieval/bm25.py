from collections.abc import Mapping
from pathlib import Path
from pyserini.search.lucene import LuceneSearcher

from .base import Retriever
from ..lucene_indexing import build_index, INDEX_MANIFEST
from ..models import Abstract, SearchHit


class BM25Retriever(Retriever):

    def __init__(self, index_dir: Path, abstracts: Mapping[str, Abstract], *,
                 k1: float = 0.9, b: float = 0.4, searcher_factory=None):

        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("Require k1 > 0 and 0 <= b <= 1.")
        
        index_dir = Path(index_dir)
        
        if not (index_dir / INDEX_MANIFEST).is_file() or not any(index_dir.glob("segments_*")):
            raise FileNotFoundError(f"Completed BM25 index not found: {index_dir}. Run index-bm25 first.")
        
        if searcher_factory is None:            
            searcher_factory = LuceneSearcher   # searcher class
        
        self._abstracts = abstracts
        self._closed = False
        self._searcher = searcher_factory(str(index_dir))
        
        try:
            self._searcher.set_bm25(k1=k1, b=b) #choose BM25
            if self.num_documents != len(abstracts):
                raise ValueError("Index document count differs from the supplied abstract metadata.")
        except Exception:
            self.close()
            raise

    def search(self, query: str, *, top_k: int = 10) -> list[SearchHit]:
        
        if self._closed:
            raise RuntimeError("Retriever closed.")
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k out of range")
        if not query.strip():
            return []
        
        results = []   
        seen = set()

        for hit in self._searcher.search(query, k=top_k):   #run
            doc_id, score = str(hit.docid), float(hit.score)    #doc_id, score
            
            if doc_id not in self._abstracts:
                raise ValueError("Index/metadata mismatch")
            if doc_id in seen:
                raise ValueError("Duplicate")
            
            seen.add(doc_id)
            results.append(SearchHit(abstract=self._abstracts[doc_id], score=score))

        return results

    @property   #can be used without brackets
    def num_documents(self) -> int:
        return int(self._searcher.num_docs)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._searcher.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

def open_bm25_retriever(
        collection_file: Path, 
        index_root: Path,
        abstracts: Mapping[str, Abstract], 
        k1: float,
        b: float
    ) -> BM25Retriever:
    """Build or refresh the index for `model_name` if needed, then open a retriever on it."""

    index_dir = Path(index_root)
    index_dir.resolve()

    if not index_dir.exists():
        build_index(collection_file, index_dir)

    return BM25Retriever(index_dir, abstracts, k1=k1, b=b)