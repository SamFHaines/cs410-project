from .base import Retriever
from ..models import SearchHit


class BM25Retriever(Retriever):
    def search(self, query: str, *, top_k: int = 10) -> list[SearchHit]:
        ...
