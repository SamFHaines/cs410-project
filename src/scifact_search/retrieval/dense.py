from .base import Retriever
from ..models import SearchHit
from sentence_transformers import SentenceTransformer

class DenseRetriever(Retriever):
    def search(self, query: str, *, top_k: int = 10) -> list[SearchHit]:
        ...
