from typing import Protocol

from ..models import SearchHit


class Retriever(Protocol):
    def search(self, query: str, *, top_k: int = 10) -> list[SearchHit]:
        ...
