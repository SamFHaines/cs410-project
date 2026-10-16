from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Mapping


Split = Literal["train", "dev", "test"]
EvidenceLabel = Literal["SUPPORT", "CONTRADICT"]


@dataclass(frozen=True, slots=True)
class Sentence:
    index: int
    text: str


@dataclass(frozen=True, slots=True)
class Abstract:
    doc_id: str
    title: str = field(compare=False)
    sentences: tuple[Sentence, ...] = field(compare=False)
    structured: bool = field(compare=False)


@dataclass(frozen=True, slots=True)
class Evidence:
    label: EvidenceLabel
    sentences: tuple[Sentence, ...]

    @property
    def sentence_indices(self) -> tuple[int, ...]:
        return tuple(s.index for s in self.sentences)


@dataclass(frozen=True, slots=True)
class Claim:
    claim_id: str
    text: str
    split: Split
    cited_abstracts: tuple[Abstract, ...] | None
    evidence: Mapping[Abstract, tuple[Evidence, ...]] | None


@dataclass(frozen=True, slots=True)
class Query:
    query_id: str
    text: str


@dataclass(frozen=True, slots=True)
class SearchHit:
    abstract: Abstract
    score: float


@dataclass(frozen=True, slots=True)
class PreparedDataset:
    root: Path
    collection_file: Path
    query_files: Mapping[Split, Path]
    topic_files: Mapping[Split, Path]
    qrels_files: Mapping[Split, Path]
    evaluation_query_ids: Mapping[Split, tuple[str, ...]]
