import csv
import json
import random
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from statistics import median
from typing import Literal

from .dataset import SciFactDataset
from .export import _render_document
from .models import Abstract, Claim, EvidenceLabel, Split

STOPWORDS = frozenset(
    """
a an the and or but if of to in on at by for with from as into onto over under than then
is are was were be been being am do does did doing has have had having can could may might
must shall should will would this that these those it its it's they them their there here
which who whom whose what when where why how such so very also both each either all any
some more most other own same only just about after before between during through via
""".split()
)

WORD_PATTERN = re.compile(r"[^\W_]+")

NEGATION_PATTERN = re.compile(
    r"\b(?:[Nn]ot|[Nn]o|[Nn]ever|[Nn]either|[Nn]or|[Nn]one|[Ww]ithout|[Cc]annot)\b|n't\b"
)

NUMBER_PATTERN = re.compile(
    r"(?<![\w/(,.+-])(?<![Tt]ype )\d(?![\d,]*-[a-z])"
    r"|\b(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty"
    r"|fifty|hundred|hundreds|thousand|thousands|million|millions|billion|percent|twice"
    r"|half)\b|\b\w+-fold\b",
    re.IGNORECASE,
)

SYMBOL_PATTERN = re.compile(r"[A-Z][^\sA-Z]*[A-Z]|[A-Za-z]-?\d|[\u0370-\u03ff]")

RARE_TERM_MAX_DF = 5
RARE_TERM_MIN_LENGTH = 4

LengthBucket = Literal["short", "long"]


@dataclass(frozen=True, slots=True)
class ClaimTypes:
    claim_id: str
    word_overlap: float
    low_overlap: bool
    has_negation: bool
    has_number: bool
    has_acronym_or_symbol: bool
    has_rare_term: bool
    has_specialized_name: bool
    claim_length: int
    length_bucket: LengthBucket
    label: EvidenceLabel
    num_relevant: int


@dataclass(frozen=True, slots=True)
class ClaimTypeCutoffs:
    split: Split
    num_claims: int
    overlap_median: float
    length_median: float
    rare_term_max_df: int


def content_words(text: str) -> set[str]:
    return {
        w
        for w in WORD_PATTERN.findall(text.lower())
        if w not in STOPWORDS and (len(w) > 1 or w.isdigit())
    }


def word_overlap(claim_text: str, abstract_texts: Iterable[str]) -> float:
    claim_words = content_words(claim_text)
    if not claim_words:
        return 0.0
    best = max(
        (len(claim_words & content_words(text)) / len(claim_words) for text in abstract_texts),
        default=0.0,
    )
    return round(best, 4)


def document_frequencies(abstracts: Iterable[Abstract]) -> Counter[str]:
    df: Counter[str] = Counter()
    for abstract in abstracts:
        df.update(set(WORD_PATTERN.findall(_render_document(abstract).lower())))
    return df


def has_rare_term(text: str, df: Mapping[str, int], max_df: int = RARE_TERM_MAX_DF) -> bool:
    return any(
        w.isalpha() and len(w) >= RARE_TERM_MIN_LENGTH and 1 <= df.get(w, 0) <= max_df
        for w in content_words(text)
    )


def label_claims(
    dataset: SciFactDataset, split: Split
) -> tuple[list[ClaimTypes], ClaimTypeCutoffs]:
    if split == "test":
        raise ValueError("Claim types need relevance judgments; use the train or dev split.")

    claims = dataset.claims[split]
    claim_ids = sorted(dataset.evaluation_query_ids(split), key=int)
    if not claim_ids:
        raise ValueError(f"No evaluable claims in split {split!r}.")
    df = document_frequencies(dataset.abstracts.values())

    raw = []
    for claim_id in claim_ids:
        claim = claims[claim_id]
        evidence = claim.evidence or {}
        labels = {e.label for evidence_sets in evidence.values() for e in evidence_sets}
        if len(labels) != 1:
            raise ValueError(f"Claim {claim_id} has evidence labels {labels}; expected one.")
        symbol = SYMBOL_PATTERN.search(claim.text) is not None
        rare = has_rare_term(claim.text, df)
        raw.append(
            {
                "claim_id": claim_id,
                "word_overlap": word_overlap(claim.text, (_render_document(a) for a in evidence)),
                "has_negation": NEGATION_PATTERN.search(claim.text) is not None,
                "has_number": NUMBER_PATTERN.search(claim.text) is not None,
                "has_acronym_or_symbol": symbol,
                "has_rare_term": rare,
                "has_specialized_name": symbol or rare,
                "claim_length": len(claim.text.split()),
                "label": labels.pop(),
                "num_relevant": len(evidence),
            }
        )

    cutoffs = ClaimTypeCutoffs(
        split=split,
        num_claims=len(raw),
        overlap_median=float(median(r["word_overlap"] for r in raw)),
        length_median=float(median(r["claim_length"] for r in raw)),
        rare_term_max_df=RARE_TERM_MAX_DF,
    )
    rows = [
        ClaimTypes(
            **r,
            low_overlap=r["word_overlap"] <= cutoffs.overlap_median,
            length_bucket="short" if r["claim_length"] <= cutoffs.length_median else "long",
        )
        for r in raw
    ]
    return rows, cutoffs


CHECK_COLUMNS = (
    "low_overlap",
    "has_negation",
    "has_number",
    "has_acronym_or_symbol",
    "has_rare_term",
    "has_specialized_name",
)


def stratified_sample(
    rows: Sequence[ClaimTypes], n: int, min_each: int, seed: int
) -> list[ClaimTypes]:
    order = list(rows)
    random.Random(seed).shuffle(order)
    need = {(column, value): min_each for column in CHECK_COLUMNS for value in (True, False)}
    chosen: list[ClaimTypes] = []

    def covers(row: ClaimTypes) -> int:
        return sum(need[(c, getattr(row, c))] > 0 for c in CHECK_COLUMNS)

    while any(need.values()):
        candidates = [row for row in order if row not in chosen and covers(row)]
        if not candidates:
            raise ValueError(
                f"Not enough claims to get {min_each} positives and negatives "
                f"for every label column."
            )
        best = max(candidates, key=covers)
        chosen.append(best)
        for column in CHECK_COLUMNS:
            key = (column, getattr(best, column))
            need[key] = max(need[key] - 1, 0)
    if len(chosen) > n:
        raise ValueError(f"Meeting the minimums takes {len(chosen)} claims, more than n={n}.")
    chosen += [row for row in order if row not in chosen][: n - len(chosen)]
    if len(chosen) < n:
        raise ValueError(f"Only {len(chosen)} claims are available, fewer than n={n}.")
    return sorted(chosen, key=lambda row: int(row.claim_id))


def write_label_sample(
    rows: Sequence[ClaimTypes],
    claims: Mapping[str, Claim],
    file: Path,
    *,
    n: int,
    min_each: int,
    seed: int,
) -> dict[str, tuple[int, int]]:
    sample = stratified_sample(rows, n, min_each, seed)
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["claim_id", "claim", *CHECK_COLUMNS, *(f"{c}_correct" for c in CHECK_COLUMNS), "notes"]
        )
        for row in sample:
            writer.writerow(
                [
                    row.claim_id,
                    claims[row.claim_id].text,
                    *(getattr(row, c) for c in CHECK_COLUMNS),
                    *([""] * len(CHECK_COLUMNS)),
                    "",
                ]
            )

    counts = {
        c: (sum(getattr(r, c) for r in sample), sum(not getattr(r, c) for r in sample))
        for c in CHECK_COLUMNS
    }
    file.with_name(file.name + ".json").write_text(
        json.dumps(
            {
                "n": n,
                "min_each": min_each,
                "seed": seed,
                "counts": {c: {"positive": p, "negative": q} for c, (p, q) in counts.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return counts


def write_claim_types(rows: Iterable[ClaimTypes], cutoffs: ClaimTypeCutoffs, file: Path) -> int:
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    columns = [f.name for f in fields(ClaimTypes)]

    rows_written = 0
    with file.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))
            rows_written += 1

    file.with_name(file.name + ".json").write_text(
        json.dumps(asdict(cutoffs), indent=2), encoding="utf-8"
    )
    return rows_written
