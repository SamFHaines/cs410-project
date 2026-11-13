from collections import Counter
from collections.abc import Iterable, Mapping
import csv
from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path
import re
from statistics import median
from typing import Literal

from .dataset import SciFactDataset
from .export import _render_document
from .models import Abstract, EvidenceLabel, Split

'''
Rule-based claim-type labels for failure analysis: one row per evaluable claim (a claim with at
least one SUPPORT/CONTRADICT abstract), keyed by claim_id so per-claim scores from any retrieval
method can be joined on it. The rules are heuristics; see README "Claim-type labels".
'''

STOPWORDS = frozenset("""
a an the and or but if of to in on at by for with from as into onto over under than then
is are was were be been being am do does did doing has have had having can could may might
must shall should will would this that these those it its it's they them their there here
which who whom whose what when where why how such so very also both each either all any
some more most other own same only just about after before between during through via
""".split())

WORD_PATTERN = re.compile(r"[^\W_]+")

# Lowercase or sentence-initial capital only, so "NO" (nitric oxide) is not a negation.
NEGATION_PATTERN = re.compile(
    r"\b(?:[Nn]ot|[Nn]o|[Nn]ever|[Nn]either|[Nn]or|[Nn]one|[Ww]ithout|[Cc]annot)\b|n't\b"
)

# A figure: a digit that starts a token and is not part of a name (APOE4, IL-6, Arp2/3, +1),
# a chemical position (3-kinase, 3,4-biphosphate), or "type 1"; or a spelled-out quantity.
NUMBER_PATTERN = re.compile(
    r"(?<![\w/(,.+-])(?<![Tt]ype )\d(?![\d,]*-[a-z])"
    r"|\b(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty"
    r"|fifty|hundred|hundreds|thousand|thousands|million|millions|billion|percent|twice"
    r"|half)\b|\b\w+-fold\b",
    re.IGNORECASE,
)

# Acronyms and gene/protein-style symbols: two or more capitals (DNA, mRNA, UK), a letter followed
# by a digit (ADAR1, IL-6, p53), or Greek letters (TNF-α). A single leading capital does not
# count, and digit-then-letter tokens (50mg, 2-fold) are units, not names.
SYMBOL_PATTERN = re.compile(r"[A-Z][^\sA-Z]*[A-Z]|[A-Za-z]-?\d|[\u0370-\u03ff]")

# Rare corpus terms catch drug, chemical and organism names (varenicline, clostridium) that have
# no capitals or digits. Terms absent from the corpus cannot help keyword matching, so df >= 1.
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
        w for w in WORD_PATTERN.findall(text.lower())
        if w not in STOPWORDS and (len(w) > 1 or w.isdigit())
    }


def word_overlap(claim_text: str, abstract_texts: Iterable[str]) -> float:
    """Fraction of the claim's content words found in the best-matching abstract, 4 decimals."""
    claim_words = content_words(claim_text)
    if not claim_words:
        return 0.0
    best = max(
        (len(claim_words & content_words(text)) / len(claim_words) for text in abstract_texts),
        default=0.0,
    )
    return round(best, 4)


def has_negation(text: str) -> bool:
    return NEGATION_PATTERN.search(text) is not None


def has_number(text: str) -> bool:
    return NUMBER_PATTERN.search(text) is not None


def has_acronym_or_symbol(text: str) -> bool:
    return any(SYMBOL_PATTERN.search(token) for token in text.split())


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


def claim_length(text: str) -> int:
    return len(text.split())


def label_claims(dataset: SciFactDataset,
                 split: Split) -> tuple[list[ClaimTypes], ClaimTypeCutoffs]:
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
        symbol = has_acronym_or_symbol(claim.text)
        rare = has_rare_term(claim.text, df)
        raw.append({
            "claim_id": claim_id,
            "word_overlap": word_overlap(claim.text, (_render_document(a) for a in evidence)),
            "has_negation": has_negation(claim.text),
            "has_number": has_number(claim.text),
            "has_acronym_or_symbol": symbol,
            "has_rare_term": rare,
            "has_specialized_name": symbol or rare,
            "claim_length": claim_length(claim.text),
            "label": labels.pop(),
            "num_relevant": len(evidence),
        })

    cutoffs = ClaimTypeCutoffs(
        split=split,
        num_claims=len(raw),
        overlap_median=float(median(r["word_overlap"] for r in raw)),
        length_median=float(median(r["claim_length"] for r in raw)),
        rare_term_max_df=RARE_TERM_MAX_DF,
    )
    # Values equal to the median fall on the low/short side for both cutoffs.
    rows = [
        ClaimTypes(
            **r,
            low_overlap=r["word_overlap"] <= cutoffs.overlap_median,
            length_bucket="short" if r["claim_length"] <= cutoffs.length_median else "long",
        )
        for r in raw
    ]
    return rows, cutoffs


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
