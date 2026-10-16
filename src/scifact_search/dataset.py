from collections import Counter
from collections.abc import Iterator
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any, get_args, Mapping

from .models import (
    Abstract,
    Claim,
    Evidence,
    EvidenceLabel,
    PreparedDataset,
    Query,
    Sentence,
    Split,
)


def _read_jsonl(file: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    with open(file, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                parsed_object = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Malformed JSON found on line {line_num}") from e
            if not isinstance(parsed_object, dict):
                raise TypeError(f"Invalid object found on line {line_num}")
            yield line_num, parsed_object


def _check_keys(record: dict[str, Any], required_fields: dict[str, type], line_num: int) -> None:
    missing_keys = required_fields.keys() - record.keys()
    if missing_keys:
        raise KeyError(f"Missing keys {str(missing_keys)} found on line {line_num}")
    improperly_typed_keys = {
        k for k in required_fields if type(record[k]) is not required_fields[k]
    }
    if improperly_typed_keys:
        raise TypeError(
            f"Invalid type for fields {str(improperly_typed_keys)} found on line {line_num}"
        )


def _check_list_type(to_check: list, expected_type: type, line_num: int) -> None:
    if not all(type(x) is expected_type for x in to_check):
        raise TypeError(f"Malformed record found on line {line_num}")


def _load_abstracts(file: Path) -> Mapping[str, Abstract]:
    required_fields = {
        "doc_id": int,
        "title": str,
        "abstract": list,
        "structured": bool
    }
    to_return = {}
    for line_num, record in _read_jsonl(file):
        _check_keys(record, required_fields, line_num)
        _check_list_type(record["abstract"], str, line_num)
        if str(record['doc_id']) in to_return:
            raise ValueError(f"Document with ID {record['doc_id']} appears twice")
        sentences = tuple(Sentence(i, t) for (i, t) in enumerate(record['abstract']))
        if all(not bool(s.text.strip()) for s in sentences) and not record['title'].strip():
            raise ValueError(f"Document with ID {record['doc_id']} has no usable text")
        to_return[str(record['doc_id'])] = Abstract(
            doc_id=str(record['doc_id']),
            title=record['title'],
            sentences=sentences,
            structured=record['structured']
        )
    return MappingProxyType(to_return)


def _load_claims(
    file: Path, split: Split, abstracts: Mapping[str, Abstract]
) -> Mapping[str, Claim]:
    if split not in get_args(Split):
        raise ValueError(f"Invalid split '{split}'")
    required_fields = {
        "id": int,
        "claim": str
    }
    if split in ("dev", "train"):
        required_fields.update({
            "cited_doc_ids": list,
            "evidence": dict
        })
    required_evidence_fields = {
        "sentences": list,
        "label": str
    }
    to_return: dict[str, Claim] = {}
    for line_num, record in _read_jsonl(file):
        _check_keys(record, required_fields, line_num)
        if str(record["id"]) in to_return:
            raise ValueError(f"Claim with ID {record['id']} appears twice")
        if not record['claim'].strip():
            raise ValueError(f"Claim with ID {record['id']} has no usable text")
        if split == "test":
            to_return[str(record["id"])] = Claim(
                str(record["id"]), record["claim"], split, None, None
            )
            continue
        _check_list_type(record["cited_doc_ids"], int, line_num)
        cited_doc_ids = {str(doc_id) for doc_id in record["cited_doc_ids"]}
        evidence_doc_ids = set(record["evidence"])
        unknown_doc_ids = (cited_doc_ids | evidence_doc_ids) - abstracts.keys()
        uncited_evidence_doc_ids = evidence_doc_ids - cited_doc_ids
        invalid_doc_ids = unknown_doc_ids | uncited_evidence_doc_ids
        if invalid_doc_ids:
            raise ValueError(
                f"Invalid document IDs {invalid_doc_ids} found in claim {record['id']} "
                f"on line {line_num}"
            )
        all_claim_evidence = {}
        for this_doc_id in record["evidence"]:
            this_doc = abstracts[this_doc_id]
            if not isinstance(record["evidence"][this_doc_id], list):
                raise TypeError(
                    f"Malformed evidence found in claim {record['id']} on line {line_num}"
                )
            this_doc_evidence = []
            for this_evidence_raw in record["evidence"][this_doc_id]:
                if not isinstance(this_evidence_raw, dict):
                    raise TypeError(
                        f"Malformed evidence found in claim {record['id']} on line {line_num}"
                    )
                _check_keys(this_evidence_raw, required_evidence_fields, line_num)
                if not this_evidence_raw["sentences"]:
                    raise ValueError(
                        f"Missing sentence IDs in claim {record['id']} on line {line_num}"
                    )
                _check_list_type(this_evidence_raw["sentences"], int, line_num)
                if len(set(this_evidence_raw["sentences"])) != len(this_evidence_raw["sentences"]):
                    raise ValueError(
                        f"Duplicated sentence IDs in claim {record['id']} on line {line_num}"
                    )
                invalid_sentence_ids = set(this_evidence_raw["sentences"]) - set(
                    s.index for s in this_doc.sentences
                )
                if invalid_sentence_ids:
                    raise ValueError(
                        f"Invalid sentence index '{invalid_sentence_ids}' found on line {line_num}"
                    )
                if this_evidence_raw["label"] not in get_args(EvidenceLabel):
                    raise ValueError(
                        f"Invalid evidence label '{this_evidence_raw['label']}' "
                        f"found on line {line_num}"
                    )
                this_doc_evidence.append(Evidence(
                    this_evidence_raw["label"],
                    tuple(this_doc.sentences[s] for s in this_evidence_raw["sentences"])
                ))
            if not this_doc_evidence:
                raise ValueError(
                    f"Missing rationale found in claim {record['id']} on line {line_num}"
                )
            if len(set(e.label for e in this_doc_evidence)) != 1:
                raise ValueError(
                    f"Invalid evidence labels given in claim {record['id']} on line {line_num}"
                )
            all_claim_evidence[this_doc] = tuple(this_doc_evidence)
        to_return[str(record["id"])] = (Claim(
            str(record["id"]),
            record["claim"],
            split,
            tuple(abstracts[str(i)] for i in record["cited_doc_ids"]),
            MappingProxyType(all_claim_evidence)
        ))
    return MappingProxyType(to_return)


def _validate_claims(claims: Mapping[Split, Mapping[str, Claim]]) -> None:
    claim_id_counts = Counter(
        claim_id
        for split_claims in claims.values()
        for claim_id in split_claims
    )
    overlapping_claim_ids = {claim_id for claim_id, count in claim_id_counts.items() if count >= 2}
    if overlapping_claim_ids:
        raise ValueError(
            f"The following claim IDs appear in multiple splits: {overlapping_claim_ids}"
        )


class SciFactDataset:
    def __init__(self, raw_dir: Path = Path("data/raw/scifact")):
        self.abstracts = _load_abstracts(raw_dir / "corpus.jsonl")
        self.claims: Mapping[Split, Mapping[str, Claim]] = MappingProxyType({
            s: _load_claims(raw_dir / f"claims_{s}.jsonl", s, self.abstracts)
            for s in get_args(Split)
        })
        _validate_claims(self.claims)

    def iter_queries(self, split: Split) -> Iterator[Query]:
        if split not in self.claims:
            raise ValueError(
                f"Invalid split '{split}' received; expected one of: {get_args(Split)}"
            )
        for claim in self.claims[split].values():
            yield Query(claim.claim_id, claim.text)

    def qrels(self, split: Split) -> Mapping[str, Mapping[str, int]]:
        if split not in self.claims:
            raise ValueError(
                f"Invalid split '{split}' received; expected one of: {get_args(Split)}"
            )
        if split == "test":
            raise ValueError(
                "The test split cannot be used because its annotations are unavailable"
            )

        return MappingProxyType({
            c.claim_id: {a.doc_id: 1 for a in (c.evidence or {})}
            for c in self.claims[split].values()
        })

    def evaluation_query_ids(self, split: Split) -> tuple[str, ...]:
        return tuple(c for c, a in self.qrels(split).items() if a)

    def prepare(self, output_dir: Path = Path("data/prepared/scifact")) -> PreparedDataset:
        from .export import export
        return export(self, output_dir)
