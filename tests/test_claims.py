"""Claim-loading checks; place in the repository's tests/ directory.

Run: python -m unittest discover -s tests -p test_claims.py -v
These standard-library tests can also be collected by pytest.
The real dataset is read-only; altered inputs use temporary files.
"""

import json
import operator
import tempfile
import unittest
from pathlib import Path

from scifact_search.dataset import SciFactDataset, _load_claims
from scifact_search.models import Abstract, Sentence

RAW_DIR = Path(__file__).resolve().parents[1] / "data/raw/scifact"
INPUT_ERRORS = (ValueError, TypeError, KeyError)


class TestClaims(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = SciFactDataset(raw_dir=RAW_DIR)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.abstracts = {
            "101": Abstract(
                "101",
                "Supporting paper",
                (
                    Sentence(0, "Treatment A improved recovery."),
                    Sentence(1, "The trial included 100 participants."),
                    Sentence(2, "Treatment A improved recovery."),
                ),
                False,
            ),
            "305": Abstract(
                "305",
                "Contradicting paper",
                (
                    Sentence(0, "A second trial was conducted."),
                    Sentence(1, "Treatment A did not improve recovery."),
                ),
                False,
            ),
            "9001": Abstract(
                "9001", "Cited background paper", (Sentence(0, "Background information."),), False
            ),
        }

    @staticmethod
    def valid_record(**changes):
        record = {
            "id": 0,
            "claim": "Treatment A improves recovery.",
            "cited_doc_ids": [305, 101, 9001],
            "evidence": {
                "101": [
                    {"label": "SUPPORT", "sentences": [0, 1]},
                    {"label": "SUPPORT", "sentences": [2]},
                ],
                "305": [{"label": "CONTRADICT", "sentences": [1]}],
            },
        }
        record.update(changes)
        return record

    def write_records(self, records):
        path = self.directory / "claims.jsonl"
        path.write_text(
            "".join(json.dumps(record) + "\n" for record in records),
            encoding="utf-8",
        )
        return path

    def load_one(self, record, split="train"):
        claims = _load_claims(self.write_records([record]), split, self.abstracts)
        self.assertEqual(len(claims), 1)
        return claims[str(record["id"])]

    def test_real_claim_files_preserve_records_and_object_references(self):
        for split in ("train", "dev", "test"):
            with self.subTest(split=split):
                path = RAW_DIR / f"claims_{split}.jsonl"
                with path.open(encoding="utf-8") as source:
                    raw = [json.loads(line) for line in source if line.strip()]
                claims = self.dataset.claims[split]
                self.assertEqual(len(claims), len(raw))
                by_id = claims
                self.assertEqual(len(by_id), len(raw))
                self.assertEqual(set(by_id), {str(record["id"]) for record in raw})
                for record in raw:
                    claim = by_id[str(record["id"])]
                    self.assertEqual(claim.text, record["claim"])
                    self.assertEqual(claim.split, split)
                    if split == "test":
                        self.assertIsNone(claim.cited_abstracts)
                        self.assertIsNone(claim.evidence)
                        continue
                    self.assertIsInstance(claim.cited_abstracts, tuple)
                    for cited, source_id in zip(
                        claim.cited_abstracts, record["cited_doc_ids"], strict=True
                    ):
                        self.assertIs(cited, self.dataset.abstracts[str(source_id)])
                    self.assertIsNotNone(claim.evidence)
                    self.assertEqual(
                        {abstract.doc_id for abstract in claim.evidence},
                        set(record["evidence"]),
                    )
                    for abstract, rationales in claim.evidence.items():
                        self.assertIs(abstract, self.dataset.abstracts[abstract.doc_id])
                        self.assertIsInstance(rationales, tuple)
                        raw_rationales = record["evidence"][abstract.doc_id]
                        for rationale, original in zip(rationales, raw_rationales, strict=True):
                            self.assertEqual(rationale.label, original["label"])
                            self.assertEqual(
                                rationale.sentence_indices, tuple(original["sentences"])
                            )
                            self.assertIsInstance(rationale.sentences, tuple)
                            for sentence, index in zip(
                                rationale.sentences, original["sentences"], strict=True
                            ):
                                self.assertIs(sentence, abstract.sentences[index])

    def test_claim_ids_are_strings_in_every_split_and_zero_is_valid(self):
        for split in ("train", "dev", "test"):
            with self.subTest(split=split):
                record = {"id": 0, "claim": "A claim."} if split == "test" else self.valid_record()
                self.assertEqual(self.load_one(record, split).claim_id, "0")

    def test_claim_mappings_support_id_lookup_source_order_and_are_read_only(self):
        for split in ("train", "dev", "test"):
            with self.subTest(split=split):
                records = [self.valid_record(id=20), self.valid_record(id=3)]
                if split == "test":
                    records = [{"id": r["id"], "claim": r["claim"]} for r in records]
                claims = _load_claims(self.write_records(records), split, self.abstracts)
                self.assertEqual(tuple(claims), ("20", "3"))
                self.assertEqual(claims["20"].claim_id, "20")
                self.assertEqual(claims["3"].claim_id, "3")
                self.assertEqual(tuple(claim.claim_id for claim in claims.values()), ("20", "3"))
                with self.assertRaises(KeyError):
                    claims["999"]
                with self.assertRaises(TypeError):
                    operator.setitem(claims, "20", claims["3"])
                with self.assertRaises(TypeError):
                    operator.delitem(claims, "3")

    def test_dataset_claim_mapping_and_split_mappings_are_read_only(self):
        with self.assertRaises(TypeError):
            operator.setitem(self.dataset.claims, "train", {})
        for split in ("train", "dev", "test"):
            with self.subTest(split=split):
                claims = self.dataset.claims[split]
                claim_id = next(iter(claims))
                self.assertEqual(claims[claim_id].claim_id, claim_id)
                with self.assertRaises(TypeError):
                    operator.delitem(claims, claim_id)

    def test_citation_order_alternatives_and_repeated_text_are_preserved(self):
        claim = self.load_one(self.valid_record())
        self.assertEqual(
            [abstract.doc_id for abstract in claim.cited_abstracts], ["305", "101", "9001"]
        )
        self.assertEqual(len(claim.evidence), 2)
        self.assertNotIn(self.abstracts["9001"], claim.evidence)
        rationales = claim.evidence[self.abstracts["101"]]
        self.assertEqual([r.sentence_indices for r in rationales], [(0, 1), (2,)])
        self.assertIs(rationales[0].sentences[0], self.abstracts["101"].sentences[0])
        self.assertIs(rationales[1].sentences[0], self.abstracts["101"].sentences[2])
        self.assertEqual(claim.evidence[self.abstracts["305"]][0].label, "CONTRADICT")

    def test_empty_annotations_and_unavailable_annotations_are_distinct(self):
        labeled = self.load_one(self.valid_record(evidence={}))
        self.assertIsNotNone(labeled.evidence)
        self.assertEqual(len(labeled.evidence), 0)
        self.assertIsNotNone(labeled.cited_abstracts)
        test = self.load_one({"id": 7, "claim": "An unlabeled claim."}, "test")
        self.assertIsNone(test.evidence)
        self.assertIsNone(test.cited_abstracts)

    def test_evidence_mapping_is_read_only(self):
        claim = self.load_one(self.valid_record())
        with self.assertRaises(TypeError):
            operator.setitem(claim.evidence, self.abstracts["101"], ())

    def test_blank_claim_text_is_rejected(self):
        for split in ("train", "dev", "test"):
            with self.subTest(split=split):
                record = self.valid_record(claim=" \t ")
                with self.assertRaises(INPUT_ERRORS):
                    self.load_one(record, split)

    def test_duplicate_claim_ids_are_rejected(self):
        for split in ("train", "dev", "test"):
            with self.subTest(split=split):
                records = [self.valid_record(), self.valid_record(claim="Another claim.")]
                with self.assertRaises(INPUT_ERRORS):
                    _load_claims(self.write_records(records), split, self.abstracts)

    def test_invalid_split_is_rejected(self):
        with self.assertRaises(INPUT_ERRORS):
            self.load_one(self.valid_record(), "validation")

    def test_missing_required_fields_are_rejected(self):
        for field in ("id", "claim", "cited_doc_ids", "evidence"):
            with self.subTest(field=field):
                record = self.valid_record()
                del record[field]
                with self.assertRaises(INPUT_ERRORS):
                    self.load_one(record)

    def test_invalid_claim_field_types_are_rejected(self):
        for field, value in (
            ("id", True),
            ("id", "0"),
            ("claim", None),
            ("cited_doc_ids", "101"),
            ("cited_doc_ids", [True]),
            ("evidence", []),
        ):
            with (
                self.subTest(field=field, value=value),
                self.assertRaises(INPUT_ERRORS),
            ):
                self.load_one(self.valid_record(**{field: value}))

    def test_unknown_citation_and_evidence_documents_are_rejected(self):
        for changes in (
            {"cited_doc_ids": [101, 999]},
            {"evidence": {"999": [{"label": "SUPPORT", "sentences": [0]}]}},
        ):
            with self.subTest(changes=changes), self.assertRaises(INPUT_ERRORS):
                self.load_one(self.valid_record(**changes))

    def test_evidence_document_must_be_cited(self):
        with self.assertRaises(INPUT_ERRORS):
            self.load_one(self.valid_record(cited_doc_ids=[101]))

    def test_invalid_sentence_indices_are_rejected(self):
        for indices in ([-1], [3], [True], [0.0], ["0"], [0, 0], []):
            with self.subTest(indices=indices):
                record = self.valid_record(
                    evidence={
                        "101": [{"label": "SUPPORT", "sentences": indices}],
                    }
                )
                with self.assertRaises(INPUT_ERRORS):
                    self.load_one(record)

    def test_rationale_index_order_is_preserved(self):
        claim = self.load_one(
            self.valid_record(
                evidence={
                    "101": [{"label": "SUPPORT", "sentences": [2, 0]}],
                }
            )
        )
        rationale = claim.evidence[self.abstracts["101"]][0]
        self.assertEqual(rationale.sentence_indices, (2, 0))
        self.assertIs(rationale.sentences[0], self.abstracts["101"].sentences[2])

    def test_invalid_or_inconsistent_labels_are_rejected(self):
        cases = [
            [{"label": "UNKNOWN", "sentences": [0]}],
            [{"label": "SUPPORT", "sentences": [0]}, {"label": "CONTRADICT", "sentences": [2]}],
        ]
        for rationales in cases:
            with self.subTest(rationales=rationales), self.assertRaises(INPUT_ERRORS):
                self.load_one(self.valid_record(evidence={"101": rationales}))

    def test_empty_or_malformed_rationale_collections_are_rejected(self):
        for rationales in ([], None, {}, {"label": "SUPPORT", "sentences": [0]}, [None]):
            with self.subTest(rationales=rationales), self.assertRaises(INPUT_ERRORS):
                self.load_one(self.valid_record(evidence={"101": rationales}))


if __name__ == "__main__":
    unittest.main()
