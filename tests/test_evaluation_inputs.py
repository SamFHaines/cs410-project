"""Step 5 regression checks; place in the repository's tests/ directory.

Run: python -m unittest discover -s tests -p test_evaluation_inputs.py -v
These standard-library tests can also be collected by pytest.
The committed dataset is read-only; focused examples use temporary files.
"""

import json
import tempfile
import unittest
from itertools import combinations
from pathlib import Path

from scifact_search.dataset import SciFactDataset
from scifact_search.models import Query

RAW_DIR = Path(__file__).resolve().parents[1] / "data/raw/scifact"
SPLITS = ("train", "dev", "test")


def example_claims():
    """Return fresh records so each test can alter its own input."""
    return {
        "train": [
            {
                "id": 12,
                "claim": "Treatment A improves recovery.\tCafé trial.\nSecond line.",
                "cited_doc_ids": [9001, 305, 101],
                "evidence": {
                    "101": [
                        {"label": "SUPPORT", "sentences": [0]},
                        {"label": "SUPPORT", "sentences": [1]},
                    ],
                    "305": [{"label": "CONTRADICT", "sentences": [0]}],
                },
            },
            {
                "id": 18,
                "claim": "A claim without annotated evidence.",
                "cited_doc_ids": [9001],
                "evidence": {},
            },
        ],
        "dev": [
            {
                "id": 23,
                "claim": "Another claim.",
                "cited_doc_ids": [305],
                "evidence": {
                    "305": [{"label": "CONTRADICT", "sentences": [0]}],
                },
            },
        ],
        "test": [{"id": 90, "claim": "An unlabeled query."}],
    }


class TestEvaluationInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.real_dataset = SciFactDataset(raw_dir=RAW_DIR)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def make_dataset(self, claims=None):
        if claims is None:
            claims = example_claims()
        corpus = [
            {
                "doc_id": 101,
                "title": "Supporting paper",
                "abstract": ["Recovery improved.", "Recovery improved."],
                "structured": False,
            },
            {
                "doc_id": 305,
                "title": "Contradicting paper",
                "abstract": ["Recovery did not improve."],
                "structured": False,
            },
            {
                "doc_id": 9001,
                "title": "Cited background paper",
                "abstract": ["Background information."],
                "structured": False,
            },
        ]
        files = {"corpus.jsonl": corpus}
        files.update({f"claims_{split}.jsonl": claims[split] for split in SPLITS})
        for name, records in files.items():
            (self.directory / name).write_text(
                "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
                encoding="utf-8",
            )
        return SciFactDataset(raw_dir=self.directory)

    def test_queries_preserve_every_claim_id_and_exact_text_in_all_splits(self):
        records = example_claims()
        dataset = self.make_dataset(records)
        for split in SPLITS:
            with self.subTest(split=split):
                queries = tuple(dataset.iter_queries(split))
                self.assertTrue(all(isinstance(query, Query) for query in queries))
                self.assertEqual(len(queries), len(records[split]))
                self.assertEqual(
                    {query.query_id: query.text for query in queries},
                    {str(record["id"]): record["claim"] for record in records[split]},
                )

    def test_qrels_include_both_labels_but_not_citations_or_extra_rationales(self):
        dataset = self.make_dataset()
        self.assertEqual(
            dataset.qrels("train"),
            {
                "12": {"101": 1, "305": 1},
                "18": {},
            },
        )
        self.assertEqual(dataset.qrels("dev"), {"23": {"305": 1}})

    def test_evaluation_ids_exclude_only_claims_without_positive_judgments(self):
        dataset = self.make_dataset()
        self.assertEqual(dataset.evaluation_query_ids("train"), ("12",))
        self.assertEqual(dataset.evaluation_query_ids("dev"), ("23",))
        # The excluded claim remains available both as a query and in qrels.
        self.assertIn("18", {query.query_id for query in dataset.iter_queries("train")})
        self.assertEqual(dataset.qrels("train")["18"], {})

    def test_empty_splits_have_no_queries_judgments_or_eligible_ids(self):
        dataset = self.make_dataset({split: [] for split in SPLITS})
        for split in SPLITS:
            with self.subTest(split=split):
                self.assertEqual(tuple(dataset.iter_queries(split)), ())
                if split != "test":
                    self.assertEqual(dataset.qrels(split), {})
                    self.assertEqual(dataset.evaluation_query_ids(split), ())

    def test_test_queries_work_but_test_evaluation_requests_are_rejected(self):
        dataset = self.make_dataset()
        self.assertEqual(tuple(dataset.iter_queries("test")), (Query("90", "An unlabeled query."),))
        for method_name in ("qrels", "evaluation_query_ids"):
            with self.subTest(method=method_name), self.assertRaises(ValueError):
                getattr(dataset, method_name)("test")

    def test_invalid_splits_are_rejected_by_all_three_methods(self):
        dataset = self.make_dataset()
        for split in ("validation", "", "TRAIN"):
            for method_name in ("iter_queries", "qrels", "evaluation_query_ids"):
                with (
                    self.subTest(split=split, method=method_name),
                    self.assertRaises(ValueError),
                ):
                    result = getattr(dataset, method_name)(split)
                    if method_name == "iter_queries":
                        tuple(result)  # Execute the generator's validation.

    def test_constructor_rejects_overlap_between_each_pair_of_splits(self):
        for left, right in combinations(SPLITS, 2):
            with self.subTest(left=left, right=right):
                claims = example_claims()
                # Use the last record so checking only the first claim won't pass.
                claims[left][-1]["id"] = 777
                claims[right][-1]["id"] = 777
                with self.assertRaisesRegex(ValueError, "777"):
                    self.make_dataset(claims)

    def test_constructor_rejects_overlap_across_all_three_splits(self):
        claims = example_claims()
        for split in SPLITS:
            claims[split][-1]["id"] = 777
        with self.assertRaisesRegex(ValueError, "777"):
            self.make_dataset(claims)

    def test_real_queries_match_all_original_records(self):
        for split in SPLITS:
            with self.subTest(split=split):
                raw = self.read_real_claims(split)
                queries = tuple(self.real_dataset.iter_queries(split))
                self.assertEqual(len(queries), len(raw))
                self.assertEqual(
                    {query.query_id: query.text for query in queries},
                    {str(record["id"]): record["claim"] for record in raw},
                )

    def test_real_qrels_and_eligibility_match_original_annotations(self):
        for split in ("train", "dev"):
            with self.subTest(split=split):
                raw = self.read_real_claims(split)
                expected = {
                    str(record["id"]): {doc_id: 1 for doc_id in record["evidence"]}
                    for record in raw
                }
                self.assertEqual(self.real_dataset.qrels(split), expected)
                eligible = self.real_dataset.evaluation_query_ids(split)
                expected_ids = {str(record["id"]) for record in raw if record["evidence"]}
                self.assertIsInstance(eligible, tuple)
                self.assertEqual(set(eligible), expected_ids)
                self.assertEqual(len(eligible), len(expected_ids))

    @staticmethod
    def read_real_claims(split):
        with (RAW_DIR / f"claims_{split}.jsonl").open(encoding="utf-8") as source:
            return [json.loads(line) for line in source if line.strip()]


if __name__ == "__main__":
    unittest.main()
