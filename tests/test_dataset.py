"""Step 3 checks. Place this file in the repository's tests/ directory.

Run from the repository root after installing the package:
    python -m unittest discover -s tests -p test_dataset.py -v

Pytest can collect these tests too. Invalid-input examples exist only in
temporary directories; the committed corpus is read without modification.
"""

import json
import tempfile
import unittest
from pathlib import Path

from scifact_search.dataset import SciFactDataset, _load_abstracts, _read_jsonl

CORPUS = Path(__file__).resolve().parents[1] / "data/raw/scifact/corpus.jsonl"


class TestDataset(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.directory = Path(self.temporary_directory.name)

    def write_records(self, records):
        path = self.directory / "corpus.jsonl"
        with path.open("w", encoding="utf-8") as output:
            for record in records:
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
        return path

    @staticmethod
    def valid_record(**changes):
        record = {
            "doc_id": 101,
            "title": "A paper",
            "abstract": ["First sentence.", "Second sentence."],
            "structured": False,
        }
        record.update(changes)
        return record

    def test_jsonl_preserves_physical_line_numbers_and_unicode(self):
        path = self.directory / "records.jsonl"
        path.write_text('\n{"text": "café — α"}\n   \n{"id": 7}\n', encoding="utf-8")
        self.assertEqual(
            list(_read_jsonl(path)),
            [(2, {"text": "café — α"}), (4, {"id": 7})],
        )

    def test_malformed_json_reports_the_physical_line(self):
        path = self.directory / "broken.jsonl"
        path.write_text('{"id": 1}\n{broken}\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, r"line 2") as caught:
            list(_read_jsonl(path))
        self.assertIsInstance(caught.exception.__cause__, json.JSONDecodeError)

    def test_jsonl_rejects_non_object_records(self):
        for value in ([], None, 123):
            with self.subTest(value=value):
                path = self.write_records([value])
                with self.assertRaises((TypeError, ValueError)):
                    list(_read_jsonl(path))

    def test_missing_file_fails(self):
        with self.assertRaises(FileNotFoundError):
            _load_abstracts(self.directory / "missing.jsonl")

    def test_real_corpus_matches_source_records(self):
        with CORPUS.open(encoding="utf-8") as source:
            records = [json.loads(line) for line in source if line.strip()]
        self.assertTrue(records, "The real corpus must not be empty")

        dataset = SciFactDataset(raw_dir=CORPUS.parent)
        abstracts = dataset.abstracts
        self.assertEqual(len(abstracts), len(records))
        self.assertEqual(set(abstracts), {str(record["doc_id"]) for record in records})

        for record in records:
            doc_id = str(record["doc_id"])
            with self.subTest(doc_id=doc_id):
                abstract = abstracts[doc_id]
                self.assertEqual(abstract.doc_id, doc_id)
                self.assertEqual(abstract.title, record["title"])
                self.assertIs(abstract.structured, record["structured"])
                self.assertIsInstance(abstract.sentences, tuple)
                self.assertEqual(
                    [(sentence.index, sentence.text) for sentence in abstract.sentences],
                    list(enumerate(record["abstract"])),
                )
                self.assertIs(dataset.abstracts[doc_id], abstract)

    def test_repeated_and_blank_sentences_keep_their_positions(self):
        texts = ["Repeated sentence.", "", "Repeated sentence.", "  café  "]
        path = self.write_records([self.valid_record(abstract=texts)])
        abstract = _load_abstracts(path)["101"]
        self.assertEqual(
            [(sentence.index, sentence.text) for sentence in abstract.sentences],
            list(enumerate(texts)),
        )
        self.assertIsNot(abstract.sentences[0], abstract.sentences[2])

    def test_duplicate_document_ids_are_rejected(self):
        path = self.write_records(
            [
                self.valid_record(),
                self.valid_record(title="Different text, same document ID"),
            ]
        )
        with self.assertRaises(ValueError):
            _load_abstracts(path)

    def test_missing_required_fields_are_rejected(self):
        for field in ("doc_id", "title", "abstract", "structured"):
            with self.subTest(field=field):
                record = self.valid_record()
                del record[field]
                path = self.write_records([record])
                with self.assertRaises((KeyError, TypeError, ValueError)):
                    _load_abstracts(path)

    def test_invalid_field_types_are_rejected_instead_of_coerced(self):
        cases = [
            ("doc_id", True),
            ("doc_id", "101"),
            ("doc_id", 1.5),
            ("title", None),
            ("title", 42),
            ("structured", "false"),
            ("structured", 0),
            ("abstract", "Not a list"),
            ("abstract", ["A sentence", 42]),
        ]
        for field, value in cases:
            with self.subTest(field=field, value=value):
                path = self.write_records([self.valid_record(**{field: value})])
                with self.assertRaises((TypeError, ValueError)):
                    _load_abstracts(path)

    def test_document_with_no_usable_text_is_rejected(self):
        path = self.write_records(
            [
                self.valid_record(title=" \t", abstract=["", "   "]),
            ]
        )
        with self.assertRaises((TypeError, ValueError)):
            _load_abstracts(path)


if __name__ == "__main__":
    unittest.main()
