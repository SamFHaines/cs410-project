"""Step 6 checks; copy this file into the repository's tests/ directory.

Run: python -m unittest discover -s tests -p test_export.py -v
Also collectable by pytest. All exports and altered inputs use temporary
directories. The committed raw dataset is read-only. No Pyserini is needed.
"""

import json
import operator
import tempfile
import unittest
from pathlib import Path

from scifact_search.dataset import SciFactDataset
from scifact_search.export import (
    _render_document,
    _write_collection,
    _write_qrels,
    _write_queries,
    export,
)
from scifact_search.models import Abstract, PreparedDataset, Query, Sentence

RAW_DIR = Path(__file__).resolve().parents[1] / "data/raw/scifact"
SPLITS = ("train", "dev", "test")


def read_jsonl(path):
    # Blank output rows are unexpected, so deliberately don't skip them.
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def read_tsv(path):
    return [line.split("\t") for line in path.read_text(encoding="utf-8").splitlines()]


def file_bytes(root):
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


class TestExportWriters(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def test_rendering_collapses_whitespace_preserves_repetitions_and_source(self):
        sentences = (
            Sentence(0, " First\nsentence. "),
            Sentence(1, "First\nsentence."),
            Sentence(2, " \t "),
        )
        abstract = Abstract("20", "  Café\ttrial\n", sentences, False)
        before = (abstract.title, tuple(s.text for s in abstract.sentences))
        self.assertEqual(
            _render_document(abstract),
            "Café trial First sentence. First sentence.",
        )
        self.assertEqual(
            (abstract.title, tuple(s.text for s in abstract.sentences)),
            before,
        )
        self.assertIs(abstract.sentences, sentences)

    def test_rendering_handles_title_only_and_body_only_documents(self):
        examples = (
            (Abstract("100", " Title\tonly\n", (), False), "Title only"),
            (Abstract("3", " \t", (Sentence(0, " Body\ntext. "),), False), "Body text."),
        )
        for abstract, expected in examples:
            with self.subTest(doc_id=abstract.doc_id):
                self.assertEqual(_render_document(abstract), expected)

    def test_collection_writer_uses_numeric_order_exact_schema_and_overwrites(self):
        path = self.directory / "corpus.jsonl"
        path.write_text("obsolete\n" * 20, encoding="utf-8")
        abstracts = (
            Abstract("100", "Title only", (), False),
            Abstract("20", "Café trial", (Sentence(0, " First\nsentence. "),), False),
            Abstract("3", "", (Sentence(0, " Body\ttext. "),), False),
        )
        count = _write_collection((a for a in abstracts), path)
        self.assertEqual(count, 3)
        self.assertEqual(
            read_jsonl(path),
            [
                {"id": "3", "contents": "Body text."},
                {"id": "20", "contents": "Café trial First sentence."},
                {"id": "100", "contents": "Title only"},
            ],
        )
        self.assertTrue(path.read_bytes().endswith(b"\n"))

    def test_query_writer_preserves_json_text_and_sanitizes_tsv_from_one_iterator(self):
        jsonl = self.directory / "queries.jsonl"
        tsv = self.directory / "queries.tsv"
        for path in (jsonl, tsv):
            path.write_text("obsolete\n" * 20, encoding="utf-8")
        queries = (
            Query("100", "Last query."),
            Query("20", ' Café\ttrial\nresult\rtail "quoted" '),
            Query("3", "First query."),
        )
        self.assertEqual(_write_queries(iter(queries), jsonl, tsv), 3)
        self.assertEqual(
            read_jsonl(jsonl),
            [
                {"id": "3", "text": "First query."},
                {"id": "20", "text": queries[1].text},
                {"id": "100", "text": "Last query."},
            ],
        )
        self.assertEqual(
            read_tsv(tsv),
            [
                ["3", "First query."],
                ["20", ' Café trial result tail "quoted" '],
                ["100", "Last query."],
            ],
        )

    def test_qrels_writer_uses_four_columns_numeric_order_and_no_empty_rows(self):
        path = self.directory / "qrels.tsv"
        path.write_text("obsolete\n" * 20, encoding="utf-8")
        judgments = {
            "100": {"100": 1, "3": 1},
            "20": {},
            "3": {"100": 1, "20": 1, "3": 1},
        }
        self.assertEqual(_write_qrels(judgments, path), 5)
        self.assertEqual(
            read_tsv(path),
            [
                ["3", "0", "3", "1"],
                ["3", "0", "20", "1"],
                ["3", "0", "100", "1"],
                ["100", "0", "3", "1"],
                ["100", "0", "100", "1"],
            ],
        )

    def test_empty_writers_create_empty_files_and_return_zero(self):
        collection = self.directory / "corpus.jsonl"
        queries = self.directory / "queries.jsonl"
        topics = self.directory / "queries.tsv"
        qrels = self.directory / "qrels.tsv"
        self.assertEqual(_write_collection(iter(()), collection), 0)
        self.assertEqual(_write_queries(iter(()), queries, topics), 0)
        self.assertEqual(_write_qrels({}, qrels), 0)
        for path in (collection, queries, topics, qrels):
            with self.subTest(path=path.name):
                self.assertEqual(path.read_bytes(), b"")

    def test_real_collection_matches_source_ids_and_text_without_changing_raw_files(self):
        before = file_bytes(RAW_DIR)
        dataset = SciFactDataset(raw_dir=RAW_DIR)
        path = self.directory / "corpus.jsonl"
        count = _write_collection(dataset.abstracts.values(), path)
        raw = read_jsonl(RAW_DIR / "corpus.jsonl")
        expected = [
            {
                "id": str(record["doc_id"]),
                "contents": " ".join(" ".join([record["title"], *record["abstract"]]).split()),
            }
            for record in sorted(raw, key=lambda record: record["doc_id"])
        ]
        self.assertEqual(count, len(raw))
        self.assertEqual(read_jsonl(path), expected)
        self.assertEqual(file_bytes(RAW_DIR), before)


class TestExportBundle(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.raw_dir = self.directory / "raw"
        self.raw_dir.mkdir()
        records = {
            "corpus.jsonl": [
                {"doc_id": 100, "title": "Title only", "abstract": [], "structured": False},
                {
                    "doc_id": 20,
                    "title": " Café\ttrial\n",
                    "abstract": ["Recovery\nimproved.", " Recovery improved. "],
                    "structured": False,
                },
                {
                    "doc_id": 3,
                    "title": "",
                    "abstract": [" Recovery\tdid not improve. "],
                    "structured": False,
                },
            ],
            "claims_train.jsonl": [
                {
                    "id": 100,
                    "claim": "No annotated evidence.",
                    "cited_doc_ids": [100],
                    "evidence": {},
                },
                {
                    "id": 20,
                    "claim": "Café\ttrial\nresult\rtail",
                    "cited_doc_ids": [100, 20, 3],
                    "evidence": {
                        "20": [
                            {"label": "SUPPORT", "sentences": [0]},
                            {"label": "SUPPORT", "sentences": [1]},
                        ],
                        "3": [{"label": "CONTRADICT", "sentences": [0]}],
                    },
                },
            ],
            "claims_dev.jsonl": [
                {
                    "id": 7,
                    "claim": "No benefit.",
                    "cited_doc_ids": [3],
                    "evidence": {
                        "3": [{"label": "CONTRADICT", "sentences": [0]}],
                    },
                },
            ],
            "claims_test.jsonl": [{"id": 2, "claim": "An unlabeled query."}],
        }
        for name, rows in records.items():
            (self.raw_dir / name).write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
        self.dataset = SciFactDataset(raw_dir=self.raw_dir)

    def test_export_creates_the_nine_files_and_returns_usable_read_only_metadata(self):
        root = self.directory / "new" / "nested" / "prepared"
        prepared = export(self.dataset, root)
        self.assertIsInstance(prepared, PreparedDataset)
        self.assertEqual(prepared.root, root)
        self.assertEqual(prepared.collection_file, root / "collection/corpus.jsonl")
        expected_files = {"collection/corpus.jsonl"}
        for split in SPLITS:
            self.assertEqual(prepared.query_files[split], root / "queries" / f"{split}.jsonl")
            self.assertEqual(prepared.topic_files[split], root / "queries" / f"{split}.tsv")
            expected_files.update((f"queries/{split}.jsonl", f"queries/{split}.tsv"))
        for split in ("train", "dev"):
            self.assertEqual(prepared.qrels_files[split], root / "qrels" / f"{split}.tsv")
            expected_files.add(f"qrels/{split}.tsv")
        self.assertEqual(set(prepared.query_files), set(SPLITS))
        self.assertEqual(set(prepared.topic_files), set(SPLITS))
        self.assertEqual(set(prepared.qrels_files), {"train", "dev"})
        self.assertEqual(prepared.evaluation_query_ids, {"train": ("20",), "dev": ("7",)})
        self.assertEqual(set(file_bytes(root)), expected_files)
        self.assertEqual(
            read_jsonl(prepared.collection_file),
            [
                {"id": "3", "contents": "Recovery did not improve."},
                {"id": "20", "contents": "Café trial Recovery improved. Recovery improved."},
                {"id": "100", "contents": "Title only"},
            ],
        )
        self.assertEqual(
            read_jsonl(prepared.query_files["train"]),
            [
                {"id": "20", "text": "Café\ttrial\nresult\rtail"},
                {"id": "100", "text": "No annotated evidence."},
            ],
        )
        self.assertEqual(
            read_tsv(prepared.topic_files["train"]),
            [
                ["20", "Café trial result tail"],
                ["100", "No annotated evidence."],
            ],
        )
        self.assertEqual(
            read_jsonl(prepared.query_files["dev"]), [{"id": "7", "text": "No benefit."}]
        )
        self.assertEqual(read_tsv(prepared.topic_files["dev"]), [["7", "No benefit."]])
        self.assertEqual(
            read_jsonl(prepared.query_files["test"]), [{"id": "2", "text": "An unlabeled query."}]
        )
        self.assertEqual(read_tsv(prepared.topic_files["test"]), [["2", "An unlabeled query."]])
        self.assertEqual(
            read_tsv(prepared.qrels_files["train"]),
            [
                ["20", "0", "3", "1"],
                ["20", "0", "20", "1"],
            ],
        )
        self.assertEqual(read_tsv(prepared.qrels_files["dev"]), [["7", "0", "3", "1"]])
        for name in ("query_files", "topic_files", "qrels_files", "evaluation_query_ids"):
            with self.subTest(mapping=name), self.assertRaises(TypeError):
                operator.setitem(getattr(prepared, name), "train", None)

    def test_prepare_overwrites_repeatably_without_changing_inputs_or_unrelated_files(self):
        before = file_bytes(self.raw_dir)
        root = self.directory / "prepared"
        export(self.dataset, root)
        original = file_bytes(root)
        unrelated = root / "notes.txt"
        unrelated.write_text("Keep this file.", encoding="utf-8")
        # A longer previous output must be truncated, rather than appended to.
        (root / "collection/corpus.jsonl").write_text("obsolete\n" * 100, encoding="utf-8")
        result = self.dataset.prepare(root)
        self.assertEqual(result.root, root)
        self.assertEqual(file_bytes(root), {**original, "notes.txt": b"Keep this file."})
        self.assertEqual(file_bytes(self.raw_dir), before)

    def test_real_prepare_exports_all_queries_and_judgments_from_the_original_files(self):
        before = file_bytes(RAW_DIR)
        dataset = SciFactDataset(raw_dir=RAW_DIR)
        prepared = dataset.prepare(self.directory / "real_prepared")
        for split in SPLITS:
            with self.subTest(split=split):
                raw = read_jsonl(RAW_DIR / f"claims_{split}.jsonl")
                ordered = sorted(raw, key=lambda record: record["id"])
                self.assertEqual(
                    read_jsonl(prepared.query_files[split]),
                    [{"id": str(record["id"]), "text": record["claim"]} for record in ordered],
                )
                self.assertEqual(
                    read_tsv(prepared.topic_files[split]),
                    [
                        [
                            str(record["id"]),
                            record["claim"]
                            .replace("\t", " ")
                            .replace("\n", " ")
                            .replace("\r", " "),
                        ]
                        for record in ordered
                    ],
                )
                if split != "test":
                    expected = [
                        [str(record["id"]), "0", doc_id, "1"]
                        for record in ordered
                        for doc_id in sorted(record["evidence"], key=int)
                    ]
                    self.assertEqual(read_tsv(prepared.qrels_files[split]), expected)
                    eligible = prepared.evaluation_query_ids[split]
                    expected_ids = {str(record["id"]) for record in raw if record["evidence"]}
                    self.assertEqual(set(eligible), expected_ids)
                    self.assertEqual(len(eligible), len(expected_ids))
        self.assertEqual(file_bytes(RAW_DIR), before)


if __name__ == "__main__":
    unittest.main()
