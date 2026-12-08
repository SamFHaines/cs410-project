import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scifact_search.dataset import SciFactDataset
from scifact_search.lucene_indexing import build_index
from scifact_search.models import SearchHit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = PROJECT_ROOT / "indexes" / "bm25"
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "scifact"
QUERY = "cancer"


class BM25RetrieverSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = SciFactDataset(RAW_DIR)
        cls.index_dir = INDEX_DIR
        if not INDEX_DIR.exists() and not INDEX_DIR.is_symlink():
            root = Path(cls.enterClassContext(TemporaryDirectory()))
            prepared = cls.dataset.prepare(root / "prepared")
            cls.index_dir = build_index(prepared.collection_file, root / "bm25")
        cls.retriever = cls.open_retriever()
        cls.addClassCleanup(cls.retriever.close)

    @classmethod
    def open_retriever(cls, **parameters):
        from scifact_search.retrieval.bm25 import BM25Retriever

        return BM25Retriever(cls.index_dir, cls.dataset.abstracts, **parameters)

    def test_index_document_count(self):
        self.assertGreater(self.retriever.num_documents, 0)
        self.assertEqual(
            self.retriever.num_documents,
            len(self.dataset.abstracts),
        )

    def test_real_query_returns_valid_ranked_hits(self):
        hits = self.retriever.search(QUERY, top_k=10)

        self.assertGreater(len(hits), 0)
        self.assertLessEqual(len(hits), 10)

        doc_ids = []
        scores = []

        for hit in hits:
            self.assertIsInstance(hit, SearchHit)
            self.assertIsInstance(hit.score, float)
            self.assertTrue(math.isfinite(hit.score))

            doc_id = hit.abstract.doc_id
            self.assertIn(doc_id, self.dataset.abstracts)
            self.assertIs(
                hit.abstract,
                self.dataset.abstracts[doc_id],
            )

            doc_ids.append(doc_id)
            scores.append(hit.score)

        self.assertEqual(len(doc_ids), len(set(doc_ids)))
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_top_k_returns_consistent_prefix(self):
        larger = self.retriever.search(QUERY, top_k=10)
        smaller = self.retriever.search(QUERY, top_k=3)

        self.assertGreaterEqual(len(larger), 3)
        self.assertEqual(smaller, larger[:3])

    def test_repeated_search_is_deterministic(self):
        first = self.retriever.search(QUERY, top_k=10)
        second = self.retriever.search(QUERY, top_k=10)

        self.assertGreater(len(first), 0)
        self.assertEqual(first, second)

    def test_blank_queries(self):
        for query in ["", " ", "\t\n"]:
            with self.subTest(query=repr(query)):
                self.assertEqual(
                    self.retriever.search(query),
                    [],
                )

    def test_unmatched_query(self):
        # Deliberately improbable token, absent from SciFact.
        hits = self.retriever.search(
            "zzzxqvnonexistentbiomedicaltokenzzzxqv",
            top_k=10,
        )
        self.assertEqual(hits, [])

    def test_invalid_top_k(self):
        for top_k in [0, -1, True, 1.5]:
            with self.subTest(top_k=top_k), self.assertRaises(ValueError):
                self.retriever.search(QUERY, top_k=top_k)

    def test_invalid_bm25_parameters(self):
        for parameters in [
            {"k1": 0},
            {"k1": -1},
            {"b": -0.1},
            {"b": 1.1},
        ]:
            with (
                self.subTest(parameters=parameters),
                self.assertRaises(ValueError),
                self.open_retriever(**parameters),
            ):
                pass

    def test_nondefault_parameters_work(self):
        with self.open_retriever(k1=1.2, b=0.75) as retriever:
            hits = retriever.search(QUERY, top_k=3)

            self.assertGreater(len(hits), 0)
            self.assertLessEqual(len(hits), 3)
            self.assertTrue(all(math.isfinite(hit.score) for hit in hits))

    def test_context_manager_closes_retriever(self):
        with self.open_retriever() as retriever:
            self.assertGreater(
                len(retriever.search(QUERY, top_k=1)),
                0,
            )

        with self.assertRaises(RuntimeError):
            retriever.search(QUERY)

        # Closing an already closed retriever should be harmless.
        retriever.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
