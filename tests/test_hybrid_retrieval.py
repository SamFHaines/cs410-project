import unittest

from scifact_search.models import Abstract, SearchHit
from scifact_search.retrieval.hybrid import HybridRetriever


class FakeRetriever:
    def __init__(self, pairs):
        self.hits = [SearchHit(Abstract(doc_id, "", (), False), score) for doc_id, score in pairs]
        self.calls = []

    def search(self, query, *, top_k=10):
        self.calls.append((query, top_k))
        return self.hits[:top_k]


def run(lexical=(), dense=(), method="cc", **kwargs):
    retriever = HybridRetriever(
        FakeRetriever(lexical),
        FakeRetriever(dense),
        method=method,
        **kwargs,
    )
    return retriever.search("q")


def scores(*args, **kwargs):
    return {hit.abstract.doc_id: hit.score for hit in run(*args, **kwargs)}


class HybridRetrieverTests(unittest.TestCase):
    def test_rrf(self):
        result = scores(
            [("a", 9), ("b", 8)],
            [("b", 0.9), ("c", 0.8)],
            method="rrf",
        )

        self.assertAlmostEqual(result["a"], 1 / 61)
        self.assertAlmostEqual(result["b"], 1 / 62 + 1 / 61)
        self.assertAlmostEqual(result["c"], 1 / 62)

    def test_cc(self):
        result = scores(
            [("a", 2), ("b", 1), ("c", 0)],
            [("b", 2), ("a", 0)],
            cc_alpha=0.25,
        )

        self.assertEqual(
            result,
            {"a": 0.75, "b": 0.625, "c": 0},
        )

    def test_empty(self):
        for method in ["rrf", "cc"]:
            with self.subTest(method=method):
                self.assertEqual(run(method=method), [])

        self.assertEqual(
            scores([], [("a", 2), ("b", 0)]),
            {"a": 0.5, "b": 0},
        )
        self.assertEqual(
            scores([("a", 2), ("b", 0)], []),
            {"a": 0.5, "b": 0},
        )

    def test_constant(self):
        self.assertEqual(
            scores([("a", 0)], [("b", 3), ("c", 3)]),
            {"a": 0, "b": 0, "c": 0},
        )

    def test_negative(self):
        self.assertEqual(
            scores([], [("a", 0), ("b", -1), ("c", -2)]),
            {"a": 0.5, "b": 0.25, "c": 0},
        )

    def test_endpoints(self):
        lexical = [("a", 2), ("b", 0)]
        dense = [("b", 2), ("a", 0)]

        self.assertEqual(
            scores(lexical, dense, cc_alpha=0),
            {"a": 1, "b": 0},
        )
        self.assertEqual(
            scores(lexical, dense, cc_alpha=1),
            {"b": 1, "a": 0},
        )

    def test_depth(self):
        lexical = FakeRetriever([("a", 2), ("b", 1)])
        dense = FakeRetriever([("c", 2)])
        retriever = HybridRetriever(
            lexical,
            dense,
            candidate_k=5,
        )

        self.assertEqual(len(retriever.search("q", top_k=1)), 1)
        self.assertEqual(lexical.calls, [("q", 5)])

        retriever.search("q", top_k=7)
        self.assertEqual(dense.calls[-1], ("q", 7))

    def test_blanks(self):
        child = FakeRetriever([])
        retriever = HybridRetriever(child, child)

        self.assertEqual(retriever.search("  "), [])
        self.assertEqual(child.calls, [])

    def test_invalid(self):
        invalid_parameters = {
            "method": ["x"],
            "candidate_k": [0, -1, True, 1.5],
            "rrf_k": [
                0,
                -1,
                True,
                float("nan"),
                float("inf"),
            ],
            "cc_alpha": [
                -1,
                2,
                True,
                float("nan"),
                float("inf"),
            ],
        }

        for parameter, values in invalid_parameters.items():
            for value in values:
                with (
                    self.subTest(parameter=parameter, value=value),
                    self.assertRaises(ValueError),
                ):
                    HybridRetriever(
                        FakeRetriever([]),
                        FakeRetriever([]),
                        **{parameter: value},
                    )

        retriever = HybridRetriever(
            FakeRetriever([]),
            FakeRetriever([]),
            rrf_k=60,
        )

        for top_k in [0, -1, True, 1.5]:
            with self.subTest(top_k=top_k), self.assertRaises(ValueError):
                retriever.search("q", top_k=top_k)

    def test_ties_and_identity(self):
        results = run(
            [("a", 1)],
            [("a", 1), ("b", 1)],
        )

        # Constant scores normalize to zero. Your implementation
        # breaks ties using descending string document IDs.
        self.assertEqual(
            [hit.abstract.doc_id for hit in results],
            ["b", "a"],
        )
        self.assertEqual(len(results), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
