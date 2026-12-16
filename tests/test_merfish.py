"""Unit tests for the MERFISH helpers, on small made-up data (no data files needed).

Run from the project root:

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from agea.baseline import ExactBaseline
from agea.harness import Benchmark
from agea.indexes import FaissIndex
from agea.merfish import CellLabelScorer, MerfishCleaning, QueryTruth, label_paths, nearby_sample, pearson_vectors
from agea.queries import QuerySet
from agea.representation import Representation, VectorSet
from agea.timing import QueryTimer


def unit_vectors(n: int = 40, d: int = 6, seed: int = 0) -> VectorSet:
    """Random centred unit vectors, the shape of both projects' search vectors."""
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(n, d)).astype(np.float32)
    matrix -= matrix.mean(axis=1, keepdims=True)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    return VectorSet("test", np.ascontiguousarray(matrix), "ip")


class HarnessTruthTests(unittest.TestCase):
    """The nDCG condition in `Benchmark.score`: ISH rows unchanged, MERFISH rows without nDCG."""

    def setUp(self):
        self.vectors = unit_vectors()
        self.query_rows = np.array([0, 5, 9])
        self.queries = QuerySet(pd.DataFrame({"clean_row": self.query_rows, "named": [""] * 3}))
        self.timer = QueryTimer(threads=1, repeats=1, latency_sample=1)

    def scores(self, truth) -> dict:
        bench = Benchmark(self.vectors, self.queries, truth, None, (1, 5), self.timer)
        index = FaissIndex("Flat")
        index.build(self.vectors)
        return bench.score(bench.search(index))

    def test_a_query_only_truth_gives_recall_and_mrr_without_ndcg(self):
        scores = self.scores(QueryTruth.compute(self.vectors, self.query_rows, depth=5))
        self.assertEqual(list(scores), ["recall@1", "recall@5", "mrr"])
        self.assertEqual(scores["recall@1"], 1.0)
        self.assertEqual(scores["recall@5"], 1.0)
        self.assertEqual(scores["mrr"], 1.0)

    def test_a_full_truth_still_gives_the_same_columns_as_before(self):
        truth = ExactBaseline.compute(self.vectors, self.query_rows, 5, self.timer, timing_k=5)
        scores = self.scores(truth)
        self.assertEqual(list(scores), ["recall@1", "recall@5", "ndcg@10", "ndcg@5", "mrr"])
        self.assertAlmostEqual(scores["ndcg@5"], 1.0, places=5)

    def test_extra_label_scorers_add_their_own_columns_after_the_main_one(self):
        class ConstantScorer:
            """Stands in for a label scorer: the same score for every query."""

            def __init__(self, value):
                self.value = value

            def graded(self, neighbors, query_rows, k):
                return np.full(len(query_rows), self.value)

        truth = QueryTruth.compute(self.vectors, self.query_rows, depth=5)
        bench = Benchmark(self.vectors, self.queries, truth, None, (1, 5), self.timer,
                          label_scorer=ConstantScorer(0.25),
                          extra_label_scorers={"cell_type": ConstantScorer(0.75)})
        index = FaissIndex("Flat")
        index.build(self.vectors)
        scores = bench.score(bench.search(index))
        self.assertEqual(list(scores), ["recall@1", "recall@5", "mrr", "wu_palmer@10", "wu_palmer@5",
                                        "wu_palmer_cell_type@10", "wu_palmer_cell_type@5"])
        self.assertEqual(scores["wu_palmer@5"], 0.25)
        self.assertEqual(scores["wu_palmer_cell_type@5"], 0.75)


class PearsonVectorTests(unittest.TestCase):
    def test_blocks_give_the_same_centred_unit_rows_as_one_pass(self):
        rng = np.random.default_rng(1)
        counts = rng.integers(0, 20, size=(11, 7)).astype(np.float32)

        expected = np.log1p(counts.astype(np.float64))
        expected = (expected - expected.mean(axis=0)) / expected.std(axis=0)
        expected -= expected.mean(axis=1, keepdims=True)
        expected /= np.linalg.norm(expected, axis=1, keepdims=True)

        result = pearson_vectors(counts.copy(), chunk_rows=4)
        np.testing.assert_allclose(result, expected, atol=1e-5)
        Representation.check(result)


class CleaningTests(unittest.TestCase):
    transcripts = np.array([30.0, 50.0, 500.0, 4000.0])
    genes_detected = np.array([10, 20, 60, 200])
    gene_detection = np.array([0.9, 0.001, 0.5])

    def test_rules_that_are_off_keep_everything(self):
        keep_cells, keep_genes, rows = MerfishCleaning().apply(self.transcripts, self.genes_detected,
                                                               self.gene_detection)
        self.assertTrue(keep_cells.all())
        self.assertTrue(keep_genes.all())
        self.assertEqual([row["setting"] for row in rows], ["off"] * 4)

    def test_rules_apply_in_order_and_are_reported(self):
        rules = MerfishCleaning(min_genes=15, min_counts=40, max_counts=3000, min_gene_detection=0.01)
        keep_cells, keep_genes, rows = rules.apply(self.transcripts, self.genes_detected, self.gene_detection)
        np.testing.assert_array_equal(keep_cells, [False, True, True, False])
        np.testing.assert_array_equal(keep_genes, [True, False, True])
        self.assertEqual([row["cells"] for row in rows], [3, 3, 2, 2])
        self.assertEqual([row["genes"] for row in rows], [3, 3, 3, 2])


class CellLabelTests(unittest.TestCase):
    def make_cells(self) -> pd.DataFrame:
        """Five cells: motor layer 5, motor layer 6a, SSp (no subdivision), VPM (missing), unassigned."""
        return pd.DataFrame({
            "category": ["grey", "grey", "grey", "grey", "unassigned"],
            "division": ["CTX", "CTX", "CTX", "TH", "unassigned"],
            "structure": ["MOp", "MOp", "SSp", "VPM", "unassigned"],
            "substructure": ["MOp5", "MOp6a", "SSp", None, "unassigned"],
        })

    def test_paths_drop_unassigned_missing_and_repeated_levels(self):
        paths = label_paths(self.make_cells(), ["category", "division", "structure", "substructure"])
        np.testing.assert_array_equal((paths != 0).sum(axis=1), [4, 4, 3, 3, 0])
        self.assertEqual(paths[0, 2], paths[1, 2])        # both MOp
        self.assertNotEqual(paths[0, 3], paths[1, 3])     # MOp5 and MOp6a

    def test_graded_score_follows_the_ish_rules(self):
        paths = label_paths(self.make_cells(), ["category", "division", "structure", "substructure"])
        scorer = CellLabelScorer(paths, coarse_max_depth=2)
        # Query 0 (MOp5) gets MOp6a, SSp, VPM and the unassigned cell; query 4 is unassigned.
        scores = scorer.graded(np.array([[1, 2, 3, 4], [0, 1, 2, 3]]), np.array([0, 4]), k=4)
        expected = (2 * 3 / 8 + 2 * 2 / 7 + 2 * 1 / 7 + 0.0) / 4
        self.assertAlmostEqual(scores[0], expected, places=6)
        self.assertTrue(np.isnan(scores[1]))
        # A missing result (-1) scores zero; the same cell scores one.
        np.testing.assert_allclose(scorer.graded(np.array([[0, -1]]), np.array([0]), k=2), [0.5])


class NearbySampleTests(unittest.TestCase):
    def test_sample_stays_within_the_radius_excludes_the_query_and_pads(self):
        coordinates = np.array([[0.0, 0, 0], [0.1, 0, 0], [0.2, 0, 0], [0.3, 0, 0], [5.0, 0, 0]])
        lists = nearby_sample(coordinates, np.array([0, 4]), radius=0.25, depth=3,
                              rng=np.random.default_rng(0))
        self.assertEqual(sorted(lists[0][lists[0] >= 0].tolist()), [1, 2])
        self.assertEqual(lists[0, 2], -1)
        np.testing.assert_array_equal(lists[1], [-1, -1, -1])

    def test_sample_is_drawn_without_replacement(self):
        coordinates = np.random.default_rng(2).uniform(0, 0.1, size=(50, 3))
        lists = nearby_sample(coordinates, np.array([0]), radius=1.0, depth=10, rng=np.random.default_rng(3))
        self.assertEqual(len(set(lists[0].tolist())), 10)
        self.assertNotIn(0, lists[0].tolist())


if __name__ == "__main__":
    unittest.main()
