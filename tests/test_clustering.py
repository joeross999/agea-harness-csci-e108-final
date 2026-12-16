"""Unit tests for the clustering helpers, on small made-up data (no data files needed).

They need FAISS, scikit-learn and igraph, all in the project environment.

Run from the project root:

    python -m unittest discover -s tests -p "test_clustering.py" -v
"""
from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from agea.baseline import ExactSearch, NeighborLists, spatial_neighbors
from agea.clustering import (ClusterScorer, ModularityTree, NeighborGraph, WardTree, agreement, hdbscan_labels,
                             louvain_labels)
from agea.indexes import FaissIndex
from agea.representation import VectorSet


def unit_vectors(n: int = 60, d: int = 8, seed: int = 0) -> VectorSet:
    """Random centred unit vectors, the shape of both projects' search vectors."""
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(n, d)).astype(np.float32)
    matrix -= matrix.mean(axis=1, keepdims=True)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    return VectorSet("test", np.ascontiguousarray(matrix), "ip")


def exact_graph(vectors: VectorSet, k: int) -> NeighborGraph:
    lists = ExactSearch(vectors).neighbors(np.arange(vectors.n), k)
    return NeighborGraph.from_lists(lists, k, "exact")


def two_groups() -> tuple[NeighborGraph, np.ndarray]:
    """Two tight groups of 30 points, far apart, as one connected graph; and each point's group."""
    rng = np.random.default_rng(0)
    points = np.vstack([rng.normal(scale=0.1, size=(30, 2)), rng.normal(scale=0.1, size=(30, 2)) + [100.0, 0.0]])
    # 35 neighbours each: more than a group holds, so the graph is in one piece.
    return NeighborGraph.from_lists(spatial_neighbors(points, 35), 35, "toy"), np.repeat([0, 1], 30)


class NeighborGraphTests(unittest.TestCase):
    def test_lists_become_distances_and_keep_the_first_k(self):
        ids = np.array([[1, 2], [0, 2], [0, 1]])
        similar = NeighborLists(ids, np.array([[1.0, 0.5], [1.0, -1.0], [0.5, -1.0]], dtype=np.float32), "ip")
        graph = NeighborGraph.from_lists(similar, 1, "toy")
        np.testing.assert_array_equal(graph.ids, [[1], [0], [0]])
        np.testing.assert_allclose(graph.distances, [[0.0], [0.0], [1.0]], atol=1e-6)   # sqrt(2 - 2 x similarity)
        self.assertEqual(graph.k, 1)

        squared = NeighborLists(ids, np.array([[4.0, 9.0], [4.0, 16.0], [9.0, 16.0]], dtype=np.float32), "l2")
        np.testing.assert_allclose(NeighborGraph.from_lists(squared, 2, "toy").distances, [[2, 3], [2, 4], [3, 4]])

    def test_the_sparse_graph_has_an_edge_where_either_item_lists_the_other(self):
        # Items 0 and 1 list each other, item 2 lists item 0, and item 3 found no neighbour.
        graph = NeighborGraph(np.array([[1], [0], [0], [-1]]),
                              np.array([[0.5], [0.5], [2.0], [9.0]], dtype=np.float32), "toy")
        expected = np.array([[0.0, 0.5, 2.0, 0.0],
                             [0.5, 0.0, 0.0, 0.0],
                             [2.0, 0.0, 0.0, 0.0],
                             [0.0, 0.0, 0.0, 0.0]])
        np.testing.assert_allclose(graph.sparse().toarray(), expected)

    def test_a_zero_distance_is_still_an_edge(self):
        graph = NeighborGraph(np.array([[1], [0]]), np.zeros((2, 1), dtype=np.float32), "toy")
        sparse = graph.sparse()
        self.assertEqual(sparse.nnz, 2)
        self.assertGreater(sparse[0, 1], 0.0)

    def test_a_flat_index_gives_the_exact_graph(self):
        vectors = unit_vectors()
        exact = exact_graph(vectors, 5)
        flat = NeighborGraph.from_index(FaissIndex("Flat"), vectors, 5, batch_size=16)   # 60 items: a short last batch
        self.assertEqual(flat.source, "Flat")
        self.assertEqual(flat.ids.shape, (60, 5))
        self.assertEqual(flat.recall(exact), 1.0)
        np.testing.assert_allclose(flat.distances, exact.distances, atol=1e-3)
        self.assertFalse((flat.ids == np.arange(60)[:, None]).any())                     # no item lists itself

    def test_search_settings_are_named_in_the_source(self):
        graph = NeighborGraph.from_index(FaissIndex("HNSW8"), unit_vectors(), 5, {"efSearch": 32})
        self.assertEqual(graph.source, "HNSW8 efSearch=32")
        self.assertGreater(graph.recall(exact_graph(unit_vectors(), 5)), 0.9)

    def test_recall_is_the_share_of_reference_neighbours_found(self):
        reference = NeighborGraph(np.array([[1, 2], [0, 2], [0, 1]]), np.ones((3, 2), dtype=np.float32), "reference")
        found = NeighborGraph(np.array([[2, 1], [2, 0], [1, -1]]), np.ones((3, 2), dtype=np.float32), "found")
        self.assertAlmostEqual(found.recall(reference), 5 / 6)       # item 2 found one of its two
        self.assertEqual(reference.recall(reference), 1.0)

    def test_recall_can_be_checked_on_a_few_items(self):
        # Six items; rows 4 and 5 are checked. Item 5 wants neighbours 1 and 3 and found only 3.
        ones = np.ones((6, 2), dtype=np.float32)
        reference = NeighborGraph(np.array([[1, 2], [0, 2], [0, 1], [4, 5], [3, 0], [1, 3]]), ones, "reference")
        found = NeighborGraph(np.array([[1, 2], [0, 2], [0, 1], [4, 5], [3, 0], [4, 3]]), ones, "found")
        rows = [4, 5]
        np.testing.assert_array_equal(found.subset(rows).ids, [[3, 0], [4, 3]])
        self.assertAlmostEqual(found.subset(rows).recall(reference.subset(rows)), 3 / 4)
        with self.assertRaises(ValueError):
            found.subset(rows).recall(reference)

    def test_the_sparse_and_igraph_forms_are_built_once(self):
        graph = NeighborGraph(np.array([[1], [0], [0], [-1]]),
                              np.array([[0.5], [0.5], [2.0], [9.0]], dtype=np.float32), "toy")
        self.assertIs(graph.sparse(), graph.sparse())
        self.assertIs(graph.as_igraph(), graph.as_igraph())

    def test_the_igraph_form_has_one_weighted_edge_per_linked_pair(self):
        # Items 0 and 1 list each other at distance 0.5; item 2 lists item 0 at distance 2; item 3 is alone.
        graph = NeighborGraph(np.array([[1], [0], [0], [-1]]),
                              np.array([[0.5], [0.5], [2.0], [9.0]], dtype=np.float32), "toy")
        linked = graph.as_igraph()
        self.assertEqual(linked.vcount(), 4)
        self.assertFalse(linked.is_directed())
        weights = {tuple(sorted(pair)): weight for pair, weight in zip(linked.get_edgelist(), linked.es["weight"])}
        self.assertEqual(sorted(weights), [(0, 1), (0, 2)])
        self.assertAlmostEqual(weights[0, 1], 1 - 0.5 ** 2 / 2)       # the correlation at that distance
        self.assertAlmostEqual(weights[0, 2], 1e-6)                   # never zero or negative


class WardTreeTests(unittest.TestCase):
    def test_a_cut_applies_the_first_merges(self):
        # Four items: merge 0 joins items 0 and 1, merge 1 joins items 2 and 3, merge 2 joins the two pairs.
        tree = WardTree(np.array([[0, 1], [2, 3], [4, 5]]), n_items=4)
        self.assertEqual(len(set(tree.cut(4))), 4)
        three = tree.cut(3)
        self.assertEqual(three[0], three[1])
        self.assertEqual(len(set(three)), 3)
        two = tree.cut(2)
        self.assertEqual((two[0], two[2]), (two[1], two[3]))
        self.assertNotEqual(two[0], two[2])
        self.assertEqual(len(set(tree.cut(1))), 1)
        for count in (0, 5):
            with self.assertRaises(ValueError):
                tree.cut(count)

    def test_cuts_match_scikit_learn_and_are_nested(self):
        from sklearn.cluster import AgglomerativeClustering

        vectors = unit_vectors()
        graph = exact_graph(vectors, 8)
        tree = WardTree.fit(vectors.vectors, graph)
        self.assertEqual(tree.children.shape, (59, 2))

        reference = AgglomerativeClustering(n_clusters=6, linkage="ward", connectivity=graph.sparse(),
                                            compute_full_tree=True).fit(vectors.vectors).labels_
        six = tree.cut(6)
        self.assertEqual(len(set(six)), 6)
        self.assertEqual(agreement(six, reference), 1.0)
        self.assertEqual(agreement(reference, six), 1.0)
        self.assertEqual(agreement(tree.cut(12), six), 1.0)     # each finer cluster lies inside a coarser one


class HdbscanTests(unittest.TestCase):
    def test_two_far_apart_groups_are_never_put_in_one_cluster(self):
        graph, group = two_groups()
        labels = hdbscan_labels(graph, min_cluster_size=5, min_samples=3)

        clustered = labels >= 0
        self.assertEqual(set(group[clustered]), {0, 1})
        for cluster in set(labels[clustered]):
            self.assertEqual(len(set(group[labels == cluster])), 1)


class ModularityTests(unittest.TestCase):
    def setUp(self):
        self.graph, self.group = two_groups()

    def test_louvain_assigns_every_item_and_keeps_the_groups_apart(self):
        labels = louvain_labels(self.graph)
        self.assertEqual(len(labels), 60)
        self.assertTrue((labels >= 0).all())
        self.assertEqual(agreement(labels, self.group), 1.0)        # no cluster holds items of both groups

    def test_louvain_repeats_with_the_same_seed(self):
        first = louvain_labels(self.graph, resolution=2.0, seed=3)
        np.testing.assert_array_equal(first, louvain_labels(self.graph, resolution=2.0, seed=3))

    def test_greedy_modularity_peaks_at_the_two_groups_and_cuts_anywhere(self):
        tree = ModularityTree.fit(self.graph)
        self.assertEqual(tree.best_count, 2)
        best = tree.cut()
        self.assertEqual(agreement(best, self.group), 1.0)
        self.assertEqual(agreement(self.group, best), 1.0)
        five = tree.cut(5)
        self.assertEqual(len(set(five)), 5)
        self.assertEqual(agreement(five, best), 1.0)                # a finer cut lies inside the coarser one


class ClusterScorerTests(unittest.TestCase):
    def setUp(self):
        # Three labels: the first two are half alike, the third shares nothing with them.
        table = np.array([[1.0, 0.5, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 1.0]])
        self.codes = np.array([0, 0, 1, 2, 2, 0])
        self.coarse = np.array([False, False, False, False, True, False])
        self.scorer = ClusterScorer(table, self.codes, self.coarse)
        self.labels = np.array([0, 0, 0, 1, 1, -1])            # the last item is noise

    def test_the_label_score_follows_the_rules_of_the_search_score(self):
        # Cluster 0: items 0 and 1 score (1 + 0.5) / 2, item 2 scores (0.5 + 0.5) / 2.
        # Cluster 1: item 3's only mate is coarse, so it scores 0; item 4 is coarse and not scored.
        self.assertAlmostEqual(self.scorer.label_score(self.labels), (0.75 + 0.75 + 0.5 + 0.0) / 4)

    def test_a_row_describes_one_clustering(self):
        row = self.scorer.describe(self.labels)
        self.assertEqual(row["clusters"], 2)
        self.assertAlmostEqual(row["covered"], 5 / 6)
        self.assertAlmostEqual(row["largest"], 3 / 6)
        self.assertAlmostEqual(row["label_score"], 0.5)

    def test_all_noise_gives_no_clusters_and_no_score(self):
        row = self.scorer.describe(np.full(6, -1))
        self.assertEqual((row["clusters"], row["covered"], row["largest"]), (0, 0.0, 0.0))
        self.assertTrue(np.isnan(row["label_score"]))

    def test_the_shuffled_score_keeps_the_cluster_sizes(self):
        shuffled = np.random.default_rng(0).permutation(self.labels)
        self.assertEqual(self.scorer.shuffled_score(self.labels, seed=0), self.scorer.label_score(shuffled))

    def test_either_project_s_scorer_can_be_used(self):
        ish = SimpleNamespace(similarity=SimpleNamespace(table=self.scorer.table),
                              similarity_codes=self.codes, coarse=self.coarse)
        cells = SimpleNamespace(table=self.scorer.table, codes=self.codes, coarse=self.coarse)
        for scorer in (ish, cells):
            self.assertAlmostEqual(ClusterScorer.from_scorer(scorer).label_score(self.labels), 0.5)


class AgreementTests(unittest.TestCase):
    def test_the_same_clusters_under_other_numbers_agree_fully(self):
        self.assertEqual(agreement(np.array([0, 0, 1, 1]), np.array([5, 5, 2, 2])), 1.0)

    def test_a_cluster_split_in_the_reference_agrees_in_part(self):
        whole, split = np.array([0, 0, 0, 0]), np.array([0, 0, 0, 1])
        self.assertEqual(agreement(whole, split), 0.75)
        self.assertEqual(agreement(split, whole), 1.0)          # each part lies inside the whole

    def test_noise_in_either_is_left_out(self):
        self.assertEqual(agreement(np.array([0, 0, -1, 1]), np.array([3, 3, 3, -1])), 1.0)
        self.assertTrue(np.isnan(agreement(np.array([0, -1]), np.array([-1, 0]))))


if __name__ == "__main__":
    unittest.main()
