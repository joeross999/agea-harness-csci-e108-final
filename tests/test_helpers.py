"""Unit tests for the pieces that can be checked without the real data.

Run from the project root:

    python -m unittest discover -s tests -v

The metric tests use the worked examples from the course study guide
(lesson 10), so a pass means the functions match the course's definitions.
"""
from __future__ import annotations

import itertools
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.text import Text
from matplotlib.transforms import Bbox

from agea import metrics
from agea.anatomy import AnatomyScorer, LabelSimilarity, compact_codes, wu_palmer_table
from agea.atlas import UNCOLOURED, Atlas, Ontology
from agea.baseline import drop_self
from agea.cache import CacheStore, digest
from agea.cleaning import (VOXEL_BOTH, VOXEL_KEPT, VOXEL_LOW_COVERAGE, VOXEL_STATUS_LABELS, VOXEL_UNINFORMATIVE,
                           Cleaner)
from agea.config import CleaningRules, GridSpec
from agea.plots import (FAMILY_STYLES, LARGEST_MARKER, SMALLEST_MARKER, IndexView, MarkerScale, NamePlacer,
                        TradeoffOptions, plot_cluster_maps, plot_cluster_planes, plot_dropped_voxels,
                        plot_expression_values, plot_louvain_sweep, plot_missing_coverage, plot_similarity_by_rank,
                        plot_similarity_maps, plot_structure_levels, plot_tradeoff_bars, plot_tradeoff_ranks,
                        plot_tradeoff_scatter, plot_tradeoff_triangle, short_name)
from agea.representation import LogZScore, Representation
from agea.timing import TimingResult
from agea.tradeoff import (DERIVED_COLUMNS, TradeoffTriangle, add_derived_columns, beaten, cannot_fill,
                           higher_is_better, operating_points, rescale, rescale_from_floor, setting_text,
                           stored_bytes, summary_table, tied_ranks)


class MetricTests(unittest.TestCase):
    def test_dcg_matches_the_study_guide_example(self):
        gain = np.array([[3.0, 2.0, 3.0, 0.0, 1.0]])
        self.assertAlmostEqual(metrics.dcg(gain)[0], 6.149, places=3)

    def test_ndcg_matches_the_study_guide_example(self):
        gain = np.array([[3.0, 2.0, 3.0, 0.0, 1.0]])
        ideal = np.array([[3.0, 3.0, 2.0, 1.0, 0.0]])
        self.assertAlmostEqual(metrics.ndcg_at_k(gain, ideal, 5)[0], 0.972, places=3)

    def test_average_precision_matches_the_study_guide_example(self):
        relevant = np.array([[True, False, True, False, True]])
        self.assertAlmostEqual(metrics.average_precision(relevant, np.array([3]))[0], 0.756, places=3)

    def test_recall_at_k_counts_shared_neighbours(self):
        returned = np.array([[1, 2, 3, 4], [9, 8, 7, -1]])
        truth = np.array([[2, 1, 5, 6], [1, 2, 3, 4]])
        np.testing.assert_allclose(metrics.recall_at_k(returned, truth, 2), [1.0, 0.0])
        np.testing.assert_allclose(metrics.recall_at_k(returned, truth, 4), [0.5, 0.0])

    def test_recall_within_looks_deeper_into_the_returned_list(self):
        returned = np.array([[7, 8, 1, 2]])
        truth = np.array([[1, 2, 3, 4]])
        np.testing.assert_allclose(metrics.recall_within(returned, truth, k=2, r=2), [0.0])
        np.testing.assert_allclose(metrics.recall_within(returned, truth, k=2, r=4), [1.0])

    def test_reciprocal_rank(self):
        returned = np.array([[5, 6, 7], [5, 6, 7], [5, 6, 7]])
        np.testing.assert_allclose(metrics.reciprocal_rank(returned, np.array([5, 6, 9])), [1.0, 0.5, 0.0])

    def test_label_scores_remove_the_small_structure_ceiling(self):
        labels = np.array([1, 1, 1, 2, 2, 0])
        neighbors = np.array([[1, 2, 3, 4], [5, 4, 3, 2]])
        scores = metrics.label_scores(neighbors, labels[[0, 5]], labels, k=4)
        np.testing.assert_allclose(scores["precision"][0], 0.5)
        np.testing.assert_allclose(scores["recall"][0], 1.0)
        np.testing.assert_allclose(scores["precision_capped"][0], 1.0)
        self.assertTrue(np.isnan(scores["precision"][1]))  # the second query has no label


class TimingTests(unittest.TestCase):
    def test_raw_timings_are_reduced_to_the_stored_summary(self):
        # Three repeats of the batch and three single-query calls, all in seconds.
        result = TimingResult.from_samples(
            n_queries=3, batch_times=[0.5, 0.3, 0.4], latencies=[0.001, 0.002, 0.003], threads=8)
        self.assertAlmostEqual(result.batch_seconds, 0.4)           # median of the repeats
        self.assertAlmostEqual(result.latency_ms_median, 2.0)
        self.assertAlmostEqual(result.latency_ms_mean, 2.0)
        self.assertAlmostEqual(result.latency_ms_std, 1.0)          # sample standard deviation
        self.assertEqual(result.repeats, 3)
        self.assertAlmostEqual(result.seconds_per_1000_queries, 400.0 / 3)

    def test_a_single_call_reports_no_spread(self):
        result = TimingResult.from_samples(n_queries=1, batch_times=[0.2], latencies=[0.004], threads=1)
        self.assertEqual(result.latency_ms_std, 0.0)


class BaselineTests(unittest.TestCase):
    def test_drop_self_removes_by_id_not_position(self):
        ids = np.array([[0, 5, 6], [7, 1, 8], [3, 4, 9]])
        scores = np.array([[1.0, 0.9, 0.8], [0.9, 0.9, 0.7], [0.5, 0.4, 0.3]])
        kept_ids, kept_scores = drop_self(ids, scores, np.array([0, 1, 2]))
        np.testing.assert_array_equal(kept_ids, [[5, 6], [7, 8], [3, 4]])
        np.testing.assert_allclose(kept_scores, [[0.9, 0.8], [0.9, 0.7], [0.5, 0.4]])


class CacheTests(unittest.TestCase):
    def test_stamp_digest_is_stable_and_sensitive(self):
        self.assertEqual(digest({"a": 1, "b": (2, 3)}), digest({"b": [2, 3], "a": 1}))
        self.assertNotEqual(digest({"a": 1}), digest({"a": 2}))

    def test_entry_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            entry = CacheStore(Path(folder)).entry("thing", {"rules": CleaningRules()})
            self.assertFalse(entry.exists)
            entry.save_array("values", np.arange(5))
            entry.save_table("table", pd.DataFrame({"name": ["a", ""], "count": [1, 2]}))
            entry.commit(note="done")
            self.assertTrue(entry.exists)
            np.testing.assert_array_equal(entry.load_array("values"), np.arange(5))
            self.assertEqual(entry.load_table("table")["name"].tolist(), ["a", ""])
            self.assertEqual(entry.details()["note"], "done")


class GridTests(unittest.TestCase):
    def test_flat_index_round_trip(self):
        grid = GridSpec()
        x, y, z = grid.flat_to_xyz(grid.xyz_to_flat(27, 16, 21))
        self.assertEqual((int(x), int(y), int(z)), (27, 16, 21))
        self.assertEqual(grid.n_points, 159326)


class CleaningTests(unittest.TestCase):
    def make_dataset(self):
        """Five experiments by six voxels. Genes A and B each have two replicates."""
        m = -1.0
        expression = np.array([
            [1, 1, 1, m, 1, 1],   # A, one missing voxel
            [1, 1, m, m, 1, 1],   # A, two missing: the worse replicate
            [1, 1, 1, m, 1, 1],   # B
            [1, m, 1, m, 1, m],   # B, worse replicate
            [m, m, m, m, 1, 1],   # C, missing most of the brain
        ], dtype=np.float32)
        experiments = pd.DataFrame({"experiment_id": [10, 11, 12, 13, 14], "gene": ["A", "A", "B", "B", "C"]})
        voxels = pd.DataFrame({"depth": [5, 5, 5, 5, 2, 5]})   # voxel 4 has only a coarse label
        atlas = SimpleNamespace(voxels=voxels)
        mask = expression < 0
        return SimpleNamespace(experiments=experiments, expression=expression, atlas=atlas,
                               missing_mask=lambda: mask)

    def test_rules_apply_in_order_and_are_reported(self):
        rules = CleaningRules(max_voxel_missing=0.5, max_experiment_missing=0.5)
        clean = Cleaner(self.make_dataset(), rules).run()
        # Replicates: experiments 0 and 2 are the better-covered ones; C has no replicate.
        np.testing.assert_array_equal(clean.best_replicate, [True, False, True, False, True])
        # Voxel 3 is missing in every kept experiment; voxel 4 has an uninformative label.
        np.testing.assert_array_equal(clean.voxel_rows, [0, 1, 2, 5])
        self.assertEqual(clean.voxel_status[3], VOXEL_LOW_COVERAGE)
        self.assertEqual(clean.voxel_status[4], VOXEL_UNINFORMATIVE)
        self.assertEqual(clean.voxel_status[0], VOXEL_KEPT)
        # Experiment C is missing 3 of the 4 kept voxels and is dropped for coverage.
        np.testing.assert_array_equal(clean.experiment_rows, [0, 2])
        self.assertEqual(clean.attrition["experiments"].tolist(), [5, 3, 3, 3, 2])
        self.assertEqual(clean.attrition["voxels"].tolist(), [6, 6, 5, 4, 4])
        self.assertEqual(sorted(clean.dropped_experiments["experiment_id"]), [11, 13, 14])
        np.testing.assert_array_equal(clean.clean_row_of([0, 3, 5]), [0, -1, 3])

    def test_no_rules_keeps_everything(self):
        clean = Cleaner(self.make_dataset(), CleaningRules.none()).run()
        self.assertEqual((clean.n_experiments, clean.n_voxels), (5, 6))

    def test_status_code_for_voxels_failing_both_rules(self):
        dataset = self.make_dataset()
        dataset.atlas.voxels.loc[3, "depth"] = 1   # voxel 3 is now low coverage and uninformative
        clean = Cleaner(dataset, CleaningRules()).run()
        self.assertEqual(clean.voxel_status[3], VOXEL_BOTH)


class RepresentationTests(unittest.TestCase):
    def test_log_z_score_fills_missing_at_the_gene_mean(self):
        energy = np.array([[0.0, 1.0, 3.0, -1.0], [2.0, 2.0, 2.0, 2.0]], dtype=np.float32)
        missing = energy < 0
        values = LogZScore().prepare(energy.copy(), missing)
        self.assertEqual(values[0, 3], 0.0)                              # missing entry sits at the mean
        self.assertAlmostEqual(float(values[0, :3].mean()), 0.0, places=5)
        np.testing.assert_allclose(values[1], 0.0, atol=1e-6)            # a flat gene carries no signal

    def test_check_rejects_vectors_that_are_not_unit_length(self):
        with self.assertRaises(ValueError):
            Representation.check(np.array([[3.0, -3.0], [1.0, -1.0]], dtype=np.float32))

    def test_compact_codes_reserve_zero_for_undefined(self):
        codes = compact_codes(np.array([50, 0, 7, 50]), undefined=0)
        self.assertEqual(codes[1], 0)
        self.assertEqual(codes[0], codes[3])
        self.assertTrue((codes[[0, 2, 3]] > 0).all())


class LabelSimilarityTests(unittest.TestCase):
    def make_ontology(self) -> Ontology:
        """root > grey > (cortex > (motor, visual), thalamus). Ids 1 to 6 in that order."""
        def node(structure_id, acronym, children=()):
            return {"id": structure_id, "acronym": acronym, "name": acronym, "children": list(children)}

        cortex = node(3, "cortex", [node(4, "motor"), node(5, "visual")])
        return Ontology(node(1, "root", [node(2, "grey", [cortex, node(6, "thalamus")])]))

    def test_wu_palmer_table_from_paths(self):
        # Paths below the root for five labels; 0 pads the shallower ones.
        paths = np.array([
            [1, 2, 3],   # A
            [1, 2, 4],   # B: parts from A at the last level
            [1, 5, 0],   # C: parts from A after the first level
            [1, 0, 0],   # D: an ancestor of all three
            [6, 7, 0],   # E: shares nothing with the others below the root
        ])
        table = wu_palmer_table(paths)
        np.testing.assert_allclose(table[0], [1.0, 4 / 6, 2 / 5, 2 / 4, 0.0], rtol=1e-6)
        np.testing.assert_allclose(table, table.T)
        np.testing.assert_allclose(np.diag(table), 1.0)

    def test_table_from_the_structure_tree_survives_the_cache(self):
        similarity = LabelSimilarity.build(self.make_ontology(), np.array([6, 4, 5, 2, 3, 4]))
        np.testing.assert_array_equal(similarity.structure_ids, [2, 3, 4, 5, 6])
        np.testing.assert_array_equal(similarity.depths, [1, 2, 3, 3, 2])
        motor, visual, thalamus, cortex = similarity.codes(np.array([4, 5, 6, 3]))
        self.assertAlmostEqual(float(similarity.table[motor, visual]), 2 * 2 / (3 + 3), places=6)
        self.assertAlmostEqual(float(similarity.table[motor, thalamus]), 2 * 1 / (3 + 2), places=6)
        self.assertAlmostEqual(float(similarity.table[motor, cortex]), 2 * 2 / (3 + 2), places=6)
        with self.assertRaises(ValueError):
            similarity.codes(np.array([99]))

        with tempfile.TemporaryDirectory() as folder:
            entry = CacheStore(Path(folder)).entry("label_similarity", {"measure": "wu_palmer"})
            similarity.save(entry)
            loaded = LabelSimilarity.load(entry)
        np.testing.assert_allclose(loaded.table, similarity.table)

    def test_graded_score_zeroes_coarse_neighbours_and_skips_coarse_queries(self):
        ontology = self.make_ontology()
        # Five voxels: motor, motor, visual, thalamus, and one labelled only "grey".
        voxels = pd.DataFrame({"structure_id": [4, 4, 5, 6, 2], "depth": [3, 3, 3, 2, 1], "layer": [""] * 5})
        atlas = SimpleNamespace(voxels=voxels, ontology=ontology)
        clean = SimpleNamespace(voxel_rows=np.arange(5))
        similarity = LabelSimilarity.build(ontology, voxels["structure_id"].to_numpy())
        scorer = AnatomyScorer(atlas, clean, depths=(2,), min_structure_voxels=1,
                               similarity=similarity, coarse_max_depth=1)

        # Query 0 (motor) gets motor, visual, thalamus and the coarse voxel; query 4 is itself coarse.
        scores = scorer.graded(np.array([[1, 2, 3, 4], [0, 1, 2, 3]]), np.array([0, 4]), k=4)
        self.assertAlmostEqual(scores[0], (1.0 + 4 / 6 + 2 / 5 + 0.0) / 4, places=6)
        self.assertTrue(np.isnan(scores[1]))
        # A missing result (-1) scores zero.
        np.testing.assert_allclose(scorer.graded(np.array([[1, -1]]), np.array([0]), k=2), [0.5])


class StructureLevelTests(unittest.TestCase):
    def make_atlas(self) -> Atlas:
        """A 3 x 2 x 2 grid over the tree root > grey > (cortex > motor, thalamus); the first point is outside."""
        def node(structure_id, acronym, colour=None, children=()):
            made = {"id": structure_id, "acronym": acronym, "name": acronym, "children": list(children)}
            if colour:
                made["color_hex_triplet"] = colour
            return made

        cortex = node(3, "cortex", "00FF00", [node(4, "motor", "0000FF")])
        root = node(1, "root", children=[node(2, "grey", "FF0000", [cortex, node(6, "thalamus")])])
        annotation = np.array([0, 2, 3, 4, 4, 6, 6, 3, 4, 2, 6, 4], dtype=np.uint32)
        return Atlas(GridSpec(dims=(3, 2, 2)), annotation, Ontology(root))

    def test_tree_keeps_colours_and_defaults_to_grey(self):
        ontology = self.make_atlas().ontology
        self.assertEqual(ontology.colour(4), "#0000FF")
        self.assertEqual(ontology.colour(6), UNCOLOURED)   # the tree gives thalamus no colour

    def test_one_panel_per_depth_in_the_ancestors_colours(self):
        matplotlib.use("Agg")   # draw off screen
        atlas = self.make_atlas()
        figure = plot_structure_levels(atlas, depths=(1, 2, 3), plane=0)
        self.assertEqual(len(figure.axes), 3)
        self.assertEqual(figure.axes[0].get_title(), "Depth 1: 1 structure")
        # At depth 1 every brain voxel is "grey", drawn in its red; the point outside the brain is white.
        image = np.asarray(figure.axes[0].images[0].get_array())
        np.testing.assert_allclose(image[0, 0], [1.0, 1.0, 1.0])
        np.testing.assert_allclose(image[0, 1], [1.0, 0.0, 0.0])
        plt.close(figure)

        figure = plot_structure_levels(atlas, depths=(2,), plane=1, view="coronal")
        self.assertEqual(len(figure.axes), 1)
        plt.close(figure)

    def test_plane_and_view_are_checked(self):
        atlas = self.make_atlas()
        with self.assertRaises(ValueError):
            plot_structure_levels(atlas, plane=5)          # the tiny grid has two sagittal planes
        with self.assertRaises(ValueError):
            plot_structure_levels(atlas, plane=0, view="axial")


class SimilarityMapTests(unittest.TestCase):
    """The tiny 3 x 2 x 2 atlas, with brain row 9 (grid point 1, 1, 1) dropped by cleaning.

    The seed is clean row 6, at grid point (1, 0, 1). Its coronal plane, x = 1, holds clean
    rows 0, 3 and 6 and the dropped voxel; the image has rows y and columns z.
    """

    def setUp(self):
        matplotlib.use("Agg")   # draw off screen
        self.atlas = StructureLevelTests.make_atlas(self)
        self.clean = SimpleNamespace(voxel_rows=np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 10]))
        self.exact = np.linspace(0.0, 0.9, 10)                 # clean row r scores r / 10

    @staticmethod
    def values(image) -> np.ndarray:
        return np.ma.filled(image.get_array().astype(float), np.nan)

    def test_a_full_map_colours_every_cleaned_voxel_in_the_plane(self):
        figure = plot_similarity_maps(self.atlas, self.clean, 6, {"exact": self.exact}, views=("coronal",))
        axis = figure.axes[0]
        self.assertEqual(len(axis.images), 1)                   # no grey layer for a full map
        np.testing.assert_allclose(self.values(axis.images[0]), [[0.0, 0.6], [0.3, np.nan]])   # dropped: blank
        np.testing.assert_allclose(axis.lines[0].get_xydata(), [[1, 0]])                         # seed: z 1, y 0
        np.testing.assert_allclose(axis.images[0].get_clim(), (0.0, 0.9), rtol=1e-6)            # the map's range
        self.assertEqual(axis.get_title(), "coronal, x = 1 (0.2 mm)")
        plt.close(figure)

        figure = plot_similarity_maps(self.atlas, self.clean, 6, {"exact": self.exact})        # the three views
        self.assertEqual([axis.get_title().split(",")[0] for axis in figure.axes[:3]],
                         ["coronal", "horizontal", "sagittal"])
        np.testing.assert_allclose([axis.lines[0].get_xydata()[0] for axis in figure.axes[:3]],
                                   [[1, 0], [1, 1], [1, 0]])
        plt.close(figure)

    def test_a_result_list_colours_only_its_voxels_and_greys_the_rest(self):
        ids, scores = np.array([[6, 3, -1]]), np.array([[1.0, 0.5, 9.9]])   # as FAISS gives them, one slot empty
        figure = plot_similarity_maps(self.atlas, self.clean, 6, {"exact": self.exact, "top 2": (ids, scores)},
                                      views=("coronal",))
        grey, coloured = figure.axes[1].images                  # the list's row
        np.testing.assert_allclose(self.values(coloured), [[np.nan, 1.0], [0.5, np.nan]])
        np.testing.assert_array_equal(np.isfinite(self.values(grey)), [[True, False], [False, False]])
        np.testing.assert_allclose(coloured.get_clim(), (0.0, 0.9), rtol=1e-6)   # the first map's scale, shared
        entries = [text.get_text() for text in figure.legends[0].get_texts()]
        self.assertIn("in the cleaned data, not returned by the search", entries)
        plt.close(figure)

    def test_a_bad_seed_view_or_map_is_refused(self):
        with self.assertRaises(ValueError):
            plot_similarity_maps(self.atlas, self.clean, 10, {"exact": self.exact})   # clean rows run 0 to 9
        with self.assertRaises(ValueError):
            plot_similarity_maps(self.atlas, self.clean, 6, {"exact": self.exact}, views=("axial",))
        with self.assertRaises(ValueError):
            plot_similarity_maps(self.atlas, self.clean, 6, {"exact": self.exact[:9]})   # one value short


class SimilarityByRankTests(unittest.TestCase):
    def setUp(self):
        matplotlib.use("Agg")   # draw off screen
        self.steep = np.array([[0.9, 0.7, 0.5], [0.8, 0.6, 0.4], [1.0, 0.8, 0.6]])   # medians 0.9, 0.7, 0.5
        self.flat = SimpleNamespace(scores=np.full((2, 3), 0.6))                     # read like a NeighborLists

    def test_one_median_line_and_band_per_set_with_its_marked_ranks(self):
        figure = plot_similarity_by_rank({"steep": self.steep, "flat": self.flat}, marked=(1, 3, 10))
        axis = figure.axes[0]
        np.testing.assert_allclose(axis.lines[0].get_xydata(), [[1, 0.9], [2, 0.7], [3, 0.5]])
        self.assertEqual(len(axis.collections), 2)                                    # one band per set
        # Rank 10 is deeper than the lists: neither marked nor a tick.
        self.assertEqual([text.get_text() for text in axis.texts], ["0.900", "0.500", "0.600", "0.600"])
        self.assertEqual([tick.get_text() for tick in axis.get_xticklabels()], ["1", "3"])
        self.assertEqual([text.get_text() for text in axis.get_legend().get_texts()][:2],
                         ["steep (3 queries)", "flat (2 queries)"])
        plt.close(figure)

        figure = plot_similarity_by_rank({"steep": self.steep}, band=None)
        self.assertEqual(len(figure.axes[0].collections), 0)
        plt.close(figure)

    def test_bad_sets_are_refused(self):
        for sets in ({}, {name: self.steep for name in "abcd"}, {"one row": np.ones(3)}):
            with self.assertRaises(ValueError):
                plot_similarity_by_rank(sets)


class ClusterMapTests(unittest.TestCase):
    """The atlas and seed of SimilarityMapTests: seed clean row 6 at grid point (1, 0, 1), brain row 9 dropped.

    Clean row 9 is unassigned (-1), and the seed is in cluster 19 (clean rows 1, 2, 5 and 6), drawn as 16,
    the seed's colour; other clusters are drawn as their label mod 16. Coronal plane x = 1, rows y and
    columns z: clean rows [[0, 6], [3, dropped]].
    """

    def setUp(self):
        matplotlib.use("Agg")   # draw off screen
        self.atlas = StructureLevelTests.make_atlas(self)
        self.clean = SimpleNamespace(voxel_rows=np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 10]))
        self.coarse = np.array([0, 19, 19, 0, 2, 19, 19, 2, 0, -1])

    def test_one_row_per_clustering_and_one_panel_per_view(self):
        figure = plot_cluster_maps(self.atlas, self.clean, 6, {"coarse": self.coarse, "fine": np.arange(10)})
        self.assertEqual(len(figure.axes), 6)
        self.assertEqual([axis.get_title().split(",")[0] for axis in figure.axes[:3]],
                         ["coronal", "horizontal", "sagittal"])
        self.assertEqual([figure.axes[0].get_ylabel(), figure.axes[3].get_ylabel()],
                         ["coarse\n3 clusters", "fine\n10 clusters"])
        coronal, _, sagittal = (SimilarityMapTests.values(axis.images[0]) for axis in figure.axes[:3])
        np.testing.assert_allclose(coronal, [[0, 16], [0, np.nan]])            # the seed's cluster: 16
        np.testing.assert_allclose(sagittal, [[16, 16, 2], [0, np.nan, -1]])   # -1 stays -1: grey
        image = figure.axes[0].images[0]
        for value, colour in ((16, "#ff00aa"), (-1, "#dcdcdc")):                  # the seed's magenta; grey
            np.testing.assert_allclose(image.cmap(image.norm(value)), matplotlib.colors.to_rgba(colour))
        self.assertEqual([text.get_text() for text in figure.legends[0].get_texts()],
                         ["seed voxel", "the seed's cluster", "other clusters (colours repeat every 16)",
                          "unassigned (-1)"])
        plt.close(figure)

    def test_the_seeds_cluster_is_outlined(self):
        figure = plot_cluster_maps(self.atlas, self.clean, 6, {"coarse": self.coarse}, views=("coronal",))
        outline = figure.axes[0].collections[0]
        np.testing.assert_allclose(outline.levels, [0.5])
        # Only the seed's voxel of this plane is in its cluster, so the outline runs around it alone.
        vertices = np.concatenate([path.vertices for path in outline.get_paths()])
        self.assertLessEqual(np.abs(vertices - [1, 0]).max(), 0.5 + 1e-9)
        cross = figure.axes[0].lines[0]
        for mark in (outline, cross):                                       # white, edged in black
            self.assertEqual(len(mark.get_path_effects()), 1)
        np.testing.assert_allclose(outline.get_edgecolor()[0], [1, 1, 1, 1])
        self.assertEqual(cross.get_color(), "white")
        plt.close(figure)

        unassigned = np.where(np.arange(10) == 6, -1, self.coarse)          # a seed with no cluster: no outline
        figure = plot_cluster_maps(self.atlas, self.clean, 6, {"hdbscan": unassigned}, views=("coronal",))
        self.assertEqual(len(figure.axes[0].collections), 0)
        plt.close(figure)

    def test_bad_seed_view_or_labels_are_refused(self):
        for seed, clusterings, views in ((10, {"coarse": self.coarse}, ("coronal",)),          # rows run 0 to 9
                                         (6, {"coarse": self.coarse}, ("axial",)),
                                         (6, {"short": self.coarse[:9]}, ("coronal",)),
                                         (6, {"float": self.coarse.astype(float)}, ("coronal",)),
                                         (6, {}, ("coronal",))):
            with self.assertRaises(ValueError):
                plot_cluster_maps(self.atlas, self.clean, seed, clusterings, views=views)


class ClusterPlaneTests(unittest.TestCase):
    """The atlas, clean rows and labels of ClusterMapTests: one clustering on several planes per view."""

    def setUp(self):
        ClusterMapTests.setUp(self)

    @staticmethod
    def strips(figure) -> list[list]:
        return [strip.axes for strip in figure.subfigs]

    def test_one_strip_per_view_with_a_plane_moved_onto_the_seed(self):
        # One evenly spaced plane per view, moved onto the seed's plane: x = 1, y = 0, z = 1.
        figure = plot_cluster_planes(self.atlas, self.clean, self.coarse, n_planes=1, seed_row=6)
        strips = self.strips(figure)
        self.assertEqual([len(axes) for axes in strips], [1, 1, 1])
        self.assertEqual([axes[0].get_title() for axes in strips],
                         ["x = 1 (0.2 mm)", "y = 0 (0.0 mm)", "z = 1 (0.2 mm)"])
        np.testing.assert_allclose(SimilarityMapTests.values(strips[0][0].images[0]), [[0, 16], [0, np.nan]])
        np.testing.assert_allclose([axes[0].lines[0].get_xydata()[0] for axes in strips], [[1, 0], [1, 1], [1, 0]])
        self.assertEqual([len(axes[0].collections) for axes in strips], [1, 1, 1])   # the seed's cluster outlined
        self.assertEqual(figure.get_suptitle(), "3 clusters, seed voxel in cortex at grid point (1, 0, 1)")
        plt.close(figure)

    def test_chosen_planes_and_no_seed(self):
        figure = plot_cluster_planes(self.atlas, self.clean, self.coarse, views=("coronal",),
                                     planes={"coronal": [2, 0]})
        axes = self.strips(figure)[0]
        self.assertEqual([axis.get_title() for axis in axes], ["x = 0 (0.0 mm)", "x = 2 (0.4 mm)"])
        # x = 0, rows y and columns z: [[outside, clean 5], [clean 2, clean 8]]; label 19 repeats as 3.
        np.testing.assert_allclose(SimilarityMapTests.values(axes[0].images[0]), [[np.nan, 3], [3, 0]])
        self.assertEqual(sum(len(axis.lines) + len(axis.collections) for axis in axes), 0)   # nothing singled out
        self.assertEqual([text.get_text() for text in figure.legends[0].get_texts()],
                         ["other clusters (colours repeat every 16)", "unassigned (-1)"])
        self.assertEqual(figure.get_suptitle(), "3 clusters")
        plt.close(figure)

    def test_bad_planes_views_or_labels_are_refused(self):
        for options in ({"planes": {"coronal": [3]}}, {"planes": {"axial": [0]}}, {"views": ("axial",)},
                        {"n_planes": 0}, {"seed_row": 10}):
            with self.assertRaises(ValueError):
                plot_cluster_planes(self.atlas, self.clean, self.coarse, **options)
        with self.assertRaises(ValueError):
            plot_cluster_planes(self.atlas, self.clean, self.coarse[:9])


class LouvainSweepTests(unittest.TestCase):
    def setUp(self):
        matplotlib.use("Agg")   # draw off screen
        # Two graphs, rows deliberately out of resolution order.
        self.runs = [{"resolution": resolution, "neighbors": neighbors, "clusters": clusters,
                      "label_score": score, "shuffled": 0.27}
                     for neighbors, resolution, clusters, score in ((10, 2.0, 90, 0.50), (10, 0.5, 31, 0.44),
                                                                    (20, 0.5, 21, 0.49), (20, 2.0, 60, 0.56))]

    def test_one_line_per_graph_in_resolution_order_with_chance_and_reference(self):
        ward = pd.DataFrame({"clusters": [20, 60], "label_score": [0.54, 0.60]})
        figure = plot_louvain_sweep(self.runs, reference=ward, reference_label="Ward, 20 neighbors")
        axis = figure.axes[0]
        lines = {line.get_label(): line for line in axis.get_lines()}
        self.assertEqual(list(lines), ["10 neighbors", "20 neighbors", "Ward, 20 neighbors",
                                       "shuffled clusters (chance)"])
        np.testing.assert_array_equal(lines["10 neighbors"].get_xdata(), [31, 90])      # by resolution
        np.testing.assert_allclose(lines["shuffled clusters (chance)"].get_ydata(), [0.27, 0.27])
        self.assertEqual(axis.get_xscale(), "log")
        self.assertEqual([tick.get_text() for tick in axis.get_xticklabels()], ["20", "50"])
        self.assertIn("resolution 0.5 to 2", axis.get_xlabel())
        plt.close(figure)

    def test_a_graph_name_splits_the_lines_before_the_neighbour_count(self):
        named = [{**run, "graph": "expression" if run["neighbors"] == 10 else "position"} for run in self.runs]
        without_counts = [{key: value for key, value in run.items() if key != "neighbors"} for run in named]
        for runs, expected in ((without_counts, ["expression", "position"]),
                               (named, ["expression, 10 neighbors", "position, 20 neighbors"])):
            figure = plot_louvain_sweep(runs)
            self.assertEqual([line.get_label() for line in figure.axes[0].get_lines()][:2], expected)
            np.testing.assert_array_equal(figure.axes[0].get_lines()[0].get_xdata(), [31, 90])
            plt.close(figure)

        same_name = [{**run, "graph": "expression"} for run in self.runs]   # one name, two counts: two lines
        figure = plot_louvain_sweep(same_name)
        self.assertEqual([line.get_label() for line in figure.axes[0].get_lines()][:2],
                         ["expression, 10 neighbors", "expression, 20 neighbors"])
        plt.close(figure)

    def test_more_graphs_than_the_palette_holds_is_refused(self):
        runs = [{**self.runs[0], "neighbors": neighbors} for neighbors in (3, 5, 10, 15, 20, 30)]
        with self.assertRaises(ValueError):
            plot_louvain_sweep(runs)
        with self.assertRaises(ValueError):                                   # nothing names the graph
            plot_louvain_sweep([{key: value for key, value in run.items() if key != "neighbors"}
                                for run in self.runs])


class DataPreparationFigureTests(unittest.TestCase):
    def test_dropped_voxels_take_a_view_and_planes(self):
        matplotlib.use("Agg")   # draw off screen
        atlas = StructureLevelTests.make_atlas(self)       # the same tiny 3 x 2 x 2 atlas
        status = np.zeros(atlas.n_brain_voxels, dtype=np.int8)
        status[:2] = VOXEL_LOW_COVERAGE
        counts = pd.Series(np.bincount(status, minlength=len(VOXEL_STATUS_LABELS)),
                           index=list(VOXEL_STATUS_LABELS.values()))
        clean = SimpleNamespace(voxel_status=status, voxel_status_counts=lambda: counts)

        figure = plot_dropped_voxels(atlas, clean)           # as before: eight coronal planes
        self.assertEqual(len(figure.axes), 8)
        self.assertTrue(figure.axes[0].get_title().startswith("x = "))
        plt.close(figure)
        figure = plot_dropped_voxels(atlas, clean, view="sagittal", planes=[1])
        self.assertEqual(len(figure.axes), 1)
        self.assertEqual(figure.axes[0].get_title(), "z = 1 (0.2 mm)")
        self.assertEqual(figure.axes[0].images[0].get_array().shape, (2, 3))    # y down, x across
        plt.close(figure)
        figure = plot_dropped_voxels(atlas, clean, view="horizontal", planes=[1, 0])
        self.assertEqual([axis.get_title()[:5] for axis in figure.axes], ["y = 0", "y = 1"])   # in increasing order
        plt.close(figure)
        with self.assertRaises(ValueError):
            plot_dropped_voxels(atlas, clean, view="sagittal", planes=[2])       # z runs 0 to 1 on this grid
        with self.assertRaises(ValueError):
            plot_dropped_voxels(atlas, clean, view="axial")

    def test_expression_values_leave_out_missing_and_repeat_exactly(self):
        matplotlib.use("Agg")   # draw off screen
        m = -1.0
        dataset = SimpleNamespace(expression=np.array([[0, 1, m], [2, m, 4], [1, 1, 1], [m, m, 9]], dtype=np.float32))

        def counted(figure):
            return [sum(bar.get_height() for bar in axis.patches) for axis in figure.axes]

        figure = plot_expression_values(dataset, n_experiments=10)       # more than there are: all four
        self.assertEqual(counted(figure), [8, 8])                        # the four missing entries left out
        plt.close(figure)
        clean = SimpleNamespace(experiment_rows=np.array([0, 2]), voxel_rows=np.array([0, 1]))
        figure = plot_expression_values(dataset, clean=clean)
        self.assertEqual(counted(figure), [4, 4])                        # kept experiments and voxels only
        plt.close(figure)
        first = plot_expression_values(dataset, n_experiments=2, seed=3)
        second = plot_expression_values(dataset, n_experiments=2, seed=3)
        heights = [[[bar.get_height() for bar in axis.patches] for axis in figure.axes] for figure in (first, second)]
        self.assertEqual(heights[0], heights[1])                          # the same sample every time
        plt.close(first)
        plt.close(second)

    def test_coverage_draws_each_threshold_with_what_it_drops(self):
        matplotlib.use("Agg")   # draw off screen
        clean = SimpleNamespace(voxel_missing=np.array([0.1, 0.5, 0.6, 0.9], dtype=np.float32),
                                experiment_missing=np.array([0.1, 0.35, 0.2, 0.9], dtype=np.float32),
                                best_replicate=np.array([True, True, True, False]))
        figure = plot_missing_coverage(clean, CleaningRules(max_voxel_missing=0.5, max_experiment_missing=0.3))
        notes = [text.get_text() for axis in figure.axes for text in axis.texts]
        self.assertIn("threshold 50%\n2 voxels dropped", notes)          # 0.5 itself is kept, as in cleaning
        self.assertIn("threshold 30%\n1 experiment dropped", notes)      # the 0.9 is a replicate, not counted
        plt.close(figure)
        figure = plot_missing_coverage(clean, CleaningRules(max_voxel_missing=None, max_experiment_missing=None))
        self.assertEqual([len(axis.lines) for axis in figure.axes], [0, 0])   # no rule, no line
        plt.close(figure)


def result_row(label, family, recall, latency, memory, search_params="{}", n=60_000, train=1.0):
    """One row of a results table, with only the columns the trade-off figures read.

    The label score is made up from recall: 0.25 at recall 0, 0.75 at recall 1.
    The factory string is the label, as in the real table. Vectors have 64
    dimensions, searches ask for 100 results, and adding takes 0.5 s.
    """
    return {"database": "log1p_z", "label": label, "family": family, "factory": label, "n": n, "d": 64,
            "build_params": "{}", "search_params": search_params, "search_depth": 100, "recall@100": recall,
            "mrr": recall, "wu_palmer@100": 0.25 + recall / 2, "latency_ms_median": latency, "memory_mb": memory,
            "train_seconds": train, "add_seconds": 0.5}


def overlaps(first: Bbox, second: Bbox) -> bool:
    """True when two boxes share more than a sliver (half a pixel each way)."""
    common = Bbox.intersection(first, second)
    return common is not None and common.width > 0.5 and common.height > 0.5


class TradeoffTests(unittest.TestCase):
    def make_results(self):
        """Flat and two indexes whose speed and memory are powers of ten, so the scores come out round."""
        return pd.DataFrame([
            result_row("Flat", "flat", 1.0, 10.0, 100.0),
            result_row("A", "graph", 0.5, 1.0, 10.0),
            result_row("B", "quantization", 0.0, 0.1, 1.0),
        ])

    def make_sweep(self):
        """Flat, an HNSW sweep given out of order, and one IVF setting.

        At k = 100, efSearch 16 and 64 cannot fill the list; nprobe 16 on 128
        lists of about 470 items can.
        """
        return pd.DataFrame([
            result_row("Flat", "flat", 1.0, 10.0, 100.0),
            result_row("HNSW8", "graph", 0.99, 0.5, 100.0, '{"efSearch": 256}'),
            result_row("HNSW8", "graph", 0.60, 0.1, 100.0, '{"efSearch": 16}'),
            result_row("HNSW8", "graph", 0.95, 0.2, 100.0, '{"efSearch": 64}'),
            result_row("IVF128,Flat", "quantization", 0.98, 1.0, 100.0, '{"nprobe": 16}'),
        ])

    @staticmethod
    def scores(triangle, label):
        row = triangle.table.set_index("label").loc[label]
        return [row["accuracy_score"], row["speed_score"], row["memory_score"]]

    def assert_no_overlaps(self, figure):
        """No two placed texts overlap, and no legend touches a panel or a placed text."""
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        texts = [Text.get_window_extent(text, renderer) for ax in figure.axes for artist in ax.artists
                 if isinstance(artist, NamePlacer) for text in artist.placed]
        legends = [legend.get_window_extent(renderer) for legend in figure.legends]
        legends += [ax.get_legend().get_window_extent(renderer) for ax in figure.axes if ax.get_legend()]
        for first, second in itertools.combinations(texts, 2):
            self.assertFalse(overlaps(first, second), "two names overlap")
        for legend in legends:
            for box in [*texts, *(ax.bbox for ax in figure.axes)]:
                self.assertFalse(overlaps(legend, box), "the legend covers a panel or a name")

    def test_scores_run_from_worst_to_best_with_log_speed_and_memory(self):
        triangle = TradeoffTriangle(self.make_results(), flat="point")
        np.testing.assert_allclose(self.scores(triangle, "Flat"), [1.0, 0.0, 0.0])
        np.testing.assert_allclose(self.scores(triangle, "A"), [0.5, 0.5, 0.5])
        np.testing.assert_allclose(self.scores(triangle, "B"), [0.0, 1.0, 1.0])
        self.assertEqual(triangle.ranges["speed"], (10.0, 0.1))           # worst, then best

    def test_scores_are_relative_to_the_indexes_shown(self):
        triangle = TradeoffTriangle(self.make_results(), labels=["A"], flat="point")
        self.assertEqual(sorted(triangle.table["label"]), ["A", "Flat"])
        np.testing.assert_allclose(self.scores(triangle, "A"), [0.0, 1.0, 1.0])   # B is gone, so A is now best

    def test_flat_is_left_out_unless_asked_for(self):
        results = self.make_results()
        triangle = TradeoffTriangle(results)
        self.assertEqual(sorted(triangle.table["label"]), ["A", "B"])
        self.assertEqual(triangle.flat_row["label"], "Flat")                    # kept aside for speed-up, not shown
        without = TradeoffTriangle(results[results["family"] != "flat"])       # no Flat row is needed
        self.assertIsNone(without.flat_row)
        np.testing.assert_allclose(self.scores(without, "A"), self.scores(triangle, "A"))
        line = TradeoffTriangle(results, flat="line")
        self.assertEqual(sorted(line.table["label"]), ["A", "B"])               # a line is not a point...
        np.testing.assert_allclose(self.scores(line, "A"), [1.0, 0.0, 0.0])     # ...and moves no score
        self.assertEqual(line.flat_row["label"], "Flat")

    def test_flat_needs_one_row_when_asked_for_and_labels_must_exist(self):
        results = self.make_results()
        no_flat = results[results["family"] != "flat"]
        for flat in ("point", "line"):
            with self.assertRaises(ValueError):
                TradeoffTriangle(no_flat, flat=flat)
        with self.assertRaises(ValueError):
            TradeoffTriangle(results, labels=["not run"])
        with self.assertRaises(ValueError):
            TradeoffTriangle(results, labels=["Flat"])                          # Flat comes with flat=
        with self.assertRaises(ValueError):
            TradeoffTriangle(results, flat="sometimes")

    def test_a_tied_axis_scores_every_row_one(self):
        np.testing.assert_allclose(rescale(pd.Series([3.0, 3.0]), higher_is_better=False, log_scale=True), [1.0, 1.0])

    def test_position_shows_the_mix_and_size_the_average(self):
        results = pd.DataFrame([
            result_row("Flat", "flat", 1.0, 10.0, 100.0),           # recall only: bottom-right corner
            result_row("Fast", "graph", 0.0, 1.0, 100.0),           # speed only: bottom-left corner
            result_row("Small", "quantization", 0.0, 10.0, 1.0),    # memory only: top corner
            result_row("Even", "composite", 0.5, 10 ** 0.5, 10.0),  # 0.5 on every axis: centre
            result_row("Worst", "compression", 0.0, 10.0, 100.0),   # 0 on every axis: centre, smallest
        ])
        table = TradeoffTriangle(results, flat="point").table.set_index("label")
        centre = (0.5, math.sqrt(3) / 6)
        expected = {"Flat": (1.0, 0.0), "Fast": (0.0, 0.0), "Small": (0.5, math.sqrt(3) / 2),
                    "Even": centre, "Worst": centre}
        for label, point in expected.items():
            np.testing.assert_allclose(table.loc[label, ["x", "y"]].astype(float), point, atol=1e-9)
        np.testing.assert_allclose(table.loc[["Flat", "Even", "Worst"], "average_score"], [1 / 3, 0.5, 0.0])

    def test_settings_that_cannot_fill_the_list_are_unfair(self):
        self.assertTrue(cannot_fill({"efSearch": 64}, "HNSW8", 60_000, 100))
        self.assertFalse(cannot_fill({"efSearch": 128}, "HNSW8", 60_000, 100))
        self.assertTrue(cannot_fill({"nprobe": 1}, "IVF1024,Flat", 60_000, 100))           # 59 items on average
        self.assertFalse(cannot_fill({"nprobe": 4}, "IVF1024,Flat", 60_000, 100))          # 234
        self.assertFalse(cannot_fill({"nprobe": 1}, "OPQ32_128,IVF512,PQ32", 60_000, 100))  # 117
        self.assertFalse(cannot_fill({"nprobe": 1}, "IVF1024,Flat", 60_000, 10))           # a top 10 is filled
        self.assertFalse(cannot_fill({"efSearch": 16}, "HNSW8", 60_000, None))             # mrr has no k

        results = self.make_sweep()
        unfair = TradeoffTriangle(results, unfair="hollow").table.set_index(["label", "setting_value"])["unfair"]
        self.assertTrue(unfair[("HNSW8", "16")])
        self.assertTrue(unfair[("HNSW8", "64")])
        self.assertFalse(unfair[("HNSW8", "256")])
        self.assertFalse(unfair[("IVF128,Flat", "16")])
        self.assertFalse(TradeoffTriangle(results, accuracy="mrr").table["unfair"].any())

    def test_unfair_settings_are_dropped_unless_kept_or_named(self):
        results = self.make_sweep()
        dropped = TradeoffTriangle(results)
        self.assertEqual(dropped.table.loc[dropped.table["label"] == "HNSW8", "setting_value"].tolist(), ["256"])
        self.assertEqual(len(dropped.dropped), 2)
        self.assertEqual(len(TradeoffTriangle(results, unfair="hollow").table), 4)
        kept = TradeoffTriangle(results, unfair="keep").table
        self.assertEqual(len(kept), 4)
        self.assertTrue(kept["unfair"].any())                                   # still marked, drawn as usual
        named = TradeoffTriangle(results, settings={"HNSW8": {"efSearch": 64}}).table
        self.assertEqual(named["setting_value"].tolist(), ["64"])               # a named setting is never dropped
        self.assertTrue(named["unfair"].iloc[0])
        only_unfair = results[~results["search_params"].str.contains("256")]
        with self.assertRaises(ValueError):
            TradeoffTriangle(only_unfair, labels=["HNSW8"])                     # nothing of HNSW8 would be left

    def test_settings_are_in_increasing_order_within_each_index(self):
        table = TradeoffTriangle(self.make_sweep(), unfair="hollow", flat="point").table
        self.assertEqual(table["label"].iloc[0], "Flat")
        hnsw = table[table["label"] == "HNSW8"]
        self.assertEqual(hnsw["setting_value"].tolist(), ["16", "64", "256"])   # numeric order, not text order
        self.assertEqual(hnsw["setting_name"].iloc[0], "efSearch")

    def test_a_row_is_beaten_only_by_one_at_least_as_good_everywhere(self):
        results = pd.DataFrame([
            result_row("Good", "graph", 0.9, 1.0, 100.0),
            result_row("Worse", "graph", 0.8, 2.0, 100.0),          # less recall and slower than Good
            result_row("Trade", "quantization", 0.5, 0.1, 100.0),   # faster than Good, but less recall
        ])
        beaten_rows = TradeoffTriangle(results).table.set_index("label")["beaten"]
        self.assertTrue(beaten_rows["Worse"])
        self.assertFalse(beaten_rows["Good"])
        self.assertFalse(beaten_rows["Trade"])

    def test_the_frontier_is_the_rows_no_other_beats(self):
        scores = pd.DataFrame({"accuracy": [1.0, 0.8, 0.5, 0.4], "speed": [0.0, 0.5, 1.0, 0.9]})
        self.assertEqual(beaten(scores).tolist(), [False, False, False, True])   # the last is behind the third

    def test_small_differences_count_as_ties(self):
        results = pd.DataFrame([
            result_row("Small", "quantization", 0.5, 10.0, 1.0),
            result_row("A", "quantization", 0.9, 1.0, 1000.0),
            result_row("B", "graph", 0.95, 1.0, 1010.0),            # more recall than A, 1% more memory
        ])
        beaten_rows = TradeoffTriangle(results).table.set_index("label")["beaten"]
        self.assertTrue(beaten_rows["A"])                           # the 10 MB is a tie, so B beats A
        strict = TradeoffTriangle(results, tie=0.0).table.set_index("label")["beaten"]
        self.assertFalse(strict["A"])                               # with no tie, A's smaller size saves it

    def test_flat_is_never_beaten(self):
        results = pd.DataFrame([
            result_row("Flat", "flat", 1.0, 10.0, 100.0),
            result_row("Near", "graph", 0.999, 1.0, 100.0),         # recall within a tie of Flat's, and faster
            result_row("Low", "quantization", 0.5, 0.1, 100.0),
        ])
        self.assertFalse(TradeoffTriangle(results, flat="point").table.set_index("label").loc["Flat", "beaten"])

    def test_settings_keep_one_point_per_named_index(self):
        results = self.make_sweep()
        table = TradeoffTriangle(results, settings={"HNSW8": {"efSearch": 256}}, flat="point").table
        self.assertEqual(table["label"].tolist(), ["Flat", "HNSW8"])       # the named index, plus Flat
        self.assertEqual(table["setting_value"].tolist(), ["", "256"])
        table = TradeoffTriangle(results, labels=["IVF128,Flat"], settings={"HNSW8": {"efSearch": 256}}).table
        self.assertEqual(sorted(table["label"]), ["HNSW8", "IVF128,Flat"])
        with self.assertRaises(ValueError):
            TradeoffTriangle(results, settings={"HNSW8": {"efSearch": 128}})   # a setting that was never run

    def test_points_take_the_fastest_setting_close_to_the_best(self):
        results = pd.DataFrame([
            result_row("HNSW8", "graph", 0.600, 0.1, 100.0, '{"efSearch": 16}'),    # unfair: never picked
            result_row("HNSW8", "graph", 0.985, 0.3, 100.0, '{"efSearch": 128}'),
            result_row("HNSW8", "graph", 0.990, 0.5, 100.0, '{"efSearch": 256}'),
            result_row("HNSW8", "graph", 0.991, 0.9, 100.0, '{"efSearch": 512}'),
        ])
        triangle = TradeoffTriangle(results, points=["HNSW8"])
        self.assertEqual(triangle.chosen, {"HNSW8": {"efSearch": 128}})     # within 0.01 of 0.991, and fastest
        self.assertEqual(triangle.table["choice"].tolist(), ["rule"])
        stricter = TradeoffTriangle(results, points=["HNSW8"], tolerance=0.003)
        self.assertEqual(stricter.chosen, {"HNSW8": {"efSearch": 256}})
        named = TradeoffTriangle(results, points=["HNSW8"], settings={"HNSW8": {"efSearch": 512}})
        self.assertEqual(named.chosen, {"HNSW8": {"efSearch": 512}})        # a setting named by hand wins
        self.assertEqual(named.table["choice"].tolist(), ["named"])
        again = TradeoffTriangle(results, settings=triangle.chosen)          # the choice carries to another figure
        self.assertEqual(again.chosen, triangle.chosen)

    def test_a_floor_at_chance_keeps_small_differences_small(self):
        results = pd.DataFrame([
            result_row("Flat", "flat", 1.0, 10.0, 100.0),           # label score 0.75
            result_row("A", "graph", 0.9, 1.0, 100.0),              # 0.70
            result_row("B", "quantization", 0.5, 0.1, 100.0),       # 0.50
        ])
        floored = TradeoffTriangle(results, accuracy="wu_palmer@100", accuracy_floor=0.25, flat="point")
        accuracy = floored.table.set_index("label")["accuracy_score"]
        np.testing.assert_allclose(accuracy[["Flat", "A", "B"]], [1.0, 0.9, 0.5])
        self.assertEqual(floored.ranges["accuracy"], (0.25, 0.75))      # chance, then best
        stretched = TradeoffTriangle(results, accuracy="wu_palmer@100", flat="point")
        accuracy = stretched.table.set_index("label")["accuracy_score"]
        np.testing.assert_allclose(accuracy[["Flat", "A", "B"]], [1.0, 0.8, 0.0])   # min-max: B becomes 0

    def test_rows_below_the_floor_score_zero_and_a_floor_above_every_row_fails(self):
        np.testing.assert_allclose(rescale_from_floor(pd.Series([0.2, 0.5, 0.75]), 0.25), [0.0, 0.5, 1.0])
        with self.assertRaises(ValueError):
            rescale_from_floor(pd.Series([0.2, 0.3]), 0.3)

    def test_short_names_fold_the_rotation_into_the_code(self):
        self.assertEqual(short_name("OPQ32_128,IVF1024,PQ32"), "IVF1024,OPQ32")
        self.assertEqual(short_name("OPQ32_128,PQ32"), "OPQ32")
        self.assertEqual(short_name("OPQ128_512,HNSW64_PQ128"), "HNSW64_OPQ128")
        self.assertEqual(short_name("OPQ32_128,IVF1024_HNSW32,PQ32"), "IVF1024_HNSW32,OPQ32")
        self.assertEqual(short_name("OPQ64_512,IVF512,PQ64+64"), "IVF512,OPQ64+64")
        self.assertEqual(short_name("HNSW16"), "HNSW16")
        self.assertEqual(short_name("PCA64,Flat"), "PCA64,Flat")

    def test_indexes_of_one_family_get_their_own_colour_and_marker(self):
        results = pd.DataFrame([result_row(f"IVF{lists},PQ8", "composite", 0.5 + lists / 2000, lists / 640, 5.0,
                                           '{"nprobe": 16}') for lists in (64, 128, 256, 512)])
        triangle = TradeoffTriangle(results)
        view = IndexView(triangle, TradeoffOptions())                    # five or fewer indexes: by index
        styles = [view.style(rows) for rows in view.indexes]
        self.assertEqual(len({colour for colour, _ in styles}), 4)
        self.assertEqual(len({marker for _, marker in styles}), 4)
        by_family = IndexView(triangle, TradeoffOptions(colour_by="family"))
        self.assertEqual({by_family.style(rows) for rows in by_family.indexes}, {FAMILY_STYLES["composite"]})

    def test_the_memory_panel_shows_each_index_once(self):
        view = IndexView(TradeoffTriangle(self.make_sweep(), unfair="hollow"), TradeoffOptions())
        memory = view.panel_rows("memory")
        self.assertEqual(memory["label"].tolist(), ["HNSW8", "IVF128,Flat"])
        self.assertEqual(memory.set_index("label").loc["HNSW8", "setting_value"], "256")   # most accurate, not hollow

    def test_the_legend_lists_only_what_is_drawn(self):
        matplotlib.use("Agg")   # draw off screen
        figure = plot_tradeoff_scatter(TradeoffTriangle(self.make_sweep()))
        entries = [text.get_text() for text in figure.legends[0].get_texts()]
        self.assertFalse(any(entry.startswith(("hollow", "Flat")) for entry in entries))
        self.assertIn("not drawn: 2 settings that cannot fill the top 100", entries)
        self.assertIn("HNSW8, efSearch 256", entries)
        self.assertIn("faint: beaten by another index on all three scores", entries)   # HNSW8 beats IVF128,Flat
        plt.close(figure)
        figure = plot_tradeoff_scatter(TradeoffTriangle(self.make_sweep(), unfair="hollow", flat="line"))
        entries = [text.get_text() for text in figure.legends[0].get_texts()]
        self.assertIn("hollow: the setting cannot fill the top 100", entries)
        self.assertIn("Flat (exact)", entries)
        plt.close(figure)

    def test_figures_draw_with_every_option_and_no_text_overlaps(self):
        matplotlib.use("Agg")   # draw off screen
        sweep = self.make_sweep()
        figures = [
            plot_tradeoff_triangle(TradeoffTriangle(sweep, flat="point")),
            plot_tradeoff_triangle(TradeoffTriangle(sweep, unfair="hollow", flat="line"), names="numbered",
                                   frontier=True, colour_by="family"),
            plot_tradeoff_scatter(TradeoffTriangle(sweep)),
            plot_tradeoff_scatter(TradeoffTriangle(sweep, unfair="hollow", flat="line"), names="numbered",
                                  colour_by="family", frontier=True, legend="right"),
            plot_tradeoff_scatter(TradeoffTriangle(sweep, flat="point"), names="legend", panels="speed",
                                  accuracy_scale="logit"),
            plot_tradeoff_scatter(TradeoffTriangle(sweep, unfair="hollow"), names="none", ylim=(0.9, 1.0),
                                  xlim={"speed": (0.15, 2.0)}, x_scale="log"),
            plot_tradeoff_scatter(TradeoffTriangle(sweep, accuracy="wu_palmer@100", accuracy_floor=0.25, flat="line"),
                                  highlight=["HNSW8"], fade_beaten=True, legend="none"),
        ]
        self.assertEqual([len(figure.axes) for figure in figures], [1, 1, 2, 2, 1, 2, 2])
        for figure in figures:
            self.assert_no_overlaps(figure)
            plt.close(figure)

        labelled = TradeoffTriangle(sweep, accuracy="wu_palmer@100", accuracy_floor=0.25, flat="point")
        figure = plot_tradeoff_triangle(labelled)
        corner_names = [text.get_text() for text in figure.axes[0].texts]
        self.assertIn("High label similarity", corner_names)       # the corner follows the measure
        plt.close(figure)

        figure, table = plot_tradeoff_scatter(TradeoffTriangle(sweep), names="numbered", return_table=True)
        self.assertEqual(table.set_index("label").loc["HNSW8", "name"], "HNSW8")
        self.assertEqual(sorted(table["number"].dropna().astype(int)), [1, 2])
        plt.close(figure)

    def test_triangle_markers_run_from_the_lowest_average_shown_to_the_highest(self):
        matplotlib.use("Agg")   # draw off screen
        triangle = TradeoffTriangle(self.make_results(), flat="point")   # averages: Flat 1/3, A 1/2, B 2/3

        def drawn_areas(figure):
            return sorted(area for points in figure.axes[0].collections for area in points.get_sizes())

        figure = plot_tradeoff_triangle(triangle)
        middle = (SMALLEST_MARKER + LARGEST_MARKER) / 2
        np.testing.assert_allclose(drawn_areas(figure), [SMALLEST_MARKER, middle, LARGEST_MARKER])
        entries = [text.get_text() for text in figure.axes[0].get_legend().get_texts()]
        self.assertIn("average score 0.33 (lowest shown)", entries)
        self.assertIn("average score 0.67 (highest shown)", entries)
        plt.close(figure)

        figure = plot_tradeoff_triangle(triangle, marker_sizes="absolute")   # 0 to 1, as before
        span = LARGEST_MARKER - SMALLEST_MARKER
        np.testing.assert_allclose(drawn_areas(figure),
                                   [SMALLEST_MARKER + span * average for average in (1 / 3, 0.5, 2 / 3)])
        entries = [text.get_text() for text in figure.axes[0].get_legend().get_texts()]
        self.assertIn("average score 0.25", entries)
        plt.close(figure)

        self.assertEqual(MarkerScale(0.4, 0.4, relative=True).area(0.4), middle)   # all equal: the middle size

    def test_derived_columns_are_added_and_left_blank_when_unknown(self):
        rows = pd.DataFrame([
            result_row("Flat", "flat", 1.0, 10.0, 100.0),
            result_row("OPQ32_128,IVF1024,PQ32", "composite", 0.8, 0.5, 5.0, '{"nprobe": 16}'),
            result_row("OPQ32_128,IVF128,PQ32,RFlat", "composite", 0.99, 1.0, 105.0, '{"k_factor_rf": 4, "nprobe": 16}'),
            result_row("KDTree (PCA8)", "tree", 0.5, 2.0, 1.0),
            result_row("Mystery64", "hash", 0.6, 1.0, 1.0),
        ])
        derived = add_derived_columns(rows).set_index("label")
        np.testing.assert_allclose(derived["speed_up"], [1.0, 20.0, 10.0, 5.0, 10.0])  # Flat's 10 ms from its row
        np.testing.assert_allclose(derived["misses_per_1000"], [0.0, 200.0, 10.0, 500.0, 400.0], atol=1e-9)
        np.testing.assert_allclose(derived["stored_bytes"].iloc[:4], [256.0, 32.0, 32.0 + 256.0, 512.0])   # d = 64
        self.assertTrue(math.isnan(derived.loc["Mystery64", "stored_bytes"]))           # not understood: blank
        self.assertAlmostEqual(derived.loc["OPQ32_128,IVF1024,PQ32", "share_scanned"], 16 / 1024)
        self.assertTrue(math.isnan(derived.loc["Flat", "share_scanned"]))               # IVF indexes only
        self.assertEqual(derived.loc["OPQ32_128,IVF128,PQ32,RFlat", "candidates_rescored"], 101 * 4)
        self.assertTrue(math.isnan(derived.loc["Flat", "candidates_rescored"]))         # no re-rank
        np.testing.assert_allclose(derived["build_seconds"], [1.5] * 5)
        by_mrr = add_derived_columns(rows, accuracy="mrr")                              # the accuracy column in use
        np.testing.assert_allclose(by_mrr["misses_per_1000"], derived["misses_per_1000"], atol=1e-9)
        no_flat = rows[rows["family"] != "flat"]
        self.assertTrue(add_derived_columns(no_flat)["speed_up"].isna().all())          # no Flat time: blank
        np.testing.assert_allclose(add_derived_columns(no_flat, flat_time=20.0)["speed_up"], [40.0, 20.0, 10.0, 20.0])
        bare = add_derived_columns(pd.DataFrame({"label": ["x"]}))                      # nothing to derive from
        self.assertTrue(bare[list(DERIVED_COLUMNS)].isna().all().all())

    def test_stored_bytes_count_the_stored_vector_or_code_only(self):
        full = 4 * 4054
        expected = {"Flat": full, "IVF1024,Flat": full, "HNSW16": full, "PCA64,Flat": 256, "PCA64,HNSW16": 256,
                    "OPQ32_128,PQ32": 32, "OPQ32_128,IVF1024_HNSW32,PQ32": 32, "OPQ128_512,HNSW64_PQ128": 128,
                    "PQ32x4": 16, "PQ7x5": 5,                                   # ceil(m x b / 8)
                    "OPQ64_512,IVF512,PQ64+64": 128, "LSH256r": 32, "OPQ32_128,IVF128,PQ32,RFlat": 32 + full}
        for factory, size in expected.items():
            self.assertEqual(stored_bytes(factory, 4054), size, factory)
        self.assertEqual(stored_bytes("", 8, family="tree"), 64)               # KD-tree: 8 bytes per dimension
        for factory in ("KDTree (PCA8)", "IVF1024,Mystery", "", None):
            self.assertTrue(math.isnan(stored_bytes(factory, 4054)), factory)

    def test_flat_time_comes_from_the_flat_row_or_the_caller(self):
        results = self.make_results()
        self.assertEqual(TradeoffTriangle(results).flat_time(), 10.0)        # though Flat is not shown
        no_flat = results[results["family"] != "flat"]
        self.assertEqual(TradeoffTriangle(no_flat).flat_time(25.0), 25.0)
        with self.assertRaises(ValueError):
            TradeoffTriangle(no_flat).flat_time()

    def test_values_within_the_tolerance_share_a_rank(self):
        values = pd.Series([0.750, 0.748, 0.740, np.nan, 0.746])
        np.testing.assert_allclose(tied_ranks(values, higher=True), [1, 2, 4, np.nan, 3])
        np.testing.assert_allclose(tied_ranks(values, higher=True, tolerance=0.005), [1, 1, 4, np.nan, 1])
        np.testing.assert_allclose(tied_ranks(pd.Series([3.0, 1.0, 2.0]), higher=False), [3, 1, 2])
        self.assertTrue(higher_is_better("recall@100"))
        self.assertFalse(higher_is_better("build_seconds"))
        self.assertTrue(higher_is_better("my_score", better={"my_score": True}))
        with self.assertRaises(ValueError):
            higher_is_better("my_score")                                    # unknown: say which way is better

    def test_bar_and_rank_charts_need_one_setting_per_index(self):
        with self.assertRaises(ValueError):
            TradeoffTriangle(self.make_sweep(), unfair="hollow").per_index()     # HNSW8 at three settings
        rows = TradeoffTriangle(self.make_sweep(), points=["HNSW8", "IVF128,Flat"]).per_index()
        self.assertEqual(rows["label"].tolist(), ["HNSW8", "IVF128,Flat"])
        self.assertIn("build_seconds", rows.columns)

    def test_speed_up_puts_flat_at_one_as_a_line(self):
        matplotlib.use("Agg")   # draw off screen
        sweep = self.make_sweep()
        figure = plot_tradeoff_scatter(TradeoffTriangle(sweep, unfair="hollow"), speed_axis="speed-up")
        self.assertEqual(figure.axes[0].get_xscale(), "log")
        self.assertIn("times faster than Flat", figure.axes[0].get_xlabel())
        self.assert_no_overlaps(figure)
        plt.close(figure)

        points = TradeoffTriangle(sweep, points=["HNSW8", "IVF128,Flat"], flat="point")
        figure = plot_tradeoff_scatter(points, speed_axis="speed-up", panels="speed")
        drawn_at = sorted(float(offset[0]) for collection in figure.axes[0].collections
                          for offset in collection.get_offsets())
        np.testing.assert_allclose(drawn_at, [10.0, 20.0])                 # 10 ms / 1 ms and / 0.5 ms; no Flat at 1
        plt.close(figure)

        no_flat = sweep[sweep["family"] != "flat"]
        with self.assertRaises(ValueError):
            plot_tradeoff_scatter(TradeoffTriangle(no_flat), speed_axis="speed-up")
        plt.close(plot_tradeoff_scatter(TradeoffTriangle(no_flat), speed_axis="speed-up", flat_time=10.0))

    @staticmethod
    def make_bar_results():
        """Flat; HNSW8 with one setting that cannot fill the top 100; IVF128,Flat at two settings; a small PQ index."""
        return pd.DataFrame([
            result_row("Flat", "flat", 1.0, 10.0, 100.0),
            result_row("HNSW8", "graph", 0.60, 0.1, 100.0, '{"efSearch": 16}', train=0.0),
            result_row("HNSW8", "graph", 0.99, 0.5, 100.0, '{"efSearch": 256}', train=0.0),
            result_row("IVF128,Flat", "quantization", 0.95, 0.4, 100.0, '{"nprobe": 4}', train=2.0),
            result_row("IVF128,Flat", "quantization", 0.98, 1.0, 100.0, '{"nprobe": 16}', train=2.0),
            result_row("OPQ8_64,PQ8", "quantization", 0.70, 0.2, 2.0, train=40.0),
        ])

    @staticmethod
    def bar_rows(figure, first_line=True):
        labels = [text.get_text() for text in figure.axes[0].get_yticklabels()]
        return [label.split("\n")[0] for label in labels] if first_line else labels

    def test_bars_take_a_set_or_columns_with_bars_only_on_axes_from_zero(self):
        matplotlib.use("Agg")   # draw off screen
        results = self.make_bar_results()
        figure, table = plot_tradeoff_bars(results, measures="overview", flat="line", chance=0.271, return_table=True)
        self.assertEqual(self.bar_rows(figure), ["OPQ8", "HNSW8", "IVF128,Flat"])     # smallest index first
        self.assertEqual(len(figure.axes), 5)
        recall, lookup = figure.axes[0], figure.axes[1]
        self.assertEqual((len(recall.patches), len(recall.collections)), (3, 0))       # bars: linear from 0
        self.assertEqual(lookup.get_xscale(), "log")
        self.assertEqual((len(lookup.patches), len(lookup.collections)), (0, 3))       # dots: log axis
        self.assertEqual(table.set_index("label").loc["IVF128,Flat", "build_seconds"], 2.5)
        self.assert_no_overlaps(figure)
        plt.close(figure)

        figure = plot_tradeoff_bars(results, measures=["train_seconds", "recall@100"])  # a plain list of columns
        self.assertIn("0", [text.get_text() for text in figure.axes[0].texts])         # HNSW8's 0 s, at the edge
        plt.close(figure)
        figure = plot_tradeoff_bars(results, measures="overview", sort_by="recall@100", by_family=True,
                                    scales={"wu_palmer@100": "fitted"})
        self.assertEqual(self.bar_rows(figure), ["HNSW8", "IVF128,Flat", "OPQ8"])      # graph first: best recall
        self.assertEqual(len(figure.axes[4].patches), 0)                              # not from 0, so dots
        plt.close(figure)

    def test_bars_by_setting_group_each_index_and_name_the_setting(self):
        matplotlib.use("Agg")   # draw off screen
        figure, table = plot_tradeoff_bars(self.make_bar_results(), measures="near_exact", return_table=True)
        self.assertEqual(self.bar_rows(figure, first_line=False),                     # efSearch 16 is dropped
                         ["HNSW8\nefSearch 256", "IVF128,Flat\nnprobe 4", "nprobe 16", "OPQ8"])
        self.assertAlmostEqual(table.set_index("search_params").loc['{"nprobe": 16}', "speed_up"], 10.0)
        plt.close(figure)
        triangle = TradeoffTriangle(self.make_bar_results(), points=["HNSW8", "OPQ8_64,PQ8"])
        figure = plot_tradeoff_bars(triangle, measures=["recall@100"])                # a triangle, used as it is
        self.assertEqual(self.bar_rows(figure), ["HNSW8", "OPQ8"])
        plt.close(figure)

    def test_bars_skip_indexes_with_no_rows_quietly(self):
        matplotlib.use("Agg")   # draw off screen
        results = self.make_bar_results()
        self.assertIsNone(plot_tradeoff_bars(results, ["KDTree (PCA8)"], measures="tree"))
        figure = plot_tradeoff_bars(results, ["HNSW8", "KDTree (PCA8)"], measures="tree")
        self.assertEqual(self.bar_rows(figure), ["HNSW8"])
        plt.close(figure)

    def test_operating_points_take_the_fastest_setting_that_reaches_each_target(self):
        results = pd.DataFrame([
            result_row("Flat", "flat", 1.0, 10.0, 100.0),
            result_row("HNSW8", "graph", 0.95, 0.1, 100.0, '{"efSearch": 16}'),     # reaches 0.9, cannot fill the list
            result_row("HNSW8", "graph", 0.92, 0.3, 100.0, '{"efSearch": 128}'),
            result_row("HNSW8", "graph", 0.995, 0.9, 100.0, '{"efSearch": 512}'),
            result_row("OPQ8_64,PQ8", "quantization", 0.70, 0.2, 2.0),
        ])
        table = operating_points(results)
        hnsw = table[table["label"] == "HNSW8"].set_index("target")
        self.assertEqual(hnsw.loc[0.90, "setting"], "efSearch 128")       # not the dropped, faster efSearch 16
        self.assertEqual(hnsw.loc[0.80, "setting"], "efSearch 128")
        self.assertEqual(hnsw.loc[0.99, "setting"], "efSearch 512")
        self.assertAlmostEqual(hnsw.loc[0.99, "speed_up"], 10.0 / 0.9)
        pq = table[table["label"] == "OPQ8_64,PQ8"]
        self.assertEqual(len(pq), 3)                                       # kept, though no target is reached
        self.assertTrue(pq["recall@100"].isna().all() and pq["setting"].isna().all())
        self.assertEqual(pq["name"].iloc[0], "OPQ8")
        wide = operating_points(results, wide=True)
        self.assertEqual(len(wide), 2)                                     # one row per index
        self.assertEqual(wide.loc[("HNSW8", "HNSW8"), (0.99, "setting")], "efSearch 512")

    def test_the_summary_uses_the_settings_the_figures_choose(self):
        results = self.make_bar_results()
        table = summary_table(results)
        chosen = TradeoffTriangle(results, points=["HNSW8", "IVF128,Flat", "OPQ8_64,PQ8"]).chosen
        self.assertEqual(dict(zip(table["label"], table["setting"])),
                         {label: setting_text(settings) for label, settings in chosen.items()})
        self.assertEqual(table["label"].tolist(), ["HNSW8", "OPQ8_64,PQ8", "IVF128,Flat"])   # family, then size
        self.assertTrue(set(DERIVED_COLUMNS) <= set(table.columns))
        self.assertTrue(table["recall@1"].isna().all())                    # not in the test rows: blank
        override = summary_table(results, settings={"IVF128,Flat": {"nprobe": 4}})
        self.assertEqual(override.set_index("label").loc["IVF128,Flat", "choice"], "named")

    def test_rank_chart_names_each_index_at_both_ends(self):
        matplotlib.use("Agg")   # draw off screen
        triangle = TradeoffTriangle(self.make_sweep(), points=["HNSW8", "IVF128,Flat"])
        figure, table = plot_tradeoff_ranks(triangle, measures=["recall@100", "latency_ms_median", "memory_mb"],
                                            highlight=["HNSW8"], return_table=True)
        texts = [text.get_text() for text in figure.axes[0].texts]
        self.assertIn("HNSW8  1", texts)                    # left end: the best recall
        self.assertIn("=1  HNSW8", texts)                   # right end: equal sizes share rank 1
        self.assertTrue(any("Ranks hide the size of the gaps" in text for text in texts))
        np.testing.assert_allclose(table.set_index("label")["rank latency_ms_median"], [1.0, 2.0])
        plt.close(figure)
        plt.close(plot_tradeoff_ranks(triangle))            # the five default measures
        with self.assertRaises(ValueError):
            plot_tradeoff_ranks(triangle, highlight=["not shown"])


if __name__ == "__main__":
    unittest.main()
