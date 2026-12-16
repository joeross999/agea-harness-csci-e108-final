"""Retrieval metrics.

Every function takes arrays with one row per query and returns one value per
query; the caller decides how to aggregate. All of them are covered in the
course: recall@k as defined in the similarity-search assignment (lesson 8),
and precision, average precision, discounted cumulative gain and reciprocal
rank from the retrieval-evaluation lesson (lesson 10).

Returned neighbour lists may contain -1 where an index found fewer results
than asked for. A -1 never counts as a hit.
"""
from __future__ import annotations

import numpy as np

# Cap on the size of the temporary comparison array in `hits`.
_MAX_COMPARISONS = 50_000_000


def hits(returned: np.ndarray, relevant: np.ndarray) -> np.ndarray:
    """Boolean array shaped like `returned`: is each returned id in that query's relevant list?"""
    out = np.zeros(returned.shape, dtype=bool)
    block = max(1, _MAX_COMPARISONS // (returned.shape[1] * relevant.shape[1]))
    for start in range(0, len(returned), block):
        stop = start + block
        matches = returned[start:stop, :, None] == relevant[start:stop, None, :]
        out[start:stop] = matches.any(axis=2)
    return out & (returned >= 0)


def recall_at_k(returned: np.ndarray, truth: np.ndarray, k: int) -> np.ndarray:
    """Share of the first k returned neighbours that are among the k true nearest."""
    return hits(returned[:, :k], truth[:, :k]).sum(axis=1) / k


def recall_within(returned: np.ndarray, truth: np.ndarray, k: int, r: int) -> np.ndarray:
    """Share of the k true nearest found anywhere in the first r returned (r >= k).

    Used to judge a candidate list before it is re-ranked.
    """
    return hits(truth[:, :k], returned[:, :r]).sum(axis=1) / k


def reciprocal_rank(returned: np.ndarray, target: np.ndarray) -> np.ndarray:
    """1 / position of `target` in each returned list, or 0 when it is absent."""
    found = returned == np.asarray(target)[:, None]
    position = found.argmax(axis=1) + 1
    return np.where(found.any(axis=1), 1.0 / position, 0.0)


def gains(similarity_rows: np.ndarray, returned: np.ndarray) -> np.ndarray:
    """True similarity of each returned id, read from each query's full similarity row.

    Negative similarities and missing results (-1) earn a gain of zero.
    """
    values = np.take_along_axis(similarity_rows, np.clip(returned, 0, None), axis=1)
    return np.where(returned >= 0, np.clip(values, 0.0, None), 0.0)


def dcg(gain: np.ndarray) -> np.ndarray:
    """Discounted cumulative gain: sum of gain_i / log2(i + 1) over positions i = 1, 2, ..."""
    discount = np.log2(np.arange(gain.shape[1]) + 2.0)
    return (gain / discount).sum(axis=1)


def ndcg_at_k(returned_gain: np.ndarray, ideal_gain: np.ndarray, k: int) -> np.ndarray:
    """DCG of the returned list divided by the DCG of the ideal list, both cut at k.

    `ideal_gain` must hold each query's gains in the best possible order.
    Queries whose ideal DCG is zero get NaN.
    """
    ideal = dcg(np.clip(ideal_gain[:, :k], 0.0, None))
    actual = dcg(returned_gain[:, :k])
    return np.divide(actual, ideal, out=np.full(len(ideal), np.nan), where=ideal > 0)


def average_precision(relevant: np.ndarray, n_relevant: np.ndarray) -> np.ndarray:
    """Average precision of a ranked list.

    `relevant` is boolean, one row per query, in rank order. `n_relevant` is
    the number of relevant items that exist for each query. The sum of
    precision at each relevant rank is divided by the most hits the list
    could hold, min(n_relevant, list length), so a perfect list scores 1.
    """
    ranks = np.arange(1, relevant.shape[1] + 1)
    precision_at_rank = np.cumsum(relevant, axis=1) / ranks
    total = (precision_at_rank * relevant).sum(axis=1)
    possible = np.minimum(np.asarray(n_relevant), relevant.shape[1])
    return np.divide(total, possible, out=np.full(len(total), np.nan), where=possible > 0)


def label_scores(neighbors: np.ndarray, query_labels: np.ndarray, labels: np.ndarray,
                 k: int) -> dict[str, np.ndarray]:
    """Precision and recall of the first k neighbours when "relevant" means "same label".

    `labels` holds one non-negative integer code per database row and
    `query_labels` one per query; code 0 means "no label at this level" and
    such queries get NaN.

    precision          hits / k. This is the "purity" of the proposal.
    recall             hits / number of other rows with the query's label.
    precision_capped   hits / min(k, number of other rows with the label), which
                       removes the ceiling that small structures put on precision.
    """
    top = neighbors[:, :k]
    same = (labels[np.clip(top, 0, None)] == query_labels[:, None]) & (top >= 0)
    found = same.sum(axis=1).astype(float)
    others = np.bincount(labels)[query_labels] - 1
    undefined = (query_labels == 0) | (others <= 0)
    safe_others = np.maximum(others, 1)

    scores = {
        "precision": found / k,
        "recall": found / safe_others,
        "precision_capped": found / np.minimum(k, safe_others),
    }
    for values in scores.values():
        values[undefined] = np.nan
    return scores
