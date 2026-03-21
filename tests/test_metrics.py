import numpy as np

from firppc.metrics import rpps


def test_rpps_perfect():
    """When rare points are in their own cluster, RPPS should equal 1.0"""

    # 5 majority points (ground_truth=0), 5 rare points (ground_truth=1)
    labels = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    ground_truth = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    rare_group_ids = [1]
    assert rpps(labels, ground_truth, rare_group_ids) == 1.0


def test_rpps_zero():
    """When rare points are fully fragmented, RPPS approaches 0"""

    # 10 rare points spread across 10 different clusters => max overlap = 1
    labels = np.array(list(range(10)))  # unique cluster ids for all points
    ground_truth = np.array([0] * 0 + [1] * 10)  # all points are rare for this toy test
    rare_group_ids = [1]
    score = rpps(labels, ground_truth, rare_group_ids)
    assert score < 0.2


def test_rpps_partial():
    """50% of rare points preserved -> RPPS = 0.5"""

    # 10 points: 5 rare in cluster 7, 5 rare spread out into other clusters.
    labels = np.array([7, 7, 7, 7, 7, 0, 1, 2, 3, 4])
    ground_truth = np.array([1] * 10)
    rare_group_ids = [1]
    assert rpps(labels, ground_truth, rare_group_ids) == 0.5

