"""
FI-RPPC (Financial-Impact-Aware Rare Pattern Preserving Clustering).

This package contains the pure-Python ML core used by the experiment runner and
the conference visualization.
"""

from .density import compute_kde_balltree, compute_ilds
from .weights import (
    compute_drw,
    compute_auto_drw,
    compute_composite_weight,
    apply_weight_cap,
)
from .alpha import select_alpha_spearman, select_alpha_silhouette
from .clustering import firppc
from .defense import mahalanobis_gate
from .metrics import rpps, compute_all_metrics
from .baselines import (
    run_kmeans,
    run_kmeanspp,
    run_dbscan,
    run_hdbscan,
    run_uniform_kmeans,
)

__all__ = [
    "compute_kde_balltree",
    "compute_ilds",
    "compute_drw",
    "compute_auto_drw",
    "compute_composite_weight",
    "apply_weight_cap",
    "select_alpha_spearman",
    "select_alpha_silhouette",
    "firppc",
    "mahalanobis_gate",
    "rpps",
    "compute_all_metrics",
    "run_kmeans",
    "run_kmeanspp",
    "run_dbscan",
    "run_hdbscan",
    "run_uniform_kmeans",
]

