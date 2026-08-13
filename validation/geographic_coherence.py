"""Geographic coherence validation for GeoPersona.

Tests two properties that Census-conditioned sampling should exhibit:

1. WITHIN-GROUP COHERENCE: Personas generated for the same block group
   should share demographically appropriate characteristics.  Measured by
   low within-group entropy on geo-conditioned dimensions.

2. BETWEEN-GROUP DIFFERENTIATION: Personas from demographically *different*
   block groups should differ on geo-conditioned dimensions.  Measured by
   high Cramer's V (association between block-group label and dimension
   value) and high between-group total-variation distance.

The uniform baseline should fail both tests: all block groups look
identical because every dimension is sampled from the same uniform
distribution, yielding near-zero Cramer's V and identical within-group
entropy regardless of geography.

All computations use only Python standard library.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple


# -----------------------------------------------------------------------
# Statistical helpers
# -----------------------------------------------------------------------

def _shannon_entropy(dist: Dict[str, float]) -> float:
    """Shannon entropy H(X) in nats."""
    h = 0.0
    for p in dist.values():
        if p > 0:
            h -= p * math.log(p)
    return h


def _max_entropy(n_categories: int) -> float:
    """Maximum possible entropy for n categories (uniform)."""
    if n_categories <= 1:
        return 0.0
    return math.log(n_categories)


def _empirical_dist(values: List[str]) -> Dict[str, float]:
    """Compute empirical distribution from a list of values."""
    if not values:
        return {}
    counts = Counter(values)
    total = len(values)
    return {k: v / total for k, v in counts.items()}


def _total_variation(p: Dict[str, float], q: Dict[str, float]) -> float:
    """Total variation distance TV(P, Q) = 0.5 * sum |P(x) - Q(x)|."""
    all_keys = set(p.keys()) | set(q.keys())
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in all_keys)


def cramers_v(
    groups: Dict[str, List[str]],
) -> float:
    """Compute Cramer's V for the association between group labels and
    categorical values.

    Parameters
    ----------
    groups : dict
        Mapping of group_label -> list of categorical values observed
        in that group (one value per persona).

    Returns
    -------
    float
        Cramer's V in [0, 1].  0 = no association (uniform baseline
        expected), 1 = perfect association.
    """
    # Build contingency table.
    group_labels = list(groups.keys())
    all_values: set = set()
    for vals in groups.values():
        all_values.update(vals)
    value_labels = sorted(all_values)

    if len(group_labels) < 2 or len(value_labels) < 2:
        return 0.0

    # Count matrix: rows = groups, cols = values.
    row_counts: Dict[str, Dict[str, int]] = {}
    for g_label, vals in groups.items():
        row_counts[g_label] = Counter(vals)

    n_total = sum(len(v) for v in groups.values())
    if n_total == 0:
        return 0.0

    # Row and column totals.
    row_totals = {g: sum(row_counts[g].values()) for g in group_labels}
    col_totals: Dict[str, int] = {}
    for v in value_labels:
        col_totals[v] = sum(row_counts[g].get(v, 0) for g in group_labels)

    # Chi-squared statistic.
    chi2 = 0.0
    for g in group_labels:
        for v in value_labels:
            observed = row_counts[g].get(v, 0)
            expected = (row_totals[g] * col_totals[v]) / n_total
            if expected > 0:
                chi2 += (observed - expected) ** 2 / expected

    r = len(group_labels)
    c = len(value_labels)
    min_dim = min(r - 1, c - 1)
    if min_dim <= 0:
        return 0.0

    v = math.sqrt(chi2 / (n_total * min_dim))
    return min(v, 1.0)  # Clamp numerical noise.


# -----------------------------------------------------------------------
# Core coherence test
# -----------------------------------------------------------------------

class GeographicCoherenceTest:
    """Evaluate geographic coherence of generated personas.

    Parameters
    ----------
    block_group_ids : list[str]
        Human-readable labels for the block groups being compared.
    dimensions : list[str]
        Dimension IDs to evaluate coherence on.
    """

    def __init__(
        self,
        block_group_ids: List[str],
        dimensions: List[str],
    ) -> None:
        self._bg_ids = block_group_ids
        self._dims = dimensions

    def evaluate(
        self,
        geo_personas_by_bg: Dict[str, List[Dict[str, str]]],
        uniform_personas_by_bg: Dict[str, List[Dict[str, str]]],
    ) -> Dict[str, Any]:
        """Run coherence evaluation.

        Parameters
        ----------
        geo_personas_by_bg : dict
            block_group_id -> list of personas from GeoPersona sampler.
        uniform_personas_by_bg : dict
            block_group_id -> list of personas from uniform sampler.

        Returns
        -------
        dict with per-dimension and summary results.
        """
        per_dim_results = []

        for dim_id in self._dims:
            result = self._evaluate_dimension(
                dim_id, geo_personas_by_bg, uniform_personas_by_bg
            )
            if result is not None:
                per_dim_results.append(result)

        summary = self._compute_summary(per_dim_results)

        return {
            "per_dimension": per_dim_results,
            "summary": summary,
            "block_groups": self._bg_ids,
            "n_dimensions": len(per_dim_results),
        }

    def _evaluate_dimension(
        self,
        dim_id: str,
        geo_by_bg: Dict[str, List[Dict[str, str]]],
        uni_by_bg: Dict[str, List[Dict[str, str]]],
    ) -> Optional[Dict[str, Any]]:
        """Evaluate one dimension across all block groups."""

        # Extract value lists per block group.
        geo_groups: Dict[str, List[str]] = {}
        uni_groups: Dict[str, List[str]] = {}

        for bg_id in self._bg_ids:
            geo_vals = [
                p[dim_id] for p in geo_by_bg.get(bg_id, [])
                if dim_id in p
            ]
            uni_vals = [
                p[dim_id] for p in uni_by_bg.get(bg_id, [])
                if dim_id in p
            ]
            if geo_vals:
                geo_groups[bg_id] = geo_vals
            if uni_vals:
                uni_groups[bg_id] = uni_vals

        if len(geo_groups) < 2:
            return None

        # -- Cramer's V (association between block group and dimension) --
        geo_cramers = cramers_v(geo_groups)
        uni_cramers = cramers_v(uni_groups) if len(uni_groups) >= 2 else 0.0

        # -- Within-group entropy --
        geo_entropies = []
        uni_entropies = []
        for bg_id in self._bg_ids:
            if bg_id in geo_groups:
                dist = _empirical_dist(geo_groups[bg_id])
                geo_entropies.append(_shannon_entropy(dist))
            if bg_id in uni_groups:
                dist = _empirical_dist(uni_groups[bg_id])
                uni_entropies.append(_shannon_entropy(dist))

        # Collect all unique values to compute max entropy.
        all_vals = set()
        for vals in geo_groups.values():
            all_vals.update(vals)
        for vals in uni_groups.values():
            all_vals.update(vals)
        max_ent = _max_entropy(len(all_vals)) if all_vals else 1.0

        geo_mean_ent = (sum(geo_entropies) / len(geo_entropies)
                        if geo_entropies else 0.0)
        uni_mean_ent = (sum(uni_entropies) / len(uni_entropies)
                        if uni_entropies else 0.0)

        # Normalized entropy (0 = perfectly concentrated, 1 = uniform).
        geo_norm_ent = geo_mean_ent / max_ent if max_ent > 0 else 0.0
        uni_norm_ent = uni_mean_ent / max_ent if max_ent > 0 else 0.0

        # -- Between-group TV distance (mean pairwise) --
        geo_between_tv = self._mean_pairwise_tv(geo_groups)
        uni_between_tv = self._mean_pairwise_tv(uni_groups)

        return {
            "dimension": dim_id,
            "n_categories": len(all_vals),
            "unitedsimulation": {
                "cramers_v": geo_cramers,
                "mean_within_entropy": geo_mean_ent,
                "normalized_entropy": geo_norm_ent,
                "mean_between_tv": geo_between_tv,
            },
            "uniform": {
                "cramers_v": uni_cramers,
                "mean_within_entropy": uni_mean_ent,
                "normalized_entropy": uni_norm_ent,
                "mean_between_tv": uni_between_tv,
            },
        }

    def _mean_pairwise_tv(
        self, groups: Dict[str, List[str]]
    ) -> float:
        """Mean pairwise total variation distance between group distributions."""
        bg_ids = list(groups.keys())
        if len(bg_ids) < 2:
            return 0.0

        dists = {bg: _empirical_dist(groups[bg]) for bg in bg_ids}

        tv_sum = 0.0
        n_pairs = 0
        for i in range(len(bg_ids)):
            for j in range(i + 1, len(bg_ids)):
                tv_sum += _total_variation(dists[bg_ids[i]], dists[bg_ids[j]])
                n_pairs += 1

        return tv_sum / n_pairs if n_pairs > 0 else 0.0

    def _compute_summary(
        self, per_dim: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Aggregate coherence statistics."""
        if not per_dim:
            return {}

        def _mean(xs):
            return sum(xs) / len(xs) if xs else 0.0

        geo_vs = [r["unitedsimulation"]["cramers_v"] for r in per_dim]
        uni_vs = [r["uniform"]["cramers_v"] for r in per_dim]
        geo_tvs = [r["unitedsimulation"]["mean_between_tv"] for r in per_dim]
        uni_tvs = [r["uniform"]["mean_between_tv"] for r in per_dim]
        geo_ents = [r["unitedsimulation"]["normalized_entropy"] for r in per_dim]
        uni_ents = [r["uniform"]["normalized_entropy"] for r in per_dim]

        return {
            "n_dimensions": len(per_dim),
            "unitedsimulation": {
                "mean_cramers_v": _mean(geo_vs),
                "max_cramers_v": max(geo_vs) if geo_vs else 0.0,
                "min_cramers_v": min(geo_vs) if geo_vs else 0.0,
                "mean_between_tv": _mean(geo_tvs),
                "mean_normalized_entropy": _mean(geo_ents),
            },
            "uniform": {
                "mean_cramers_v": _mean(uni_vs),
                "max_cramers_v": max(uni_vs) if uni_vs else 0.0,
                "min_cramers_v": min(uni_vs) if uni_vs else 0.0,
                "mean_between_tv": _mean(uni_tvs),
                "mean_normalized_entropy": _mean(uni_ents),
            },
            "improvement": {
                "cramers_v_ratio": (
                    _mean(geo_vs) / max(_mean(uni_vs), 1e-12)
                ),
                "between_tv_ratio": (
                    _mean(geo_tvs) / max(_mean(uni_tvs), 1e-12)
                ),
            },
        }


def format_coherence_table(results: Dict[str, Any]) -> str:
    """Format coherence results as a plain-text table.

    Columns: Dimension | V(Geo) | V(Uni) | TV_btwn(Geo) | TV_btwn(Uni) |
             H_norm(Geo) | H_norm(Uni)
    """
    lines = []
    header = (
        f"{'Dimension':<28} "
        f"{'V(Geo)':>8} {'V(Uni)':>8} "
        f"{'TV_bw(Geo)':>10} {'TV_bw(Uni)':>10} "
        f"{'H_n(Geo)':>9} {'H_n(Uni)':>9}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    for r in results.get("per_dimension", []):
        g = r["unitedsimulation"]
        u = r["uniform"]
        line = (
            f"{r['dimension']:<28} "
            f"{g['cramers_v']:>8.4f} {u['cramers_v']:>8.4f} "
            f"{g['mean_between_tv']:>10.4f} {u['mean_between_tv']:>10.4f} "
            f"{g['normalized_entropy']:>9.4f} {u['normalized_entropy']:>9.4f}"
        )
        lines.append(line)

    s = results.get("summary", {})
    gs = s.get("unitedsimulation", {})
    us = s.get("uniform", {})
    lines.append("-" * len(header))
    summary_line = (
        f"{'MEAN':<28} "
        f"{gs.get('mean_cramers_v', 0):>8.4f} "
        f"{us.get('mean_cramers_v', 0):>8.4f} "
        f"{gs.get('mean_between_tv', 0):>10.4f} "
        f"{us.get('mean_between_tv', 0):>10.4f} "
        f"{gs.get('mean_normalized_entropy', 0):>9.4f} "
        f"{us.get('mean_normalized_entropy', 0):>9.4f}"
    )
    lines.append(summary_line)

    return "\n".join(lines)
