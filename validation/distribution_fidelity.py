"""Distribution fidelity validation for GeoPersona.

Tests whether generated persona distributions match Census ground-truth
distributions, and quantifies the gap between GeoPersona's geographically-
conditioned sampling and MatrAIx's uniform baseline.

Metrics computed for each Census-conditioned dimension:
  - KL divergence (D_KL(Census || Empirical)) -- lower = better
  - Chi-squared goodness-of-fit p-value -- higher = better (p > 0.05 = match)
  - Total variation distance -- lower = better, in [0, 1]
  - Jensen-Shannon divergence -- lower = better, bounded [0, ln(2)]

All metrics are standard-library only (no numpy/scipy).
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple


# -----------------------------------------------------------------------
# Distribution metrics (standard library only)
# -----------------------------------------------------------------------

def kl_divergence(p: Dict[str, float], q: Dict[str, float],
                  epsilon: float = 1e-12) -> float:
    """Compute D_KL(P || Q) in nats.

    P is the reference (Census), Q is the approximation (empirical).
    Categories in P but absent from Q get probability *epsilon*.
    """
    divergence = 0.0
    for cat, p_val in p.items():
        if p_val <= 0.0:
            continue
        q_val = q.get(cat, 0.0) + epsilon
        divergence += p_val * math.log(p_val / q_val)
    return max(0.0, divergence)


def jensen_shannon_divergence(p: Dict[str, float], q: Dict[str, float],
                              epsilon: float = 1e-12) -> float:
    """Symmetric, bounded divergence: JSD(P, Q) = 0.5*KL(P||M) + 0.5*KL(Q||M)
    where M = 0.5*(P + Q).  Bounded in [0, ln(2)].
    """
    all_keys = set(p.keys()) | set(q.keys())
    m = {k: 0.5 * (p.get(k, 0.0) + q.get(k, 0.0)) for k in all_keys}
    return 0.5 * kl_divergence(p, m, epsilon) + 0.5 * kl_divergence(q, m, epsilon)


def total_variation_distance(p: Dict[str, float],
                             q: Dict[str, float]) -> float:
    """TV(P, Q) = 0.5 * sum_x |P(x) - Q(x)|.  In [0, 1]."""
    all_keys = set(p.keys()) | set(q.keys())
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in all_keys)


def chi_squared_gof(observed_counts: Dict[str, int],
                    expected_dist: Dict[str, float],
                    total_n: int) -> Tuple[float, float, int]:
    """Chi-squared goodness-of-fit test.

    Returns (chi2_statistic, p_value, degrees_of_freedom).
    The p-value uses the Wilson-Hilferty normal approximation.
    """
    all_keys = set(observed_counts.keys()) & set(expected_dist.keys())
    if not all_keys:
        return (0.0, 1.0, 0)

    chi2 = 0.0
    for key in all_keys:
        obs = observed_counts.get(key, 0)
        exp = expected_dist.get(key, 0.0) * total_n
        if exp > 0:
            chi2 += (obs - exp) ** 2 / exp

    df = max(len(all_keys) - 1, 1)
    p_value = _chi2_survival(chi2, df)
    return (chi2, p_value, df)


def _chi2_survival(x: float, df: int) -> float:
    """P(X > x) for X ~ chi-squared(df) via Wilson-Hilferty approximation."""
    if x <= 0.0:
        return 1.0
    if df <= 0:
        return 0.0
    k = float(df)
    z = ((x / k) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * k))) / math.sqrt(
        2.0 / (9.0 * k)
    )
    return _normal_survival(z)


def _normal_survival(z: float) -> float:
    """P(Z > z) for Z ~ N(0,1) via Abramowitz-Stegun (26.2.17)."""
    if z < -8.0:
        return 1.0
    if z > 8.0:
        return 0.0
    if z < 0:
        return 1.0 - _normal_survival(-z)
    b0 = 0.2316419
    b1, b2, b3, b4, b5 = (0.319381530, -0.356563782, 1.781477937,
                           -1.821255978, 1.330274429)
    t = 1.0 / (1.0 + b0 * z)
    phi = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    survival = phi * t * (b1 + t * (b2 + t * (b3 + t * (b4 + t * b5))))
    return max(0.0, min(1.0, survival))


# -----------------------------------------------------------------------
# Empirical distribution from a batch of personas
# -----------------------------------------------------------------------

def empirical_distribution(personas: List[Dict[str, str]],
                           dimension_id: str) -> Dict[str, float]:
    """Compute the empirical probability distribution of *dimension_id*
    across a list of generated personas.

    Returns a dict mapping value -> proportion in [0, 1].
    Personas missing the dimension are skipped.
    """
    counts: Dict[str, int] = Counter()
    total = 0
    for p in personas:
        val = p.get(dimension_id)
        if val is not None:
            counts[val] += 1
            total += 1
    if total == 0:
        return {}
    return {k: v / total for k, v in counts.items()}


def empirical_counts(personas: List[Dict[str, str]],
                     dimension_id: str) -> Dict[str, int]:
    """Raw counts of each value for *dimension_id* across personas."""
    counts: Dict[str, int] = Counter()
    for p in personas:
        val = p.get(dimension_id)
        if val is not None:
            counts[val] += 1
    return dict(counts)


# -----------------------------------------------------------------------
# Core validation runner
# -----------------------------------------------------------------------

class DistributionFidelityTest:
    """Compares generated persona distributions against Census ground truth.

    For each geo-conditioned dimension, computes four divergence metrics
    for both the GeoPersona sampler and the uniform baseline, producing
    a results table suitable for paper inclusion.

    Parameters
    ----------
    census_distributions : dict
        Mapping of dimension_id -> {value: probability} representing
        the Census ground truth for one block group.
    """

    def __init__(self, census_distributions: Dict[str, Dict[str, float]]) -> None:
        self._census = census_distributions

    def evaluate(
        self,
        geo_personas: List[Dict[str, str]],
        uniform_personas: List[Dict[str, str]],
        dimensions: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Run fidelity evaluation.

        Parameters
        ----------
        geo_personas : list[dict]
            Personas generated by GeoPersona sampler.
        uniform_personas : list[dict]
            Personas generated by uniform (MatrAIx) sampler.
        dimensions : list[str], optional
            Dimension IDs to evaluate. Defaults to all dimensions
            present in the Census distributions.

        Returns
        -------
        dict with keys:
          - "per_dimension": list of per-dimension result dicts
          - "summary": aggregate statistics
          - "n_geo": number of GeoPersona personas
          - "n_uniform": number of uniform personas
        """
        if dimensions is None:
            dimensions = list(self._census.keys())

        per_dim_results = []

        for dim_id in dimensions:
            census_dist = self._census.get(dim_id)
            if not census_dist:
                continue

            # Empirical distributions from generated personas.
            geo_emp = empirical_distribution(geo_personas, dim_id)
            uni_emp = empirical_distribution(uniform_personas, dim_id)

            # Empirical counts for chi-squared test.
            geo_counts = empirical_counts(geo_personas, dim_id)
            uni_counts = empirical_counts(uniform_personas, dim_id)
            n_geo = sum(geo_counts.values())
            n_uni = sum(uni_counts.values())

            # -- GeoPersona metrics --
            geo_kl = kl_divergence(census_dist, geo_emp)
            geo_jsd = jensen_shannon_divergence(census_dist, geo_emp)
            geo_tv = total_variation_distance(census_dist, geo_emp)
            geo_chi2, geo_pval, geo_df = chi_squared_gof(
                geo_counts, census_dist, n_geo
            ) if n_geo > 0 else (0.0, 1.0, 0)

            # -- Uniform baseline metrics --
            uni_kl = kl_divergence(census_dist, uni_emp)
            uni_jsd = jensen_shannon_divergence(census_dist, uni_emp)
            uni_tv = total_variation_distance(census_dist, uni_emp)
            uni_chi2, uni_pval, uni_df = chi_squared_gof(
                uni_counts, census_dist, n_uni
            ) if n_uni > 0 else (0.0, 1.0, 0)

            result = {
                "dimension": dim_id,
                "n_categories": len(census_dist),
                "unitedsimulation": {
                    "kl_divergence": geo_kl,
                    "jensen_shannon": geo_jsd,
                    "total_variation": geo_tv,
                    "chi2_statistic": geo_chi2,
                    "chi2_p_value": geo_pval,
                    "chi2_df": geo_df,
                    "matches_census": geo_pval > 0.05,
                },
                "uniform": {
                    "kl_divergence": uni_kl,
                    "jensen_shannon": uni_jsd,
                    "total_variation": uni_tv,
                    "chi2_statistic": uni_chi2,
                    "chi2_p_value": uni_pval,
                    "chi2_df": uni_df,
                    "matches_census": uni_pval > 0.05,
                },
                "improvement": {
                    "kl_reduction": (uni_kl - geo_kl) / max(uni_kl, 1e-12),
                    "tv_reduction": (uni_tv - geo_tv) / max(uni_tv, 1e-12),
                    "jsd_reduction": (uni_jsd - geo_jsd) / max(uni_jsd, 1e-12),
                },
            }
            per_dim_results.append(result)

        # Aggregate summary.
        summary = self._compute_summary(per_dim_results)

        return {
            "per_dimension": per_dim_results,
            "summary": summary,
            "n_geo": len(geo_personas),
            "n_uniform": len(uniform_personas),
        }

    def _compute_summary(
        self, per_dim: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Compute aggregate statistics across all tested dimensions."""
        if not per_dim:
            return {}

        n = len(per_dim)

        geo_kls = [r["unitedsimulation"]["kl_divergence"] for r in per_dim]
        uni_kls = [r["uniform"]["kl_divergence"] for r in per_dim]
        geo_tvs = [r["unitedsimulation"]["total_variation"] for r in per_dim]
        uni_tvs = [r["uniform"]["total_variation"] for r in per_dim]
        geo_jsds = [r["unitedsimulation"]["jensen_shannon"] for r in per_dim]
        uni_jsds = [r["uniform"]["jensen_shannon"] for r in per_dim]

        geo_matches = sum(1 for r in per_dim if r["unitedsimulation"]["matches_census"])
        uni_matches = sum(1 for r in per_dim if r["uniform"]["matches_census"])

        def _mean(xs):
            return sum(xs) / len(xs) if xs else 0.0

        def _median(xs):
            if not xs:
                return 0.0
            s = sorted(xs)
            mid = len(s) // 2
            if len(s) % 2 == 0:
                return (s[mid - 1] + s[mid]) / 2.0
            return s[mid]

        return {
            "n_dimensions_tested": n,
            "unitedsimulation": {
                "mean_kl": _mean(geo_kls),
                "median_kl": _median(geo_kls),
                "max_kl": max(geo_kls),
                "mean_tv": _mean(geo_tvs),
                "median_tv": _median(geo_tvs),
                "mean_jsd": _mean(geo_jsds),
                "chi2_pass_rate": geo_matches / n,
                "dims_matching_census": geo_matches,
            },
            "uniform": {
                "mean_kl": _mean(uni_kls),
                "median_kl": _median(uni_kls),
                "max_kl": max(uni_kls),
                "mean_tv": _mean(uni_tvs),
                "median_tv": _median(uni_tvs),
                "mean_jsd": _mean(uni_jsds),
                "chi2_pass_rate": uni_matches / n,
                "dims_matching_census": uni_matches,
            },
            "relative_improvement": {
                "kl_reduction_pct": (
                    (_mean(uni_kls) - _mean(geo_kls)) / max(_mean(uni_kls), 1e-12)
                ) * 100,
                "tv_reduction_pct": (
                    (_mean(uni_tvs) - _mean(geo_tvs)) / max(_mean(uni_tvs), 1e-12)
                ) * 100,
            },
        }


def format_fidelity_table(results: Dict[str, Any]) -> str:
    """Format per-dimension fidelity results as a plain-text table.

    Columns: Dimension | KL(Geo) | KL(Uni) | TV(Geo) | TV(Uni) |
             JSD(Geo) | JSD(Uni) | p(Geo) | p(Uni) | Match?
    """
    lines = []
    header = (
        f"{'Dimension':<28} "
        f"{'KL(Geo)':>8} {'KL(Uni)':>8} "
        f"{'TV(Geo)':>8} {'TV(Uni)':>8} "
        f"{'JSD(Geo)':>9} {'JSD(Uni)':>9} "
        f"{'p(Geo)':>8} {'p(Uni)':>8} "
        f"{'Geo OK':>6} {'Uni OK':>6}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    for r in results.get("per_dimension", []):
        g = r["unitedsimulation"]
        u = r["uniform"]
        geo_ok = "YES" if g["matches_census"] else "no"
        uni_ok = "YES" if u["matches_census"] else "no"
        line = (
            f"{r['dimension']:<28} "
            f"{g['kl_divergence']:>8.4f} {u['kl_divergence']:>8.4f} "
            f"{g['total_variation']:>8.4f} {u['total_variation']:>8.4f} "
            f"{g['jensen_shannon']:>9.5f} {u['jensen_shannon']:>9.5f} "
            f"{g['chi2_p_value']:>8.4f} {u['chi2_p_value']:>8.4f} "
            f"{geo_ok:>6} {uni_ok:>6}"
        )
        lines.append(line)

    # Summary row.
    s = results.get("summary", {})
    gs = s.get("unitedsimulation", {})
    us = s.get("uniform", {})
    lines.append("-" * len(header))
    summary_line = (
        f"{'MEAN':<28} "
        f"{gs.get('mean_kl', 0):>8.4f} {us.get('mean_kl', 0):>8.4f} "
        f"{gs.get('mean_tv', 0):>8.4f} {us.get('mean_tv', 0):>8.4f} "
        f"{gs.get('mean_jsd', 0):>9.5f} {us.get('mean_jsd', 0):>9.5f} "
        f"{'':>8} {'':>8} "
        f"{gs.get('dims_matching_census', 0):>5}/ {us.get('dims_matching_census', 0):>5}/"
    )
    lines.append(summary_line)

    return "\n".join(lines)
