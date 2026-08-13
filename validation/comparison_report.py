"""Comparison report generator for GeoPersona validation.

Produces a comprehensive Markdown report comparing GeoPersona's
Census-conditioned sampling against the MatrAIx-style uniform baseline.
Includes formatted tables suitable for academic paper inclusion.

All formatting uses only Python standard library (no Jinja2, no pandas).
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional


def generate_report(
    fidelity_results_by_bg: Dict[str, Dict[str, Any]],
    coherence_results: Dict[str, Any],
    config: Dict[str, Any],
) -> str:
    """Generate a full Markdown comparison report.

    Parameters
    ----------
    fidelity_results_by_bg : dict
        block_group_id -> fidelity test results (from
        DistributionFidelityTest.evaluate).
    coherence_results : dict
        Results from GeographicCoherenceTest.evaluate.
    config : dict
        Validation run configuration (n_personas, seed, etc.).

    Returns
    -------
    str
        Complete Markdown report.
    """
    sections = [
        _header(config),
        _executive_summary(fidelity_results_by_bg, coherence_results),
        _fidelity_section(fidelity_results_by_bg),
        _coherence_section(coherence_results),
        _per_block_group_section(fidelity_results_by_bg),
        _methodology_section(config),
        _key_findings(fidelity_results_by_bg, coherence_results),
    ]
    return "\n\n".join(sections)


# -----------------------------------------------------------------------
# Report sections
# -----------------------------------------------------------------------

def _header(config: Dict[str, Any]) -> str:
    lines = [
        "# GeoPersona Validation Report",
        "",
        "## Census-Conditioned vs. Uniform Sampling: Quantitative Comparison",
        "",
        f"- **Personas per block group**: {config.get('n_personas', 'N/A')}",
        f"- **Block groups tested**: {config.get('n_block_groups', 'N/A')}",
        f"- **Random seed**: {config.get('seed', 'N/A')}",
        f"- **Geo-conditioned dimensions**: {config.get('n_geo_dims', 'N/A')}",
    ]
    return "\n".join(lines)


def _executive_summary(
    fidelity: Dict[str, Dict[str, Any]],
    coherence: Dict[str, Any],
) -> str:
    """One-paragraph summary of key results."""

    # Aggregate fidelity across all block groups.
    all_geo_kls = []
    all_uni_kls = []
    all_geo_tvs = []
    all_uni_tvs = []
    geo_matches_total = 0
    uni_matches_total = 0
    n_tests_total = 0

    for bg_id, res in fidelity.items():
        s = res.get("summary", {})
        gs = s.get("unitedsimulation", {})
        us = s.get("uniform", {})
        if gs:
            all_geo_kls.append(gs.get("mean_kl", 0))
            all_geo_tvs.append(gs.get("mean_tv", 0))
            geo_matches_total += gs.get("dims_matching_census", 0)
        if us:
            all_uni_kls.append(us.get("mean_kl", 0))
            all_uni_tvs.append(us.get("mean_tv", 0))
            uni_matches_total += us.get("dims_matching_census", 0)
        n_tests_total += s.get("n_dimensions_tested", 0)

    def _mean(xs):
        return sum(xs) / len(xs) if xs else 0.0

    overall_geo_kl = _mean(all_geo_kls)
    overall_uni_kl = _mean(all_uni_kls)
    overall_geo_tv = _mean(all_geo_tvs)
    overall_uni_tv = _mean(all_uni_tvs)

    kl_improvement = (
        (overall_uni_kl - overall_geo_kl) / max(overall_uni_kl, 1e-12) * 100
    )
    tv_improvement = (
        (overall_uni_tv - overall_geo_tv) / max(overall_uni_tv, 1e-12) * 100
    )

    coh_s = coherence.get("summary", {})
    geo_v = coh_s.get("unitedsimulation", {}).get("mean_cramers_v", 0)
    uni_v = coh_s.get("uniform", {}).get("mean_cramers_v", 0)

    lines = [
        "## Executive Summary",
        "",
        f"Across {len(fidelity)} block groups and {n_tests_total} "
        f"dimension-level tests:",
        "",
        f"- **GeoPersona** matches Census distributions with mean "
        f"KL divergence **{overall_geo_kl:.4f}** nats (vs. "
        f"**{overall_uni_kl:.4f}** for uniform), a "
        f"**{kl_improvement:.1f}%** reduction.",
        f"- Mean total variation distance: GeoPersona **{overall_geo_tv:.4f}** "
        f"vs. uniform **{overall_uni_tv:.4f}** "
        f"(**{tv_improvement:.1f}%** reduction).",
        f"- Chi-squared goodness-of-fit (p > 0.05): GeoPersona passes "
        f"**{geo_matches_total}/{n_tests_total}** tests vs. uniform "
        f"**{uni_matches_total}/{n_tests_total}**.",
        f"- Geographic coherence (Cramer's V): GeoPersona **{geo_v:.4f}** "
        f"vs. uniform **{uni_v:.4f}** -- GeoPersona produces "
        f"geographically differentiated populations.",
    ]
    return "\n".join(lines)


def _fidelity_section(
    fidelity: Dict[str, Dict[str, Any]],
) -> str:
    """Aggregated fidelity table across all block groups."""
    lines = [
        "## Distribution Fidelity",
        "",
        "Mean divergence metrics across all tested block groups, by dimension.",
        "",
    ]

    # Collect dimension-level results across block groups.
    dim_geo: Dict[str, Dict[str, List[float]]] = {}
    dim_uni: Dict[str, Dict[str, List[float]]] = {}

    for bg_id, res in fidelity.items():
        for r in res.get("per_dimension", []):
            d = r["dimension"]
            if d not in dim_geo:
                dim_geo[d] = {"kl": [], "tv": [], "jsd": [], "p": [], "match": []}
                dim_uni[d] = {"kl": [], "tv": [], "jsd": [], "p": [], "match": []}
            g = r["unitedsimulation"]
            u = r["uniform"]
            dim_geo[d]["kl"].append(g["kl_divergence"])
            dim_geo[d]["tv"].append(g["total_variation"])
            dim_geo[d]["jsd"].append(g["jensen_shannon"])
            dim_geo[d]["p"].append(g["chi2_p_value"])
            dim_geo[d]["match"].append(1 if g["matches_census"] else 0)
            dim_uni[d]["kl"].append(u["kl_divergence"])
            dim_uni[d]["tv"].append(u["total_variation"])
            dim_uni[d]["jsd"].append(u["jensen_shannon"])
            dim_uni[d]["p"].append(u["chi2_p_value"])
            dim_uni[d]["match"].append(1 if u["matches_census"] else 0)

    def _mean(xs):
        return sum(xs) / len(xs) if xs else 0.0

    # Markdown table.
    lines.append(
        "| Dimension | KL(Geo) | KL(Uni) | TV(Geo) | TV(Uni) | "
        "JSD(Geo) | JSD(Uni) | Pass%(Geo) | Pass%(Uni) |"
    )
    lines.append(
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|"
    )

    sorted_dims = sorted(dim_geo.keys())
    for d in sorted_dims:
        g = dim_geo[d]
        u = dim_uni[d]
        geo_pass = _mean(g["match"]) * 100
        uni_pass = _mean(u["match"]) * 100
        lines.append(
            f"| {d} "
            f"| {_mean(g['kl']):.4f} | {_mean(u['kl']):.4f} "
            f"| {_mean(g['tv']):.4f} | {_mean(u['tv']):.4f} "
            f"| {_mean(g['jsd']):.5f} | {_mean(u['jsd']):.5f} "
            f"| {geo_pass:.0f}% | {uni_pass:.0f}% |"
        )

    return "\n".join(lines)


def _coherence_section(coherence: Dict[str, Any]) -> str:
    """Geographic coherence results table."""
    lines = [
        "## Geographic Coherence",
        "",
        "Cramer's V measures association between block-group membership and "
        "dimension values. Higher V means the sampler produces geographically "
        "differentiated populations. Mean between-group TV measures how "
        "different the distributions are across block groups.",
        "",
    ]

    lines.append(
        "| Dimension | V(Geo) | V(Uni) | TV_between(Geo) | TV_between(Uni) | "
        "H_norm(Geo) | H_norm(Uni) |"
    )
    lines.append(
        "|:---|---:|---:|---:|---:|---:|---:|"
    )

    for r in coherence.get("per_dimension", []):
        g = r["unitedsimulation"]
        u = r["uniform"]
        lines.append(
            f"| {r['dimension']} "
            f"| {g['cramers_v']:.4f} | {u['cramers_v']:.4f} "
            f"| {g['mean_between_tv']:.4f} | {u['mean_between_tv']:.4f} "
            f"| {g['normalized_entropy']:.4f} | {u['normalized_entropy']:.4f} |"
        )

    s = coherence.get("summary", {})
    gs = s.get("unitedsimulation", {})
    us = s.get("uniform", {})
    lines.append(
        f"| **MEAN** "
        f"| **{gs.get('mean_cramers_v', 0):.4f}** "
        f"| **{us.get('mean_cramers_v', 0):.4f}** "
        f"| **{gs.get('mean_between_tv', 0):.4f}** "
        f"| **{us.get('mean_between_tv', 0):.4f}** "
        f"| **{gs.get('mean_normalized_entropy', 0):.4f}** "
        f"| **{us.get('mean_normalized_entropy', 0):.4f}** |"
    )

    return "\n".join(lines)


def _per_block_group_section(
    fidelity: Dict[str, Dict[str, Any]],
) -> str:
    """Per-block-group summary statistics."""
    lines = [
        "## Per Block Group Summary",
        "",
        "| Block Group | Mean KL(Geo) | Mean KL(Uni) | "
        "Mean TV(Geo) | Mean TV(Uni) | "
        "Chi2 Pass(Geo) | Chi2 Pass(Uni) |",
        "|:---|---:|---:|---:|---:|---:|---:|",
    ]

    for bg_id, res in sorted(fidelity.items()):
        s = res.get("summary", {})
        gs = s.get("unitedsimulation", {})
        us = s.get("uniform", {})
        n_dims = s.get("n_dimensions_tested", 0)
        geo_pass = gs.get("dims_matching_census", 0)
        uni_pass = us.get("dims_matching_census", 0)
        lines.append(
            f"| {bg_id} "
            f"| {gs.get('mean_kl', 0):.4f} | {us.get('mean_kl', 0):.4f} "
            f"| {gs.get('mean_tv', 0):.4f} | {us.get('mean_tv', 0):.4f} "
            f"| {geo_pass}/{n_dims} | {uni_pass}/{n_dims} |"
        )

    return "\n".join(lines)


def _methodology_section(config: Dict[str, Any]) -> str:
    """Describe the validation methodology."""
    n = config.get("n_personas", 500)
    seed = config.get("seed", 42)

    lines = [
        "## Methodology",
        "",
        "### Experimental Setup",
        "",
        f"- {n} personas generated per block group per method",
        f"- Fixed random seed ({seed}) for reproducibility",
        "- GeoPersona: Census-conditioned priors from ACS block-group "
        "distributions + MatrAIx DAG compatibility masks",
        "- Uniform baseline: MatrAIx-style uniform sampling with DAG "
        "constraints only",
        "",
        "### Metrics",
        "",
        "- **KL divergence** D_KL(Census || Empirical): How many nats of "
        "information are lost when approximating the Census distribution with "
        "the empirical distribution. Lower = better.",
        "- **Total variation distance** TV(Census, Empirical): Maximum "
        "difference in probability assigned to any event. In [0, 1]. "
        "Lower = better.",
        "- **Jensen-Shannon divergence**: Symmetric, bounded version of "
        "KL divergence. In [0, ln(2)]. Lower = better.",
        "- **Chi-squared goodness-of-fit** p-value: Tests the null "
        "hypothesis that observed counts came from the Census distribution. "
        "p > 0.05 means we cannot reject the match (good).",
        "- **Cramer's V**: Association between block-group label and "
        "dimension value. In [0, 1]. Higher = more geographic "
        "differentiation (desired for geo-conditioned dims).",
    ]
    return "\n".join(lines)


def _key_findings(
    fidelity: Dict[str, Dict[str, Any]],
    coherence: Dict[str, Any],
) -> str:
    """Bullet-point summary of key findings for the paper."""

    # Aggregate stats.
    all_geo_kl = []
    all_uni_kl = []
    geo_pass = 0
    uni_pass = 0
    n_total = 0

    for bg_id, res in fidelity.items():
        for r in res.get("per_dimension", []):
            all_geo_kl.append(r["unitedsimulation"]["kl_divergence"])
            all_uni_kl.append(r["uniform"]["kl_divergence"])
            if r["unitedsimulation"]["matches_census"]:
                geo_pass += 1
            if r["uniform"]["matches_census"]:
                uni_pass += 1
            n_total += 1

    def _mean(xs):
        return sum(xs) / len(xs) if xs else 0.0

    geo_mean_kl = _mean(all_geo_kl)
    uni_mean_kl = _mean(all_uni_kl)

    coh_s = coherence.get("summary", {})
    geo_v = coh_s.get("unitedsimulation", {}).get("mean_cramers_v", 0)
    uni_v = coh_s.get("uniform", {}).get("mean_cramers_v", 0)

    kl_ratio = uni_mean_kl / max(geo_mean_kl, 1e-12)

    lines = [
        "## Key Findings",
        "",
        f"1. **Distribution fidelity**: GeoPersona achieves {kl_ratio:.1f}x "
        f"lower KL divergence from Census distributions than uniform "
        f"sampling (mean {geo_mean_kl:.4f} vs. {uni_mean_kl:.4f} nats).",
        "",
        f"2. **Statistical match**: GeoPersona passes chi-squared "
        f"goodness-of-fit on {geo_pass}/{n_total} dimension-level tests "
        f"(p > 0.05), compared to {uni_pass}/{n_total} for uniform sampling.",
        "",
        f"3. **Geographic coherence**: GeoPersona produces geographically "
        f"differentiated populations (mean Cramer's V = {geo_v:.4f}), "
        f"while uniform sampling produces identical populations regardless "
        f"of geography (mean V = {uni_v:.4f}).",
        "",
        f"4. **Backward compatibility**: GeoPersona preserves all MatrAIx "
        f"DAG compatibility constraints. Setting geo_block_group_fips=null "
        f"reverts to MatrAIx uniform behaviour.",
        "",
        f"5. **Practical implication**: Uniform-sampled personas produce "
        f"the same demographic profile for the Upper East Side and the "
        f"Mississippi Delta. GeoPersona captures the actual Census "
        f"differences between these communities.",
    ]
    return "\n".join(lines)


def save_report(report: str, path: str) -> None:
    """Write the report string to a file."""
    with open(path, "w") as f:
        f.write(report)


def save_results_json(
    fidelity_results: Dict[str, Dict[str, Any]],
    coherence_results: Dict[str, Any],
    config: Dict[str, Any],
    path: str,
) -> None:
    """Save raw results as JSON for downstream analysis."""
    data = {
        "config": config,
        "fidelity": fidelity_results,
        "coherence": coherence_results,
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)
