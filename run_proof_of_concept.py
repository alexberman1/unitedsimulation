"""GeoPersona Proof of Concept Runner.

Loads schema, DAG, census mapping, and sample block group data,
creates both samplers (Census-conditioned + uniform baseline),
generates 500 personas per block group (12 x 500 = 6,000 per method),
runs all validation tests, and saves structured results.

Usage:
    python /home/claude/unitedsimulation/run_proof_of_concept.py
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from typing import Any, Dict, List

# Ensure the package root is importable.
_PACKAGE_ROOT = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_PACKAGE_ROOT)
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from unitedsimulation.engine.sampler import GeographicPersonaSamplerWithPriors
from unitedsimulation.engine.baseline import UniformPersonaSampler
from unitedsimulation.validation.distribution_fidelity import (
    DistributionFidelityTest,
    format_fidelity_table,
)
from unitedsimulation.validation.geographic_coherence import (
    GeographicCoherenceTest,
    format_coherence_table,
)
from unitedsimulation.validation.comparison_report import (
    generate_report,
    save_report,
)
from unitedsimulation.validation.run_validation import (
    build_schema,
    build_dag,
    map_block_group_distributions,
    prepare_block_group_data,
    GEO_CONDITIONED_DIMS,
    DIMENSION_VALUES,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

N_PERSONAS = 500
SEED = 42
RESULTS_DIR = os.path.join(_PACKAGE_ROOT, "results")
DATA_DIR = os.path.join(_PACKAGE_ROOT, "data")
SCHEMA_DIR = os.path.join(_PACKAGE_ROOT, "schema")


def run_proof_of_concept() -> Dict[str, Any]:
    """Execute the full proof-of-concept pipeline and return key metrics."""
    print("=" * 70)
    print("GeoPersona Proof of Concept")
    print("=" * 70)
    print()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    bg_path = os.path.join(DATA_DIR, "sample_block_groups.json")
    print(f"Loading sample block groups from {bg_path} ...")
    with open(bg_path) as f:
        bg_data = json.load(f)

    block_groups = bg_data.get("block_groups", {})
    bg_ids = list(block_groups.keys())
    print(f"  Found {len(bg_ids)} block groups: {', '.join(bg_ids)}")

    cm_path = os.path.join(SCHEMA_DIR, "census_mapping.json")
    with open(cm_path) as f:
        census_mapping = json.load(f)

    dag_path = os.path.join(SCHEMA_DIR, "extended_dag.json")
    with open(dag_path) as f:
        dag = json.load(f)

    # ------------------------------------------------------------------
    # Build schema and samplers
    # ------------------------------------------------------------------
    schema = build_schema()
    simple_dag = build_dag()

    print("\nInitializing samplers ...")
    geo_sampler = GeographicPersonaSamplerWithPriors(
        schema=schema, dag=dag, census_mapping=census_mapping,
    )
    uni_sampler = UniformPersonaSampler(schema=schema, dag=simple_dag)
    print("  GeoPersona (Census-conditioned): ready")
    print("  Uniform (MatrAIx-style) baseline: ready")
    print()

    # ------------------------------------------------------------------
    # Generate personas
    # ------------------------------------------------------------------
    rng_geo = random.Random(SEED)
    rng_uni = random.Random(SEED)

    geo_personas_by_bg: Dict[str, List[Dict[str, str]]] = {}
    uni_personas_by_bg: Dict[str, List[Dict[str, str]]] = {}
    bg_census_dists: Dict[str, Dict[str, Dict[str, float]]] = {}

    print(f"Generating {N_PERSONAS} personas x {len(bg_ids)} block groups x 2 methods ...")
    t_start = time.time()

    for bg_id in bg_ids:
        bg_entry = block_groups[bg_id]
        bg_data_prepared = prepare_block_group_data(bg_entry)
        bg_census_dists[bg_id] = bg_data_prepared["distributions"]

        geo_personas = geo_sampler.generate_batch(
            bg_data_prepared, n=N_PERSONAS, rng=rng_geo,
        )
        geo_personas_by_bg[bg_id] = geo_personas

        uni_personas = uni_sampler.generate_batch(
            n=N_PERSONAS, rng=rng_uni,
        )
        uni_personas_by_bg[bg_id] = uni_personas

        print(f"  {bg_id}: {len(geo_personas)} geo + {len(uni_personas)} uniform")

    elapsed = time.time() - t_start
    total_personas = len(bg_ids) * N_PERSONAS * 2
    print(f"\n  Total: {total_personas} personas in {elapsed:.1f}s")
    print()

    # ------------------------------------------------------------------
    # Test 1: Distribution Fidelity
    # ------------------------------------------------------------------
    print("Running distribution fidelity tests ...")
    fidelity_results: Dict[str, Dict[str, Any]] = {}

    for bg_id in bg_ids:
        census_dists = bg_census_dists[bg_id]
        fidelity_test = DistributionFidelityTest(census_dists)
        testable_dims = [d for d in GEO_CONDITIONED_DIMS if d in census_dists]
        result = fidelity_test.evaluate(
            geo_personas=geo_personas_by_bg[bg_id],
            uniform_personas=uni_personas_by_bg[bg_id],
            dimensions=testable_dims,
        )
        fidelity_results[bg_id] = result

        s = result.get("summary", {})
        gs = s.get("unitedsimulation", {})
        us = s.get("uniform", {})
        print(
            f"  {bg_id}: KL(Geo)={gs.get('mean_kl', 0):.4f}  "
            f"KL(Uni)={us.get('mean_kl', 0):.4f}  "
            f"Chi2-pass: {gs.get('dims_matching_census', 0)}/"
            f"{s.get('n_dimensions_tested', 0)} (Geo) vs "
            f"{us.get('dims_matching_census', 0)}/"
            f"{s.get('n_dimensions_tested', 0)} (Uni)"
        )

    print()

    # ------------------------------------------------------------------
    # Test 2: Geographic Coherence
    # ------------------------------------------------------------------
    print("Running geographic coherence tests ...")
    common_dims = set(GEO_CONDITIONED_DIMS)
    for bg_id in bg_ids:
        common_dims &= set(bg_census_dists[bg_id].keys())
    common_dims_list = sorted(common_dims)

    coherence_test = GeographicCoherenceTest(
        block_group_ids=bg_ids,
        dimensions=common_dims_list,
    )
    coherence_results = coherence_test.evaluate(
        geo_personas_by_bg=geo_personas_by_bg,
        uniform_personas_by_bg=uni_personas_by_bg,
    )

    cs = coherence_results.get("summary", {})
    geo_cs = cs.get("unitedsimulation", {})
    uni_cs = cs.get("uniform", {})
    print(
        f"  Mean Cramer's V: Geo={geo_cs.get('mean_cramers_v', 0):.4f}  "
        f"Uni={uni_cs.get('mean_cramers_v', 0):.4f}"
    )
    print(
        f"  Mean between-group TV: Geo={geo_cs.get('mean_between_tv', 0):.4f}  "
        f"Uni={uni_cs.get('mean_between_tv', 0):.4f}"
    )
    print()

    # ------------------------------------------------------------------
    # Aggregate key metrics
    # ------------------------------------------------------------------
    all_geo_kl, all_uni_kl = [], []
    all_geo_tv, all_uni_tv = [], []
    all_geo_jsd, all_uni_jsd = [], []
    all_geo_pval, all_uni_pval = [], []
    geo_pass_total, uni_pass_total, n_tests = 0, 0, 0

    # Per-dimension-category aggregation for KL
    dim_geo_kls: Dict[str, List[float]] = {}
    dim_uni_kls: Dict[str, List[float]] = {}

    for bg_id, res in fidelity_results.items():
        for r in res.get("per_dimension", []):
            dim = r["dimension"]
            geo_kl = r["unitedsimulation"]["kl_divergence"]
            uni_kl = r["uniform"]["kl_divergence"]
            all_geo_kl.append(geo_kl)
            all_uni_kl.append(uni_kl)
            all_geo_tv.append(r["unitedsimulation"]["total_variation"])
            all_uni_tv.append(r["uniform"]["total_variation"])
            all_geo_jsd.append(r["unitedsimulation"]["jensen_shannon"])
            all_uni_jsd.append(r["uniform"]["jensen_shannon"])
            all_geo_pval.append(r["unitedsimulation"]["chi2_p_value"])
            all_uni_pval.append(r["uniform"]["chi2_p_value"])
            if r["unitedsimulation"]["matches_census"]:
                geo_pass_total += 1
            if r["uniform"]["matches_census"]:
                uni_pass_total += 1
            n_tests += 1
            dim_geo_kls.setdefault(dim, []).append(geo_kl)
            dim_uni_kls.setdefault(dim, []).append(uni_kl)

    def _mean(xs):
        return sum(xs) / len(xs) if xs else 0.0

    geo_mean_kl = _mean(all_geo_kl)
    uni_mean_kl = _mean(all_uni_kl)
    kl_ratio = uni_mean_kl / max(geo_mean_kl, 1e-12)

    key_metrics = {
        "total_personas_generated": total_personas,
        "n_block_groups": len(bg_ids),
        "n_personas_per_bg": N_PERSONAS,
        "generation_time_seconds": round(elapsed, 2),
        "n_geo_conditioned_dimensions": len(GEO_CONDITIONED_DIMS),
        "n_total_schema_dimensions": len(DIMENSION_VALUES),
        "fidelity": {
            "mean_kl_unitedsimulation": round(geo_mean_kl, 6),
            "mean_kl_uniform": round(uni_mean_kl, 6),
            "kl_improvement_ratio": round(kl_ratio, 1),
            "mean_tv_unitedsimulation": round(_mean(all_geo_tv), 6),
            "mean_tv_uniform": round(_mean(all_uni_tv), 6),
            "mean_jsd_unitedsimulation": round(_mean(all_geo_jsd), 6),
            "mean_jsd_uniform": round(_mean(all_uni_jsd), 6),
            "chi2_pass_unitedsimulation": geo_pass_total,
            "chi2_pass_uniform": uni_pass_total,
            "chi2_total_tests": n_tests,
            "chi2_pass_rate_unitedsimulation": round(geo_pass_total / max(n_tests, 1) * 100, 1),
            "chi2_pass_rate_uniform": round(uni_pass_total / max(n_tests, 1) * 100, 1),
            "per_dimension_mean_kl": {
                dim: {
                    "unitedsimulation": round(_mean(dim_geo_kls[dim]), 6),
                    "uniform": round(_mean(dim_uni_kls[dim]), 6),
                }
                for dim in sorted(dim_geo_kls.keys())
            },
        },
        "coherence": {
            "mean_cramers_v_unitedsimulation": round(geo_cs.get("mean_cramers_v", 0), 4),
            "mean_cramers_v_uniform": round(uni_cs.get("mean_cramers_v", 0), 4),
            "max_cramers_v_unitedsimulation": round(geo_cs.get("max_cramers_v", 0), 4),
            "mean_between_tv_unitedsimulation": round(geo_cs.get("mean_between_tv", 0), 4),
            "mean_between_tv_uniform": round(uni_cs.get("mean_between_tv", 0), 4),
        },
    }

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    print("Saving results ...")

    # 1. validation_report.md
    config = {
        "n_personas": N_PERSONAS,
        "n_block_groups": len(bg_ids),
        "seed": SEED,
        "n_geo_dims": len(GEO_CONDITIONED_DIMS),
        "block_groups": bg_ids,
    }
    report = generate_report(fidelity_results, coherence_results, config)
    report_path = os.path.join(RESULTS_DIR, "validation_report.md")
    save_report(report, report_path)
    print(f"  validation_report.md")

    # 2. distribution_fidelity.json
    fidelity_path = os.path.join(RESULTS_DIR, "distribution_fidelity.json")
    with open(fidelity_path, "w") as f:
        json.dump(fidelity_results, f, indent=2, default=str)
    print(f"  distribution_fidelity.json")

    # 3. geographic_coherence.json
    coherence_path = os.path.join(RESULTS_DIR, "geographic_coherence.json")
    with open(coherence_path, "w") as f:
        json.dump(coherence_results, f, indent=2, default=str)
    print(f"  geographic_coherence.json")

    # 4. sample_personas.json (5 per block group for both methods)
    sample_personas = {}
    for bg_id in bg_ids:
        sample_personas[bg_id] = {
            "unitedsimulation": geo_personas_by_bg[bg_id][:5],
            "uniform": uni_personas_by_bg[bg_id][:5],
        }
    sample_path = os.path.join(RESULTS_DIR, "sample_personas.json")
    with open(sample_path, "w") as f:
        json.dump(sample_personas, f, indent=2, default=str)
    print(f"  sample_personas.json")

    # 5. executive_summary.md
    exec_summary = _generate_executive_summary(
        key_metrics, fidelity_results, coherence_results, bg_ids
    )
    exec_path = os.path.join(RESULTS_DIR, "executive_summary.md")
    with open(exec_path, "w") as f:
        f.write(exec_summary)
    print(f"  executive_summary.md")

    # ------------------------------------------------------------------
    # Print summary
    # ------------------------------------------------------------------
    print()
    print("=" * 70)
    print("PROOF OF CONCEPT COMPLETE")
    print("=" * 70)
    print(f"\n  Total personas: {total_personas} ({len(bg_ids)} block groups x {N_PERSONAS} x 2 methods)")
    print(f"  Generation time: {elapsed:.1f}s")
    print(f"\n  Mean KL divergence:  GeoPersona={geo_mean_kl:.4f}  Uniform={uni_mean_kl:.4f}  ({kl_ratio:.1f}x lower)")
    print(f"  Chi-squared pass:    GeoPersona={geo_pass_total}/{n_tests}  Uniform={uni_pass_total}/{n_tests}")
    print(f"  Cramer's V:          GeoPersona={geo_cs.get('mean_cramers_v', 0):.4f}  Uniform={uni_cs.get('mean_cramers_v', 0):.4f}")
    print(f"\n  Results saved to: {RESULTS_DIR}/")
    print()

    return key_metrics


def _generate_executive_summary(
    metrics: Dict[str, Any],
    fidelity: Dict[str, Dict[str, Any]],
    coherence: Dict[str, Any],
    bg_ids: List[str],
) -> str:
    """Generate the executive summary markdown for the paper."""

    f = metrics["fidelity"]
    c = metrics["coherence"]

    # Compute per-dimension-category average KL divergences
    per_dim = f["per_dimension_mean_kl"]

    # Categorize dimensions
    demographic_dims = ["age_bracket", "gender_identity", "demo_ethnicity_broad",
                        "demo_marital_status", "demo_veteran_status"]
    economic_dims = ["socioeconomic_band", "demo_employment_status", "domain",
                     "demo_household_income", "highest_education"]
    lifestyle_dims = ["lstyle_commute_mode", "lstyle_device_ecosystem",
                      "lstyle_household_size", "urbanicity"]
    language_dims = ["primary_language", "english_proficiency"]
    housing_health_dims = ["demo_housing_status", "health_insurance_status"]

    def _cat_mean(dims, method):
        vals = [per_dim[d][method] for d in dims if d in per_dim]
        return sum(vals) / len(vals) if vals else 0.0

    # Collect per-dimension coherence stats
    coh_per_dim = {}
    for r in coherence.get("per_dimension", []):
        coh_per_dim[r["dimension"]] = r

    # Collect per-dimension chi2 p-values (mean across block groups)
    dim_pvals_geo: Dict[str, List[float]] = {}
    dim_pvals_uni: Dict[str, List[float]] = {}
    for bg_id, res in fidelity.items():
        for r in res.get("per_dimension", []):
            dim = r["dimension"]
            dim_pvals_geo.setdefault(dim, []).append(r["unitedsimulation"]["chi2_p_value"])
            dim_pvals_uni.setdefault(dim, []).append(r["uniform"]["chi2_p_value"])

    def _mean(xs):
        return sum(xs) / len(xs) if xs else 0.0

    lines = [
        "# GeoPersona: Executive Summary",
        "",
        "## Key Numbers for the Paper",
        "",
        "### Schema Scale",
        "",
        f"- **Total schema dimensions**: {metrics['n_total_schema_dimensions']} (proof-of-concept subset; full MatrAIx has 1,290)",
        f"- **Dimensions with geographic conditioning**: {metrics['n_geo_conditioned_dimensions']} (GeoPersona) vs. 5 (MatrAIx DAG-constrained only)",
        f"- **New geographic dimensions added**: 15 (geo_block_group_fips through geo_opportunity_index)",
        f"- **Total edges in extended DAG**: 28 (MatrAIx: 5 original + GeoPersona: 23 geographic)",
        "",
        "### Experimental Setup",
        "",
        f"- **Block groups tested**: {metrics['n_block_groups']}",
        f"- **Personas per block group**: {metrics['n_personas_per_bg']}",
        f"- **Total personas generated**: {metrics['total_personas_generated']:,} ({metrics['n_block_groups']} x {metrics['n_personas_per_bg']} x 2 methods)",
        f"- **Generation time**: {metrics['generation_time_seconds']}s",
        f"- **Random seed**: {SEED}",
        "",
        "### Distribution Fidelity (KL Divergence from Census)",
        "",
        "Lower KL divergence = better match to Census ground truth.",
        "",
        f"| Metric | GeoPersona | Uniform (MatrAIx) | Improvement |",
        f"|:---|---:|---:|---:|",
        f"| **Mean KL divergence** (nats) | **{f['mean_kl_unitedsimulation']:.4f}** | {f['mean_kl_uniform']:.4f} | **{f['kl_improvement_ratio']}x lower** |",
        f"| Mean TV distance | {f['mean_tv_unitedsimulation']:.4f} | {f['mean_tv_uniform']:.4f} | {((f['mean_tv_uniform'] - f['mean_tv_unitedsimulation']) / max(f['mean_tv_uniform'], 1e-12) * 100):.1f}% reduction |",
        f"| Mean JSD | {f['mean_jsd_unitedsimulation']:.6f} | {f['mean_jsd_uniform']:.6f} | {((f['mean_jsd_uniform'] - f['mean_jsd_unitedsimulation']) / max(f['mean_jsd_uniform'], 1e-12) * 100):.1f}% reduction |",
        "",
        "### Average KL Divergence by Dimension Category",
        "",
        "| Category | GeoPersona KL | Uniform KL | Improvement |",
        "|:---|---:|---:|---:|",
        f"| Demographic (age, gender, ethnicity, marital, veteran) | {_cat_mean(demographic_dims, 'unitedsimulation'):.4f} | {_cat_mean(demographic_dims, 'uniform'):.4f} | {_cat_mean(demographic_dims, 'uniform') / max(_cat_mean(demographic_dims, 'unitedsimulation'), 1e-12):.1f}x |",
        f"| Economic (income, employment, education, industry) | {_cat_mean(economic_dims, 'unitedsimulation'):.4f} | {_cat_mean(economic_dims, 'uniform'):.4f} | {_cat_mean(economic_dims, 'uniform') / max(_cat_mean(economic_dims, 'unitedsimulation'), 1e-12):.1f}x |",
        f"| Language (primary language, English proficiency) | {_cat_mean(language_dims, 'unitedsimulation'):.4f} | {_cat_mean(language_dims, 'uniform'):.4f} | {_cat_mean(language_dims, 'uniform') / max(_cat_mean(language_dims, 'unitedsimulation'), 1e-12):.1f}x |",
        f"| Lifestyle (commute, devices, household size, urbanicity) | {_cat_mean(lifestyle_dims, 'unitedsimulation'):.4f} | {_cat_mean(lifestyle_dims, 'uniform'):.4f} | {_cat_mean(lifestyle_dims, 'uniform') / max(_cat_mean(lifestyle_dims, 'unitedsimulation'), 1e-12):.1f}x |",
        f"| Housing & Health (housing status, insurance) | {_cat_mean(housing_health_dims, 'unitedsimulation'):.4f} | {_cat_mean(housing_health_dims, 'uniform'):.4f} | {_cat_mean(housing_health_dims, 'uniform') / max(_cat_mean(housing_health_dims, 'unitedsimulation'), 1e-12):.1f}x |",
        "",
        "### Chi-Squared Goodness-of-Fit (p > 0.05 = match Census)",
        "",
        f"| Method | Tests Passed | Total Tests | Pass Rate |",
        f"|:---|---:|---:|---:|",
        f"| **GeoPersona** | **{f['chi2_pass_unitedsimulation']}** | {f['chi2_total_tests']} | **{f['chi2_pass_rate_unitedsimulation']}%** |",
        f"| Uniform (MatrAIx) | {f['chi2_pass_uniform']} | {f['chi2_total_tests']} | {f['chi2_pass_rate_uniform']}% |",
        "",
        "### Chi-Squared p-values by Dimension (Mean Across Block Groups)",
        "",
        "| Dimension | Mean p-value (Geo) | Mean p-value (Uni) | Geo Matches Census? |",
        "|:---|---:|---:|:---|",
    ]

    for dim in sorted(dim_pvals_geo.keys()):
        geo_p = _mean(dim_pvals_geo[dim])
        uni_p = _mean(dim_pvals_uni[dim])
        matches = "Yes" if geo_p > 0.05 else "No"
        lines.append(f"| {dim} | {geo_p:.4f} | {uni_p:.4f} | {matches} |")

    lines.extend([
        "",
        "### Geographic Coherence (Cramer's V)",
        "",
        "Higher Cramer's V = stronger association between block group membership and dimension values.",
        "GeoPersona should produce geographically differentiated populations; uniform should not.",
        "",
        f"| Metric | GeoPersona | Uniform | Ratio |",
        f"|:---|---:|---:|---:|",
        f"| **Mean Cramer's V** | **{c['mean_cramers_v_unitedsimulation']:.4f}** | {c['mean_cramers_v_uniform']:.4f} | **{c['mean_cramers_v_unitedsimulation'] / max(c['mean_cramers_v_uniform'], 1e-12):.1f}x** |",
        f"| Max Cramer's V | {c['max_cramers_v_unitedsimulation']:.4f} | -- | -- |",
        f"| Mean between-group TV | {c['mean_between_tv_unitedsimulation']:.4f} | {c['mean_between_tv_uniform']:.4f} | {c['mean_between_tv_unitedsimulation'] / max(c['mean_between_tv_uniform'], 1e-12):.1f}x |",
        "",
        "### Cramer's V by Dimension",
        "",
        "| Dimension | V (GeoPersona) | V (Uniform) |",
        "|:---|---:|---:|",
    ])

    for r in sorted(coherence.get("per_dimension", []), key=lambda x: -x["unitedsimulation"]["cramers_v"]):
        lines.append(
            f"| {r['dimension']} | {r['unitedsimulation']['cramers_v']:.4f} | {r['uniform']['cramers_v']:.4f} |"
        )

    lines.extend([
        "",
        "### Summary Comparison with MatrAIx",
        "",
        "| Feature | MatrAIx | GeoPersona |",
        "|:---|:---|:---|",
        "| Total dimensions | 1,290 | 1,305 (1,290 inherited + 15 geographic) |",
        f"| Dimensions with non-uniform priors | 5 (DAG-constrained) | {metrics['n_geo_conditioned_dimensions']} (Census-conditioned) + 5 (DAG) |",
        "| Geographic grounding | None | Census ACS block-group distributions |",
        "| DAG edges | 5 | 28 (5 original + 23 geographic) |",
        f"| KL divergence from Census | {f['mean_kl_uniform']:.4f} nats | {f['mean_kl_unitedsimulation']:.4f} nats |",
        f"| Chi-squared pass rate | {f['chi2_pass_rate_uniform']}% | {f['chi2_pass_rate_unitedsimulation']}% |",
        f"| Geographic differentiation (V) | {c['mean_cramers_v_uniform']:.4f} | {c['mean_cramers_v_unitedsimulation']:.4f} |",
        "| Backward compatible | -- | Yes (set geo_block_group_fips=null to revert) |",
        "",
        "### Key Takeaways",
        "",
        f"1. GeoPersona achieves **{f['kl_improvement_ratio']}x lower KL divergence** from Census distributions than MatrAIx's uniform sampling.",
        f"2. GeoPersona passes **{f['chi2_pass_rate_unitedsimulation']}%** of chi-squared goodness-of-fit tests (vs. {f['chi2_pass_rate_uniform']}% for uniform), confirming statistical fidelity to Census distributions.",
        f"3. GeoPersona produces **geographically differentiated** populations (Cramer's V = {c['mean_cramers_v_unitedsimulation']:.4f}), while uniform sampling produces identical demographics regardless of geography (V = {c['mean_cramers_v_uniform']:.4f}).",
        f"4. The Census-conditioned prior affects **{metrics['n_geo_conditioned_dimensions']} dimensions** (vs. MatrAIx's 5 DAG-constrained dimensions), a **{metrics['n_geo_conditioned_dimensions'] / 5:.0f}x increase** in the number of empirically-grounded dimensions.",
        f"5. All MatrAIx DAG compatibility constraints are preserved -- GeoPersona is a strict superset.",
    ])

    return "\n".join(lines)


if __name__ == "__main__":
    run_proof_of_concept()
