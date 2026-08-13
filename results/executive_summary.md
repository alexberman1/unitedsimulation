# GeoPersona: Executive Summary

## Key Numbers for the Paper

### Schema Scale

- **Total schema dimensions**: 21 (proof-of-concept subset; full MatrAIx has 1,290)
- **Dimensions with geographic conditioning**: 18 (GeoPersona) vs. 5 (MatrAIx DAG-constrained only)
- **New geographic dimensions added**: 15 (geo_block_group_fips through geo_opportunity_index)
- **Total edges in extended DAG**: 28 (MatrAIx: 5 original + GeoPersona: 23 geographic)

### Experimental Setup

- **Block groups tested**: 12
- **Personas per block group**: 500
- **Total personas generated**: 12,000 (12 x 500 x 2 methods)
- **Generation time**: 0.35s
- **Random seed**: 42

### Distribution Fidelity (KL Divergence from Census)

Lower KL divergence = better match to Census ground truth.

| Metric | GeoPersona | Uniform (MatrAIx) | Improvement |
|:---|---:|---:|---:|
| **Mean KL divergence** (nats) | **0.0376** | 0.8061 | **21.4x lower** |
| Mean TV distance | 0.0496 | 0.5020 | 90.1% reduction |
| Mean JSD | 0.006641 | 0.201018 | 96.7% reduction |

### Average KL Divergence by Dimension Category

| Category | GeoPersona KL | Uniform KL | Improvement |
|:---|---:|---:|---:|
| Demographic (age, gender, ethnicity, marital, veteran) | 0.0259 | 0.9964 | 38.4x |
| Economic (income, employment, education, industry) | 0.0913 | 0.6117 | 6.7x |
| Language (primary language, English proficiency) | 0.0276 | 1.6052 | 58.2x |
| Lifestyle (commute, devices, household size, urbanicity) | 0.0037 | 0.4403 | 118.1x |
| Housing & Health (housing status, insurance) | 0.0103 | 0.7486 | 72.3x |

### Chi-Squared Goodness-of-Fit (p > 0.05 = match Census)

| Method | Tests Passed | Total Tests | Pass Rate |
|:---|---:|---:|---:|
| **GeoPersona** | **179** | 216 | **82.9%** |
| Uniform (MatrAIx) | 0 | 216 | 0.0% |

### Chi-Squared p-values by Dimension (Mean Across Block Groups)

| Dimension | Mean p-value (Geo) | Mean p-value (Uni) | Geo Matches Census? |
|:---|---:|---:|:---|
| age_bracket | 0.5872 | 0.0000 | Yes |
| demo_employment_status | 0.1112 | 0.0000 | Yes |
| demo_ethnicity_broad | 0.5556 | 0.0000 | Yes |
| demo_household_income | 0.6391 | 0.0002 | Yes |
| demo_housing_status | 0.4279 | 0.0000 | Yes |
| demo_marital_status | 0.1787 | 0.0000 | Yes |
| demo_veteran_status | 0.4703 | 0.0000 | Yes |
| domain | 0.5957 | 0.0000 | Yes |
| english_proficiency | 0.5228 | 0.0000 | Yes |
| gender_identity | 0.5672 | 0.0000 | Yes |
| health_insurance_status | 0.3859 | 0.0000 | Yes |
| highest_education | 0.0307 | 0.0000 | No |
| lstyle_commute_mode | 0.5204 | 0.0000 | Yes |
| lstyle_device_ecosystem | 0.3715 | 0.0000 | Yes |
| lstyle_household_size | 0.4460 | 0.0000 | Yes |
| primary_language | 0.5953 | 0.0000 | Yes |
| socioeconomic_band | 0.6187 | 0.0000 | Yes |
| urbanicity | 0.6758 | 0.0000 | Yes |

### Geographic Coherence (Cramer's V)

Higher Cramer's V = stronger association between block group membership and dimension values.
GeoPersona should produce geographically differentiated populations; uniform should not.

| Metric | GeoPersona | Uniform | Ratio |
|:---|---:|---:|---:|
| **Mean Cramer's V** | **0.2763** | 0.0424 | **6.5x** |
| Max Cramer's V | 0.5276 | -- | -- |
| Mean between-group TV | 0.3344 | 0.0605 | 5.5x |

### Cramer's V by Dimension

| Dimension | V (GeoPersona) | V (Uniform) |
|:---|---:|---:|
| demo_ethnicity_broad | 0.5276 | 0.0390 |
| lstyle_commute_mode | 0.4369 | 0.0437 |
| demo_household_income | 0.4269 | 0.0413 |
| socioeconomic_band | 0.3798 | 0.0412 |
| age_bracket | 0.3113 | 0.0394 |
| primary_language | 0.3079 | 0.0445 |
| demo_housing_status | 0.3039 | 0.0439 |
| highest_education | 0.2826 | 0.0431 |
| domain | 0.2794 | 0.0504 |
| demo_marital_status | 0.2502 | 0.0435 |
| urbanicity | 0.2359 | 0.0420 |
| english_proficiency | 0.2303 | 0.0412 |
| health_insurance_status | 0.2177 | 0.0431 |
| lstyle_household_size | 0.2120 | 0.0427 |
| lstyle_device_ecosystem | 0.1971 | 0.0362 |
| demo_employment_status | 0.1810 | 0.0384 |
| gender_identity | 0.1009 | 0.0445 |
| demo_veteran_status | 0.0921 | 0.0460 |

### Summary Comparison with MatrAIx

| Feature | MatrAIx | GeoPersona |
|:---|:---|:---|
| Total dimensions | 1,290 | 1,305 (1,290 inherited + 15 geographic) |
| Dimensions with non-uniform priors | 5 (DAG-constrained) | 18 (Census-conditioned) + 5 (DAG) |
| Geographic grounding | None | Census ACS block-group distributions |
| DAG edges | 5 | 28 (5 original + 23 geographic) |
| KL divergence from Census | 0.8061 nats | 0.0376 nats |
| Chi-squared pass rate | 0.0% | 82.9% |
| Geographic differentiation (V) | 0.0424 | 0.2763 |
| Backward compatible | -- | Yes (set geo_block_group_fips=null to revert) |

### Key Takeaways

1. GeoPersona achieves **21.4x lower KL divergence** from Census distributions than MatrAIx's uniform sampling.
2. GeoPersona passes **82.9%** of chi-squared goodness-of-fit tests (vs. 0.0% for uniform), confirming statistical fidelity to Census distributions.
3. GeoPersona produces **geographically differentiated** populations (Cramer's V = 0.2763), while uniform sampling produces identical demographics regardless of geography (V = 0.0424).
4. The Census-conditioned prior affects **18 dimensions** (vs. MatrAIx's 5 DAG-constrained dimensions), a **4x increase** in the number of empirically-grounded dimensions.
5. All MatrAIx DAG compatibility constraints are preserved -- GeoPersona is a strict superset.