# GeoPersona Validation Report

## Census-Conditioned vs. Uniform Sampling: Quantitative Comparison

- **Personas per block group**: 500
- **Block groups tested**: 12
- **Random seed**: 42
- **Geo-conditioned dimensions**: 18

## Executive Summary

Across 12 block groups and 216 dimension-level tests:

- **GeoPersona** matches Census distributions with mean KL divergence **0.0230** nats (vs. **0.6074** for uniform), a **96.2%** reduction.
- Mean total variation distance: GeoPersona **0.0380** vs. uniform **0.4291** (**91.2%** reduction).
- Chi-squared goodness-of-fit (p > 0.05): GeoPersona passes **189/216** tests vs. uniform **0/216**.
- Geographic coherence (Cramer's V): GeoPersona **0.2110** vs. uniform **0.0426** -- GeoPersona produces geographically differentiated populations.

## Distribution Fidelity

Mean divergence metrics across all tested block groups, by dimension.

| Dimension | KL(Geo) | KL(Uni) | TV(Geo) | TV(Uni) | JSD(Geo) | JSD(Uni) | Pass%(Geo) | Pass%(Uni) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| age_bracket | 0.0107 | 0.2276 | 0.0555 | 0.2513 | 0.00261 | 0.05487 | 92% | 0% |
| demo_employment_status | 0.0074 | 0.4341 | 0.0400 | 0.3565 | 0.00175 | 0.10525 | 100% | 0% |
| demo_ethnicity_broad | 0.0595 | 1.3272 | 0.0322 | 0.6688 | 0.00291 | 0.29867 | 75% | 0% |
| demo_household_income | 0.0049 | 0.2049 | 0.0328 | 0.2490 | 0.00118 | 0.05429 | 100% | 0% |
| demo_housing_status | 0.0063 | 0.4771 | 0.0331 | 0.4143 | 0.00154 | 0.11819 | 100% | 0% |
| demo_marital_status | 0.0090 | 0.4228 | 0.0491 | 0.3795 | 0.00221 | 0.10465 | 92% | 0% |
| demo_veteran_status | 0.0038 | 1.1325 | 0.0141 | 0.6900 | 0.00093 | 0.27764 | 100% | 0% |
| domain | 0.0098 | 0.7212 | 0.0522 | 0.4729 | 0.00246 | 0.20263 | 92% | 0% |
| english_proficiency | 0.0558 | 0.8782 | 0.0278 | 0.5645 | 0.00296 | 0.21478 | 67% | 0% |
| gender_identity | 0.0332 | 0.8143 | 0.0233 | 0.5773 | 0.00163 | 0.23461 | 75% | 0% |
| health_insurance_status | 0.0036 | 0.3482 | 0.0232 | 0.3317 | 0.00080 | 0.09448 | 100% | 0% |
| highest_education | 0.1289 | 0.5052 | 0.1209 | 0.3914 | 0.01744 | 0.11185 | 0% | 0% |
| lstyle_commute_mode | 0.0134 | 0.7594 | 0.0265 | 0.5135 | 0.00124 | 0.17783 | 100% | 0% |
| lstyle_device_ecosystem | 0.0031 | 0.1649 | 0.0277 | 0.2009 | 0.00077 | 0.04694 | 100% | 0% |
| lstyle_household_size | 0.0047 | 0.2676 | 0.0339 | 0.3045 | 0.00120 | 0.07407 | 83% | 0% |
| primary_language | 0.0530 | 1.5963 | 0.0276 | 0.7147 | 0.00262 | 0.34200 | 100% | 0% |
| socioeconomic_band | 0.0035 | 0.2626 | 0.0302 | 0.2928 | 0.00086 | 0.06705 | 100% | 0% |
| urbanicity | 0.0040 | 0.3888 | 0.0329 | 0.3509 | 0.00098 | 0.09945 | 100% | 0% |

## Geographic Coherence

Cramer's V measures association between block-group membership and dimension values. Higher V means the sampler produces geographically differentiated populations. Mean between-group TV measures how different the distributions are across block groups.

| Dimension | V(Geo) | V(Uni) | TV_between(Geo) | TV_between(Uni) | H_norm(Geo) | H_norm(Uni) |
|:---|---:|---:|---:|---:|---:|---:|
| age_bracket | 0.1704 | 0.0380 | 0.2447 | 0.0697 | 0.8981 | 0.9968 |
| demo_employment_status | 0.1033 | 0.0409 | 0.1402 | 0.0641 | 0.7978 | 0.9967 |
| demo_ethnicity_broad | 0.4537 | 0.0424 | 0.6030 | 0.0755 | 0.4291 | 0.9961 |
| demo_household_income | 0.2949 | 0.0402 | 0.3216 | 0.0474 | 0.8740 | 0.9977 |
| demo_housing_status | 0.1777 | 0.0425 | 0.2360 | 0.0568 | 0.7454 | 0.9972 |
| demo_marital_status | 0.1297 | 0.0441 | 0.2078 | 0.0684 | 0.7925 | 0.9966 |
| demo_veteran_status | 0.0863 | 0.0376 | 0.0462 | 0.0432 | 0.2852 | 0.9979 |
| domain | 0.2596 | 0.0503 | 0.3775 | 0.0979 | 0.7497 | 0.9940 |
| english_proficiency | 0.2250 | 0.0380 | 0.2163 | 0.0449 | 0.4351 | 0.9981 |
| gender_identity | 0.0550 | 0.0480 | 0.0425 | 0.0571 | 0.4902 | 0.9966 |
| health_insurance_status | 0.2155 | 0.0398 | 0.2290 | 0.0397 | 0.7324 | 0.9977 |
| highest_education | 0.1973 | 0.0410 | 0.3195 | 0.0680 | 0.8534 | 0.9845 |
| lstyle_commute_mode | 0.3016 | 0.0429 | 0.3691 | 0.0573 | 0.5931 | 0.9973 |
| lstyle_device_ecosystem | 0.1245 | 0.0416 | 0.1267 | 0.0503 | 0.8899 | 0.9972 |
| lstyle_household_size | 0.1404 | 0.0452 | 0.1576 | 0.0545 | 0.8408 | 0.9972 |
| primary_language | 0.2707 | 0.0442 | 0.4242 | 0.0883 | 0.3813 | 0.9952 |
| socioeconomic_band | 0.2925 | 0.0471 | 0.3263 | 0.0566 | 0.8287 | 0.9970 |
| urbanicity | 0.3005 | 0.0433 | 0.3497 | 0.0499 | 0.7617 | 0.9975 |
| **MEAN** | **0.2110** | **0.0426** | **0.2632** | **0.0605** | **0.6877** | **0.9962** |

## Per Block Group Summary

| Block Group | Mean KL(Geo) | Mean KL(Uni) | Mean TV(Geo) | Mean TV(Uni) | Chi2 Pass(Geo) | Chi2 Pass(Uni) |
|:---|---:|---:|---:|---:|---:|---:|
| college_station_tx | 0.0205 | 0.6410 | 0.0389 | 0.4554 | 15/18 | 0/18 |
| detroit_midtown | 0.0327 | 0.6307 | 0.0340 | 0.4288 | 17/18 | 0/18 |
| east_la | 0.0121 | 0.6360 | 0.0342 | 0.4192 | 17/18 | 0/18 |
| iowa_farm | 0.0291 | 0.7282 | 0.0336 | 0.4591 | 16/18 | 0/18 |
| manhattan_ues | 0.0235 | 0.6773 | 0.0401 | 0.4633 | 17/18 | 0/18 |
| miami_beach | 0.0225 | 0.4720 | 0.0394 | 0.3812 | 17/18 | 0/18 |
| navajo_nation_az | 0.0128 | 0.5922 | 0.0400 | 0.4251 | 16/18 | 0/18 |
| orange_county_ca | 0.0265 | 0.5240 | 0.0392 | 0.3999 | 13/18 | 0/18 |
| rural_mississippi | 0.0235 | 0.7212 | 0.0352 | 0.4653 | 17/18 | 0/18 |
| seattle_cap_hill | 0.0327 | 0.5752 | 0.0426 | 0.4226 | 14/18 | 0/18 |
| sf_mission | 0.0241 | 0.4960 | 0.0403 | 0.3938 | 15/18 | 0/18 |
| south_bronx | 0.0164 | 0.5949 | 0.0380 | 0.4359 | 15/18 | 0/18 |

## Methodology

### Experimental Setup

- 500 personas generated per block group per method
- Fixed random seed (42) for reproducibility
- GeoPersona: Census-conditioned priors from ACS block-group distributions + MatrAIx DAG compatibility masks
- Uniform baseline: MatrAIx-style uniform sampling with DAG constraints only

### Metrics

- **KL divergence** D_KL(Census || Empirical): How many nats of information are lost when approximating the Census distribution with the empirical distribution. Lower = better.
- **Total variation distance** TV(Census, Empirical): Maximum difference in probability assigned to any event. In [0, 1]. Lower = better.
- **Jensen-Shannon divergence**: Symmetric, bounded version of KL divergence. In [0, ln(2)]. Lower = better.
- **Chi-squared goodness-of-fit** p-value: Tests the null hypothesis that observed counts came from the Census distribution. p > 0.05 means we cannot reject the match (good).
- **Cramer's V**: Association between block-group label and dimension value. In [0, 1]. Higher = more geographic differentiation (desired for geo-conditioned dims).

## Key Findings

1. **Distribution fidelity**: GeoPersona achieves 26.4x lower KL divergence from Census distributions than uniform sampling (mean 0.0230 vs. 0.6074 nats).

2. **Statistical match**: GeoPersona passes chi-squared goodness-of-fit on 189/216 dimension-level tests (p > 0.05), compared to 0/216 for uniform sampling.

3. **Geographic coherence**: GeoPersona produces geographically differentiated populations (mean Cramer's V = 0.2110), while uniform sampling produces identical populations regardless of geography (mean V = 0.0426).

4. **Backward compatibility**: GeoPersona preserves all MatrAIx DAG compatibility constraints. Setting geo_block_group_fips=null reverts to MatrAIx uniform behaviour.

5. **Practical implication**: Uniform-sampled personas produce the same demographic profile for the Upper East Side and the Mississippi Delta. GeoPersona captures the actual Census differences between these communities.