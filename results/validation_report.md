# GeoPersona Validation Report

## Census-Conditioned vs. Uniform Sampling: Quantitative Comparison

- **Personas per block group**: 500
- **Block groups tested**: 12
- **Random seed**: 42
- **Geo-conditioned dimensions**: 18

## Executive Summary

Across 12 block groups and 216 dimension-level tests:

- **GeoPersona** matches Census distributions with mean KL divergence **0.0376** nats (vs. **0.8061** for uniform), a **95.3%** reduction.
- Mean total variation distance: GeoPersona **0.0496** vs. uniform **0.5020** (**90.1%** reduction).
- Chi-squared goodness-of-fit (p > 0.05): GeoPersona passes **179/216** tests vs. uniform **0/216**.
- Geographic coherence (Cramer's V): GeoPersona **0.2763** vs. uniform **0.0424** -- GeoPersona produces geographically differentiated populations.

## Distribution Fidelity

Mean divergence metrics across all tested block groups, by dimension.

| Dimension | KL(Geo) | KL(Uni) | TV(Geo) | TV(Uni) | JSD(Geo) | JSD(Uni) | Pass%(Geo) | Pass%(Uni) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| age_bracket | 0.0178 | 0.6657 | 0.0382 | 0.4188 | 0.00194 | 0.16252 | 100% | 0% |
| demo_employment_status | 0.1320 | 0.5617 | 0.1711 | 0.4181 | 0.03848 | 0.13829 | 25% | 0% |
| demo_ethnicity_broad | 0.0072 | 1.5836 | 0.0249 | 0.7181 | 0.00110 | 0.36922 | 92% | 0% |
| demo_household_income | 0.0022 | 0.4196 | 0.0246 | 0.3363 | 0.00056 | 0.11299 | 100% | 0% |
| demo_housing_status | 0.0165 | 0.6762 | 0.0329 | 0.4841 | 0.00172 | 0.17050 | 83% | 0% |
| demo_marital_status | 0.0722 | 0.6683 | 0.1333 | 0.4857 | 0.01549 | 0.16905 | 33% | 0% |
| demo_veteran_status | 0.0103 | 1.2352 | 0.0189 | 0.7174 | 0.00136 | 0.30592 | 92% | 0% |
| domain | 0.0253 | 0.7348 | 0.0476 | 0.4873 | 0.00266 | 0.19149 | 92% | 0% |
| english_proficiency | 0.0117 | 1.3122 | 0.0190 | 0.7090 | 0.00170 | 0.33346 | 83% | 0% |
| gender_identity | 0.0221 | 0.8294 | 0.0217 | 0.5785 | 0.00102 | 0.23713 | 100% | 0% |
| health_insurance_status | 0.0042 | 0.8210 | 0.0210 | 0.5834 | 0.00100 | 0.21112 | 92% | 0% |
| highest_education | 0.2943 | 0.8418 | 0.1816 | 0.4988 | 0.04669 | 0.20399 | 17% | 0% |
| lstyle_commute_mode | 0.0034 | 0.8617 | 0.0244 | 0.5347 | 0.00081 | 0.21758 | 100% | 0% |
| lstyle_device_ecosystem | 0.0047 | 0.2274 | 0.0376 | 0.2346 | 0.00117 | 0.06499 | 92% | 0% |
| lstyle_household_size | 0.0043 | 0.3538 | 0.0311 | 0.3524 | 0.00106 | 0.09488 | 100% | 0% |
| primary_language | 0.0435 | 1.8982 | 0.0166 | 0.7800 | 0.00150 | 0.41821 | 100% | 0% |
| socioeconomic_band | 0.0027 | 0.5008 | 0.0230 | 0.3820 | 0.00068 | 0.13516 | 92% | 0% |
| urbanicity | 0.0025 | 0.3182 | 0.0244 | 0.3168 | 0.00062 | 0.08184 | 100% | 0% |

## Geographic Coherence

Cramer's V measures association between block-group membership and dimension values. Higher V means the sampler produces geographically differentiated populations. Mean between-group TV measures how different the distributions are across block groups.

| Dimension | V(Geo) | V(Uni) | TV_between(Geo) | TV_between(Uni) | H_norm(Geo) | H_norm(Uni) |
|:---|---:|---:|---:|---:|---:|---:|
| age_bracket | 0.3113 | 0.0394 | 0.5218 | 0.0718 | 0.7172 | 0.9964 |
| demo_employment_status | 0.1810 | 0.0384 | 0.2728 | 0.0599 | 0.7458 | 0.9973 |
| demo_ethnicity_broad | 0.5276 | 0.0390 | 0.6954 | 0.0689 | 0.3169 | 0.9968 |
| demo_household_income | 0.4269 | 0.0413 | 0.4815 | 0.0488 | 0.7430 | 0.9974 |
| demo_housing_status | 0.3039 | 0.0439 | 0.3817 | 0.0590 | 0.6116 | 0.9973 |
| demo_marital_status | 0.2502 | 0.0435 | 0.3112 | 0.0688 | 0.6277 | 0.9968 |
| demo_veteran_status | 0.0921 | 0.0460 | 0.0362 | 0.0548 | 0.1913 | 0.9970 |
| domain | 0.2794 | 0.0504 | 0.4734 | 0.0973 | 0.7393 | 0.9942 |
| english_proficiency | 0.2303 | 0.0412 | 0.1234 | 0.0497 | 0.1912 | 0.9974 |
| gender_identity | 0.1009 | 0.0445 | 0.1211 | 0.0540 | 0.4798 | 0.9973 |
| health_insurance_status | 0.2177 | 0.0431 | 0.1248 | 0.0447 | 0.3913 | 0.9970 |
| highest_education | 0.2826 | 0.0431 | 0.4563 | 0.0715 | 0.6896 | 0.9847 |
| lstyle_commute_mode | 0.4369 | 0.0437 | 0.4907 | 0.0585 | 0.5244 | 0.9972 |
| lstyle_device_ecosystem | 0.1971 | 0.0362 | 0.1907 | 0.0425 | 0.8459 | 0.9980 |
| lstyle_household_size | 0.2120 | 0.0427 | 0.2341 | 0.0505 | 0.7683 | 0.9976 |
| primary_language | 0.3079 | 0.0445 | 0.3829 | 0.0892 | 0.2571 | 0.9953 |
| socioeconomic_band | 0.3798 | 0.0412 | 0.4427 | 0.0480 | 0.6869 | 0.9978 |
| urbanicity | 0.2359 | 0.0420 | 0.2780 | 0.0505 | 0.8066 | 0.9975 |
| **MEAN** | **0.2763** | **0.0424** | **0.3344** | **0.0605** | **0.5741** | **0.9963** |

## Per Block Group Summary

| Block Group | Mean KL(Geo) | Mean KL(Uni) | Mean TV(Geo) | Mean TV(Uni) | Chi2 Pass(Geo) | Chi2 Pass(Uni) |
|:---|---:|---:|---:|---:|---:|---:|
| college_station_tx | 0.0228 | 0.8508 | 0.0410 | 0.5229 | 16/18 | 0/18 |
| detroit_midtown | 0.0385 | 0.7151 | 0.0415 | 0.4832 | 16/18 | 0/18 |
| east_la | 0.0316 | 0.7628 | 0.0549 | 0.4756 | 15/18 | 0/18 |
| iowa_farm | 0.0284 | 0.8083 | 0.0550 | 0.4793 | 14/18 | 0/18 |
| manhattan_ues | 0.0347 | 0.8324 | 0.0470 | 0.5122 | 13/18 | 0/18 |
| miami_beach | 0.0244 | 0.6294 | 0.0367 | 0.4355 | 15/18 | 0/18 |
| navajo_nation_az | 0.0297 | 0.7384 | 0.0468 | 0.4965 | 15/18 | 0/18 |
| orange_county_ca | 0.0562 | 0.9231 | 0.0376 | 0.5602 | 17/18 | 0/18 |
| rural_mississippi | 0.0419 | 0.7947 | 0.0593 | 0.4810 | 15/18 | 0/18 |
| seattle_cap_hill | 0.0363 | 0.7738 | 0.0467 | 0.4980 | 15/18 | 0/18 |
| sf_mission | 0.0188 | 0.6323 | 0.0454 | 0.4380 | 14/18 | 0/18 |
| south_bronx | 0.0882 | 1.2119 | 0.0828 | 0.6414 | 14/18 | 0/18 |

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

1. **Distribution fidelity**: GeoPersona achieves 21.4x lower KL divergence from Census distributions than uniform sampling (mean 0.0376 vs. 0.8061 nats).

2. **Statistical match**: GeoPersona passes chi-squared goodness-of-fit on 179/216 dimension-level tests (p > 0.05), compared to 0/216 for uniform sampling.

3. **Geographic coherence**: GeoPersona produces geographically differentiated populations (mean Cramer's V = 0.2763), while uniform sampling produces identical populations regardless of geography (mean V = 0.0424).

4. **Backward compatibility**: GeoPersona preserves all MatrAIx DAG compatibility constraints. Setting geo_block_group_fips=null reverts to MatrAIx uniform behaviour.

5. **Practical implication**: Uniform-sampled personas produce the same demographic profile for the Upper East Side and the Mississippi Delta. GeoPersona captures the actual Census differences between these communities.