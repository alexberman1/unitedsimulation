# UnitedSim of America: How to Build 303 Million Fake AI-mericans for Unethical Research

**Wall-to-Wall Synthetic Population Generation via Census-Conditioned Attribute Sampling**

**Alex Berman**

---

## Abstract

I present UnitedSim, a system that generates geographically grounded synthetic personas for every Census block group in the United States. Starting from the American Community Survey's block-group-level demographic distributions, UnitedSim replaces the uniform categorical priors used by existing persona schemas with Census-derived priors for 18 demographically sensitive dimensions, producing synthetic people whose attributes reflect the demographic composition of their assigned neighborhood. Applied to a 1,305-dimension persona schema (a backward-compatible superset of the MatrAIx 1,290-dimension framework), UnitedSim achieves 6.5× greater geographic coherence (Cramér's V = 0.276 vs. 0.042) across 12 diverse block groups - meaning that personas placed in different neighborhoods differ in the ways that real neighborhoods differ. Marginal accuracy checks confirm consistency with Census input distributions (mean KL = 0.038 nats, 82.9% chi-squared pass rate). More importantly, I validate against Census joint distribution table B19037 (Age × Income) across all 12 block groups, first demonstrating that marginal-only sampling fails to recover cross-dimensional correlations (non-circular test, all 12 chi-squared tests fail), then showing that incorporating B19037 as a copula constraint - conditioning income sampling on age - reduces joint distribution error by 33.5% (MAD) and 46.9% (Jensen-Shannon). The system is designed to scale to all ~220,000 U.S. block groups using freely available Census API data. I release the schema, DAG specification, Census crosswalks, copula data, and generation code at https://github.com/alexberman1/unitedsimulation.

---

## 1. Introduction

Rineer et al. (2025) generated 303 million synthetic Americans at 100-meter resolution - one for every person in their Census vintage. I want to match that scale, but with 1,305 dimensions instead of 7.

The reason is simple: some of the most important research in AI safety, public health, and social policy requires experimenting on populations. Testing whether a language model discriminates by race or income demands personas that vary systematically along those dimensions (Samuel et al., 2025). Modeling how a pandemic spreads through demographically distinct neighborhoods requires synthetic populations that mirror real ones (Rineer et al., 2025). Evaluating whether a housing policy disproportionately harms low-income communities means building those communities in silico and running the experiment. Doing any of this with real people would be unethical, impractical, or both. Synthetic populations are how you do the research without the harm.

The problem is that current approaches to building synthetic people are either *geographically precise but shallow* or *attribute-rich but geographically meaningless*.

The first camp - demography and microsimulation - places people in real neighborhoods but gives them only ~7 attributes. RTI's National Synthetic Populations Dataset (Rineer et al., 2025) generates 303 million individuals with Pearson $r > 0.99$ on age, sex, race, and income, but can't tell you whether a synthetic person prefers podcasts or cable news, commutes by transit or pickup truck, or speaks Mandarin at home.

The second camp - LLM-era persona schemas - generates people with 1,000+ attributes but no grounding in reality. MatrAIx (Li et al., 2026) defines 1,290 dimensions spanning demographics, psychology, capability, behavior, and lifestyle. But analysis of the implementation reveals that only 5 of those 1,290 dimensions have any parent dependencies. The other 1,285 are sampled uniformly: `rng.choice(values)`. A persona assigned to Manhattan's Upper East Side has equal probability of being a Bengali-speaking, self-employed 13-year-old farmer as a persona assigned to the Navajo Nation. The place label is cosmetic.

UnitedSim resolves this with a simple insight: **start with the place and let it shape the person.** The U.S. Census Bureau publishes detailed demographic distributions for every block group in the country - geographic units averaging 600-3,000 people - across 91 summary tables and 1,447+ variables. By using these distributions as sampling priors instead of uniform distributions, I can generate personas whose demographic profiles reflect the actual composition of their assigned geography. A synthetic person placed in East LA will probably speak Spanish. A synthetic person placed in College Station, Texas will probably be young and broke. A synthetic person placed on the Upper East Side will probably be rich and White. Not because I encoded these stereotypes, but because the Census data says so.

I make three contributions:

1. **A geographically extended persona schema.** 15 geographic dimensions augment a 1,290-dimension base into a 1,305-dimension backward-compatible superset with a 36-edge DAG rooted at `geo_block_group_fips`.

2. **Census-conditioned attribute sampling.** I replace the uniform prior $\pi_i(v)$ with a Census-derived geographic prior $\pi_i(v; \textit{geo})$ for 18 demographically sensitive dimensions, constructing crosswalks between Census ACS categories and schema values via proportional splitting.

3. **Empirical validation with copula constraints.** I confirm marginal accuracy against Census input distributions (21.4× KL improvement, 82.9% chi-squared pass rate) as a consistency check, then validate against Census joint distribution table B19037. I first show that marginal-only sampling fails the non-circular joint test (0/12 chi-squared pass), then demonstrate that a copula constraint - conditioning income on age via B19037 - reduces joint distribution error by 33.5% MAD and 46.9% JS divergence.

---

## 2. Related Work

### 2.1 Traditional Synthetic Populations

The generation of geographically grounded synthetic populations has a decades-long history in demography, transportation planning, and epidemiological modeling. The dominant paradigm combines Iterative Proportional Fitting (IPF) with Census microdata to produce populations that match known marginal distributions at fine geographic resolutions.

Rineer et al. (2025) present the most comprehensive recent effort: the RTI National Synthetic Populations Dataset, which generates 120 million households and 303 million individuals placed at 100-meter resolution within Census block groups. Their 12-step hierarchical pipeline achieves Pearson $r > 0.99$ for most demographic categories. However, the generated individuals carry only approximately 7 attributes. The resulting populations are demographically precise but behaviorally empty - they cannot represent preferences, capabilities, personality traits, or interaction patterns.

Chapuis et al. (2022) provide a systematic review of 191 agent-based social simulation models, finding that **62% use random functions for agent attribute assignment** and only 12.57% employ proper synthetic reconstruction methods. Over 55% lack empirical data grounding entirely. This disconnect between methodological capability and practical implementation motivates this work: even richly specified persona schemas default to random assignment when implementation is easier than calibration.

### 2.2 LLM-Era Persona Generation

The emergence of large language models has catalyzed richly multidimensional persona schemas designed to condition LLM behavior and evaluation.

**MatrAIx** (Li et al., 2026) defines 1,290 categorical dimensions and claims a combinatorial space of 8.3 billion behavioral profiles. The paper describes a DAG-based generation process (their Equation 3):

$$p_\theta(X_i = v \mid x_{\text{Pa}(i)}) \propto \pi_i(v) \cdot r_i(v; x_{\text{Pa}(i)}) \cdot m_i(v; x_{\text{Pa}(i)})$$

However, analysis of the implementation reveals that **only 5 of the 1,290 dimensions have implemented parent dependencies**: `life_stage` depends on `age_bracket`; `seniority` depends on `life_stage` and `age_bracket`; `years_experience` depends on `age_bracket` and `seniority`; `highest_education` depends on `age_bracket` and `life_stage`; and `english_proficiency` has a soft dependency on `primary_language`. The remaining 1,285 dimensions are sampled uniformly via `rng.choice(values)` with no conditioning whatsoever. The 10-category `region` dimension has zero downstream edges in the implemented DAG.

**Persona-Hub** (Ge et al., 2024) automatically curates approximately 1 billion personas from web text. The scale is impressive, but the lack of schema structure means there is no mechanism for validating against ground-truth demographics. Geographic grounding is absent.

**PersonaGym** (Samuel et al., 2025) provides a dynamic evaluation framework finding that increased model size does not necessarily enhance persona agent capabilities - GPT-4.1 achieved the same PersonaScore as LLaMA-3-8b. This underscores that *persona specification* quality constrains performance at least as much as *model* quality.

### 2.3 Bridging the Gap

The two streams - geographically grounded but attribute-sparse populations, and attribute-rich but geographically floating personas - have remained disconnected. UnitedSim connects the two by taking a rich multidimensional persona schema (1,290+ dimensions) and grounding it in real U.S. geography at the Census block group level. This approach inherits the geographic precision of the demography tradition and the attribute richness of the LLM tradition, while requiring neither the computational expense of IPF-based microsimulation nor the data collection burden of human-grounded corpora.

---

## 3. Method

### 3.1 Overview

UnitedSim's generation pipeline proceeds from geography to person. Given an input address or Census block group FIPS code, the system (1) resolves the input to a 12-digit block group FIPS identifier, (2) retrieves empirical demographic distributions from the ACS for that block group, (3) samples persona attributes using Census-derived priors in place of uniform priors, and (4) applies compatibility masks to enforce logical consistency. The output is a 1,305-dimensional persona vector.

### 3.2 Geographic Enrichment Layer

**Block group resolution.** Every input is resolved to a Census block group, the finest geographic unit for which the ACS publishes detailed tabulations. Block groups typically contain 600-3,000 people and nest within Census tracts, which nest within counties and states. The 12-digit FIPS code encodes this hierarchy: digits 1-2 identify the state, 3-5 the county, 6-11 the tract, and digit 12 the block group. When the input is an address, I geocode it to coordinates and perform a point-in-polygon lookup against TIGER/Line block group boundaries.

**Census data retrieval.** For each block group, I retrieve empirical distributions from 15 ACS summary tables:

| Census Table | Title | Target Dimension |
|:---|:---|:---|
| B01001 | Sex by Age | `age_bracket`, `gender_identity` |
| B03002 | Hispanic/Latino Origin by Race | `demo_ethnicity_broad` |
| B15003 | Educational Attainment (25+) | `highest_education` |
| B19001 | Household Income | `socioeconomic_band`, `demo_household_income` |
| B23025 | Employment Status (16+) | `demo_employment_status` |
| C24030 | Sex by Industry | `domain` |
| B08301 | Means of Transportation to Work | `lstyle_commute_mode` |
| B16001 | Language Spoken at Home | `primary_language`, `english_proficiency` |
| B25003 | Housing Tenure | `demo_housing_status` |
| B12001 | Marital Status (15+) | `demo_marital_status` |
| B27001 | Health Insurance by Sex by Age | `health_insurance_status` |
| B21001 | Veteran Status (18+) | `demo_veteran_status` |
| B28001 | Types of Computers in Household | `lstyle_device_ecosystem` |
| B11001 | Household Type | `lstyle_household_size` |
| C16001 | Language Spoken at Home (detail) | `primary_language` |

**Supplementary data sources.** Beyond Census tabulations, I enrich each block group with contextual data from additional federal datasets: EPA Smart Location Database (walkability), USDA Food Access Research Atlas (food desert status), FCC Broadband Data Collection (broadband availability), EPA EJScreen (air quality), FEMA National Risk Index (flood risk), and the Opportunity Atlas (Chetty & Hendren, 2018). These populate deterministic geographic context dimensions rather than serving as sampling priors.

### 3.3 Extended Persona Schema

UnitedSim's schema comprises 1,305 dimensions: all 1,290 from the base schema, preserved with identical identifiers and value sets, plus 15 new geographic dimensions:

**Geographic: Location** (3 dims). `geo_address`, `geo_latitude`, `geo_longitude` - the physical placement of the persona within the block group, derived by sampling a point within the block group polygon and reverse geocoding.

**Geographic: Administrative** (5 dims). `geo_block_group_fips`, `geo_tract_fips`, `geo_county_fips`, `geo_state_fips`, `geo_cbsa_code` - the Census geographic hierarchy, deterministically derived from the block group FIPS code.

**Geographic: Context** (4 dims). `geo_urban_rural`, `geo_walkability_index`, `geo_food_desert`, `geo_broadband_mbps` - contextual characteristics of the geographic area.

**Geographic: Environment** (3 dims). `geo_air_quality`, `geo_flood_risk`, `geo_opportunity_index` - environmental and socioeconomic context.

The schema is a strict superset: setting `geo_block_group_fips = null` disables all geographic conditioning and reverts to uniform sampling, ensuring full backward compatibility.

### 3.4 Census-Conditioned DAG Sampling

**Mathematical formulation.** UnitedSim preserves the factorized generation model:

$$p_\theta(\mathbf{x}) = \prod_{i=1}^{d} p_\theta(x_i \mid x_{\text{Pa}(i)})$$

$$p_\theta(X_i = v \mid x_{\text{Pa}(i)}) \propto \pi_i(v; \textit{geo}) \cdot r_i(v; x_{\text{Pa}(i)}) \cdot m_i(v; x_{\text{Pa}(i)}) \tag{1}$$

The critical modification is the replacement of the uniform prior $\pi_i(v) = 1 / |V_i|$ with a Census-derived geographic prior:

$$\pi_i(v; \textit{geo}) = \frac{\text{Census\_count}(v, \text{block\_group})}{\text{Census\_total}(\text{block\_group})} \tag{2}$$

When `geo_block_group_fips` is null, $\pi_i(v; \textit{geo})$ reverts to $1/|V_i|$, recovering baseline behavior. The binary compatibility mask $m_i$ is applied *after* the geographic prior: if a value is masked to 0 by a compatibility constraint (e.g., a 5-year-old cannot have a Doctorate), it cannot be sampled regardless of its Census-derived prior.

**Extended DAG.** UnitedSim's DAG contains 36 directed edges, compared to the base schema's 5:

| Edge Type | Count | Description |
|:---|---:|:---|
| Hard constraint (inherited) | 5 | `age_bracket` → `life_stage` → `seniority` → `years_experience`; `age_bracket`, `life_stage` → `highest_education`; `primary_language` → `english_proficiency` |
| Deterministic derivation | 5 | FIPS hierarchy derivation |
| Supplementary data lookup | 7 | Contextual and environmental dimensions |
| Prior conditioning | 18 | Census ACS distributions replacing uniform priors |
| Copula constraint | 1 | `age_bracket` → `demo_household_income` via B19037 joint table |
| **Total** | **36** (unique edges) | *Some dimensions receive edges from multiple categories (e.g., `highest_education` gets both a Census prior and a hard constraint)* |

**Seven-phase generation order:**

*Phase 1: Geographic root.* `geo_block_group_fips` is either provided as input or sampled proportional to block group population.

*Phase 2: Geographic hierarchy.* `geo_tract_fips`, `geo_county_fips`, `geo_state_fips`, and `geo_cbsa_code` are deterministically derived from the FIPS code.

*Phase 3: Geographic context.* `geo_urban_rural`, walkability, food desert, broadband, air quality, flood risk, and opportunity index are looked up from supplementary data. No sampling.

*Phase 4: Address placement.* `geo_latitude` and `geo_longitude` are sampled uniformly within the block group polygon. `geo_address` is obtained by reverse geocoding.

*Phase 5: Census-conditioned constrained chain.* The five constrained dimensions are sampled in order, but `age_bracket` and `highest_education` now receive Census-derived priors from B01001 and B15003 before compatibility masks are applied.

*Phase 5b: Copula-constrained joint dimensions.* When Census joint distribution tables are available, dimensions involved in known cross-dimensional correlations are sampled conditional on already-sampled parent dimensions. Currently, `demo_household_income` is sampled from the conditional distribution $P(\text{income} \mid \text{age group})$ derived from B19037 (Age of Householder × Household Income), rather than from the marginal income distribution. This captures the age-income correlation that marginal-only sampling misses.

*Phase 6: Census-conditioned remaining.* The remaining Census-conditioned dimensions are sampled using their respective Census-derived priors: `gender_identity`, `demo_ethnicity_broad`, `socioeconomic_band`, `demo_employment_status`, `domain`, `lstyle_commute_mode`, `primary_language`, `english_proficiency`, `demo_housing_status`, `demo_marital_status`, `health_insurance_status`, `demo_veteran_status`, `lstyle_device_ecosystem`, `lstyle_household_size`, and `urbanicity`.

*Phase 7: Unconditioned remaining.* All other dimensions (1,269 of 1,305) are sampled uniformly from their value sets.

### 3.5 Value Crosswalks

Census categories and schema dimension values do not always align one-to-one. I handle mismatches through three crosswalk strategies:

**Direct mapping.** When a Census variable maps to a single schema value. Example: B25003_003E (renter-occupied housing units) maps directly to `demo_housing_status = "Renting"`.

**Aggregation.** When multiple Census variables map to a single schema value. Example: `age_bracket = "18-24"` aggregates 8 Census variables from B01001 (4 male + 4 female age groups).

**Proportional splitting.** When a Census category must be distributed across multiple schema values. Example: Census reports B03002_006E (Asian alone) without distinguishing East Asian, South Asian, and Southeast Asian. I apply national subgroup proportions from detailed Census tables (B02015) to split: approximately 50% East Asian, 30% South Asian, 20% Southeast Asian. Similarly, Census does not distinguish non-binary gender identities; I allocate a fixed prior of 2% (combined) based on population survey estimates (Pew Research Center, 2022; Wilson & Meyer, 2021).

Where Census category boundaries do not align with schema value boundaries (e.g., Census reports ages 10-14 but the schema splits at 13), I apply proportional interpolation assuming uniform distribution within the Census category.

All crosswalks are specified declaratively in a machine-readable JSON mapping file, enabling independent auditing and extension.

---

## 4. Experimental Setup

### 4.1 Block Group Selection

I selected 12 Census block groups spanning maximal demographic, geographic, and socioeconomic diversity:

**Table 1.** Selected block groups.

| Block Group | FIPS | Geography | Key Characteristics |
|:---|:---|:---|:---|
| Manhattan UES | 360610150012 | New York, NY | Dense urban, high income, predominantly White |
| South Bronx | 360050063015 | New York, NY | Dense urban, low income, predominantly Black |
| East LA | 060375311013 | Los Angeles, CA | Urban, working-class, predominantly Hispanic |
| SF Mission | 060750208012 | San Francisco, CA | Urban, mixed income, gentrifying |
| Seattle Cap Hill | 530330066003 | Seattle, WA | Urban, young professionals, tech-heavy |
| Orange County CA | 060590626148 | Orange County, CA | Student housing, low income, young |
| Miami Beach | 120860044041 | Miami, FL | Urban, tourism economy, multilingual |
| College Station TX | 480410013034 | College Station, TX | College town, young, student-heavy |
| Detroit Midtown | 261635202001 | Detroit, MI | Urban, revitalizing, predominantly Black |
| Rural Mississippi | 281199501001 | Quitman Co., MS | Rural, low income, predominantly Black |
| Iowa Farm | 191517802001 | Pocahontas Co., IA | Rural, agricultural, predominantly White |
| Navajo Nation AZ | 040019440001 | Apache Co., AZ | Remote/rural, Indigenous, low income |

### 4.2 Generation Protocol

For each of the 12 block groups, I generated 500 personas using each of two methods:

1. **UnitedSim** (Census-conditioned): Sampling with Census-derived priors for 18 dimensions, plus compatibility masks for 5 constrained dimensions.
2. **Uniform baseline**: Sampling all dimensions uniformly from their value sets, with only the 5 compatibility masks applied. This reproduces the actual implementation of systems like MatrAIx for 1,285 of 1,290 dimensions.

Total: 12,000 personas (12 block groups × 500 personas × 2 methods). The non-circular joint validation (Section 5.4) uses a separate, larger sample of 1,000 personas per block group for increased statistical power. All experiments used random seed 42 for reproducibility.

### 4.3 Metrics

I evaluate along four axes:

**Marginal distribution fidelity.** For each of the 18 Census-conditioned dimensions, I compute KL divergence, total variation distance, and Jensen-Shannon divergence between the Census ground-truth marginal distribution and the empirical distribution of generated personas.

**Statistical significance.** Chi-squared goodness-of-fit tests on each dimension × block group combination, testing the null hypothesis that the observed persona counts were drawn from the Census distribution ($\alpha = 0.05$).

**Geographic coherence.** Cramér's V between block group membership and dimension values across all 6,000 personas (per method). Higher V indicates the method produces populations whose demographic profiles meaningfully vary across geographies.

**Joint distribution validation.** I compare generated persona attribute distributions against Census joint distribution tables - specifically B19037 (Age of Householder × Household Income). I report two conditions: (1) *marginal-only* sampling, where B19037 is held out and never used as input (non-circular validation), and (2) *copula-constrained* sampling, where B19037's conditional $P(\text{income} \mid \text{age})$ is used as a sampling constraint. Comparing the two conditions quantifies the improvement from copula constraints and demonstrates that the architecture supports joint distribution modeling.

---

## 5. Results

### 5.1 Marginal Distribution Fidelity

Sections 5.1-5.3 measure how well the generated marginal distributions match the Census marginal distributions used as sampling inputs. These are consistency checks - if UnitedSim is sampling from the Census prior correctly, the generated marginals *should* match. They confirm the implementation works but do not constitute independent validation. Section 5.4 provides the non-circular test.

Table 2 reports mean divergence metrics across all 12 block groups, by dimension.

**Table 2.** Marginal distribution fidelity: mean KL divergence (nats), total variation distance, and Jensen-Shannon divergence from Census input distributions. Lower is better.

| Dimension | KL (US) | KL (Uni) | TV (US) | TV (Uni) | JSD (US) | JSD (Uni) |
|:---|---:|---:|---:|---:|---:|---:|
| age_bracket | 0.0178 | 0.6657 | 0.0382 | 0.4188 | 0.00194 | 0.16252 |
| gender_identity | 0.0221 | 0.8294 | 0.0217 | 0.5785 | 0.00102 | 0.23713 |
| demo_ethnicity_broad | 0.0072 | 1.5836 | 0.0249 | 0.7181 | 0.00110 | 0.36922 |
| highest_education | 0.2943 | 0.8418 | 0.1816 | 0.4988 | 0.04669 | 0.20399 |
| socioeconomic_band | 0.0027 | 0.5008 | 0.0230 | 0.3820 | 0.00068 | 0.13516 |
| demo_employment_status | 0.1320 | 0.5617 | 0.1711 | 0.4181 | 0.03848 | 0.13829 |
| domain | 0.0253 | 0.7348 | 0.0476 | 0.4873 | 0.00266 | 0.19149 |
| lstyle_commute_mode | 0.0034 | 0.8617 | 0.0244 | 0.5347 | 0.00081 | 0.21758 |
| primary_language | 0.0435 | 1.8982 | 0.0166 | 0.7800 | 0.00150 | 0.41821 |
| english_proficiency | 0.0117 | 1.3122 | 0.0190 | 0.7090 | 0.00170 | 0.33346 |
| demo_housing_status | 0.0165 | 0.6762 | 0.0329 | 0.4841 | 0.00172 | 0.17050 |
| demo_marital_status | 0.0722 | 0.6683 | 0.1333 | 0.4857 | 0.01549 | 0.16905 |
| health_insurance_status | 0.0042 | 0.8210 | 0.0210 | 0.5834 | 0.00100 | 0.21112 |
| demo_veteran_status | 0.0103 | 1.2352 | 0.0189 | 0.7174 | 0.00136 | 0.30592 |
| lstyle_device_ecosystem | 0.0047 | 0.2274 | 0.0376 | 0.2346 | 0.00117 | 0.06499 |
| demo_household_income | 0.0022 | 0.4196 | 0.0246 | 0.3363 | 0.00056 | 0.11299 |
| lstyle_household_size | 0.0043 | 0.3538 | 0.0311 | 0.3524 | 0.00106 | 0.09488 |
| urbanicity | 0.0025 | 0.3182 | 0.0244 | 0.3168 | 0.00062 | 0.08184 |
| **Mean** | **0.0376** | **0.8061** | **0.0496** | **0.5020** | **0.00664** | **0.20102** |

UnitedSim achieves a mean KL divergence of 0.0376 nats from Census marginal distributions, compared to 0.8061 nats for uniform sampling - a **21.4× reduction**. The improvement is consistent across all 18 dimensions, with the largest absolute gains on dimensions where uniform sampling is most distortive: `primary_language` (0.044 vs. 1.898), `demo_ethnicity_broad` (0.007 vs. 1.584), and `english_proficiency` (0.012 vs. 1.312). Total variation distance is reduced by 90.1% and Jensen-Shannon divergence by 96.7%.

Two dimensions show elevated residual KL divergence. `highest_education` (0.2943 nats) is affected by Census table B15003 covering only the population aged 25+, while the schema includes personas under 25 whose education is constrained by compatibility masks rather than Census data. `demo_employment_status` (0.1320 nats) reflects the interaction between Census employment distributions (population 16+) and the mask restricting children to "Student" status. Both are crosswalk artifacts, not fundamental limitations.

### 5.2 Statistical Significance

**Table 3.** Chi-squared goodness-of-fit pass rates ($p > 0.05$). A passing test indicates the generated distribution is statistically indistinguishable from the Census distribution.

| Method | Tests Passed | Total Tests | Pass Rate |
|:---|---:|---:|---:|
| **UnitedSim** | **179** | 216 | **82.9%** |
| Uniform | 0 | 216 | 0.0% |

UnitedSim passes 179 of 216 chi-squared tests (82.9%). The uniform baseline passes zero. This is not surprising - it would be surprising if uniform sampling *ever* matched Census distributions - but it establishes the baseline rigorously.

**Table 4.** Mean chi-squared $p$-values by dimension, averaged across 12 block groups.

| Dimension | Mean $p$ (US) | Mean $p$ (Uni) | Pass Rate (US) |
|:---|---:|---:|---:|
| urbanicity | 0.6758 | 0.0000 | 100% |
| demo_household_income | 0.6391 | 0.0002 | 100% |
| socioeconomic_band | 0.6187 | 0.0000 | 92% |
| domain | 0.5957 | 0.0000 | 92% |
| primary_language | 0.5953 | 0.0000 | 100% |
| age_bracket | 0.5872 | 0.0000 | 100% |
| gender_identity | 0.5672 | 0.0000 | 100% |
| demo_ethnicity_broad | 0.5556 | 0.0000 | 92% |
| english_proficiency | 0.5228 | 0.0000 | 83% |
| lstyle_commute_mode | 0.5204 | 0.0000 | 100% |
| demo_veteran_status | 0.4703 | 0.0000 | 92% |
| lstyle_household_size | 0.4460 | 0.0000 | 100% |
| demo_housing_status | 0.4279 | 0.0000 | 83% |
| health_insurance_status | 0.3859 | 0.0000 | 92% |
| lstyle_device_ecosystem | 0.3715 | 0.0000 | 92% |
| demo_marital_status | 0.1787 | 0.0000 | 33% |
| demo_employment_status | 0.1112 | 0.0000 | 25% |
| highest_education | 0.0307 | 0.0000 | 17% |

Fifteen of 18 dimensions have mean $p$-values above 0.35. Three show weaker fits: `demo_marital_status`, `demo_employment_status`, and `highest_education` - the dimensions most affected by interactions between Census priors (which cover age-restricted universes) and compatibility masks (which constrain values for young personas).

### 5.3 Geographic Coherence

**Table 5.** Cramér's V between block group membership and dimension values. Higher V indicates greater geographic differentiation.

| Dimension | V (US) | V (Uni) | Ratio |
|:---|---:|---:|---:|
| demo_ethnicity_broad | 0.5276 | 0.0390 | 13.5 |
| lstyle_commute_mode | 0.4369 | 0.0437 | 10.0 |
| demo_household_income | 0.4269 | 0.0413 | 10.3 |
| socioeconomic_band | 0.3798 | 0.0412 | 9.2 |
| age_bracket | 0.3113 | 0.0394 | 7.9 |
| primary_language | 0.3079 | 0.0445 | 6.9 |
| demo_housing_status | 0.3039 | 0.0439 | 6.9 |
| highest_education | 0.2826 | 0.0431 | 6.6 |
| domain | 0.2794 | 0.0504 | 5.5 |
| demo_marital_status | 0.2502 | 0.0435 | 5.8 |
| urbanicity | 0.2359 | 0.0420 | 5.6 |
| english_proficiency | 0.2303 | 0.0412 | 5.6 |
| health_insurance_status | 0.2177 | 0.0431 | 5.1 |
| lstyle_household_size | 0.2120 | 0.0427 | 5.0 |
| lstyle_device_ecosystem | 0.1971 | 0.0362 | 5.4 |
| demo_employment_status | 0.1810 | 0.0384 | 4.7 |
| gender_identity | 0.1009 | 0.0445 | 2.3 |
| demo_veteran_status | 0.0921 | 0.0460 | 2.0 |
| **Mean** | **0.2763** | **0.0424** | **6.5** |

UnitedSim produces a mean Cramér's V of 0.2763, compared to 0.0424 for uniform sampling - a **6.5× increase** in geographic coherence. The largest differentiation appears for `demo_ethnicity_broad` ($V = 0.528$), reflecting substantial racial and ethnic variation across the 12 block groups (from 96% Indigenous in the Navajo Nation to 100% Hispanic in East LA to predominantly White in Iowa).

### 5.4 Joint Distribution Validation

Sections 5.1-5.3 confirm that UnitedSim samples from Census marginals correctly - a necessary sanity check. The stronger question is whether the generated population captures cross-dimensional correlations.

I test this using table B19037 (Age of Householder by Household Income in the Past 12 Months), which cross-tabulates age groups against 16 income brackets. I report two conditions: (1) *marginal-only* sampling, where B01001 (age) and B19001 (income) are used as separate marginal inputs and B19037 is never seen by the sampler, and (2) *copula-constrained* sampling, where the conditional distribution $P(\text{income} \mid \text{age group})$ derived from B19037 replaces the marginal income prior. Condition (1) is a non-circular validation: the sampler cannot pass it tautologically. Condition (2) demonstrates the copula constraint architecture.

**Protocol.** For each of all 12 block groups, I generate 1,000 UnitedSim personas under each condition, then cross-tabulate `age_bracket` × `demo_household_income`. I use a 4 × 5 grid: four age bins (Under 25, 25-44, 45-64, 65+) collapsed from the schema's finer age brackets, crossed with five income bands matching the schema's `demo_household_income` values, yielding 20 joint cells. I compare against the B19037 joint distribution for the same block group, computing mean absolute deviation per cell (MAD), Jensen-Shannon divergence (JS), and a chi-squared goodness-of-fit test ($df = 19$, critical value 30.14 at $\alpha = 0.05$).

**Table 6a.** Marginal-only joint validation: Age × Income (B19037, held-out). Sorted by MAD.

| Block Group | Census HH | MAD | JS | $\chi^2$ | Largest Cell Deviation |
|:---|---:|---:|---:|---:|:---|
| College Station TX | 844 | 0.026 | 0.103 | 276.8 | Under 25 × $50k-100k: +16.6 pp |
| Manhattan UES | 549 | 0.032 | 0.117 | 723.3 | 45-64 × $100k-200k: +7.0 pp |
| Detroit Midtown | 496 | 0.032 | 0.130 | 243.3 | 25-44 × $200k+: +10.1 pp |
| Miami Beach | 275 | 0.036 | 0.138 | 346.6 | 65+ × $25k-50k: -8.7 pp |
| Iowa Farm | 601 | 0.041 | 0.149 | 683.8 | Under 25 × $25k-50k: -8.2 pp |
| Rural Mississippi | 413 | 0.045 | 0.191 | 271.6 | Under 25 × <$25k: +9.4 pp |
| SF Mission | 560 | 0.046 | 0.207 | 478.3 | 45-64 × $50k-100k: -13.8 pp |
| Seattle Cap Hill | 623 | 0.046 | 0.143 | 1122.7 | 25-44 × $200k+: +27.2 pp |
| Navajo Nation AZ | 411 | 0.051 | 0.226 | 1059.4 | 65+ × $25k-50k: -21.0 pp |
| East LA | 405 | 0.056 | 0.249 | 822.3 | 25-44 × $100k-200k: +19.7 pp |
| South Bronx | 75 | 0.077 | 0.448 | 626.9 | 25-44 × $50k-100k: -40.0 pp |
| Orange County CA | 39 | 0.094 | 0.574 | 878.0 | Under 25 × <$25k: +92.0 pp |
| **Average** |  -  | **0.048** | **0.223** | **627.7** |  -  |

All 12 chi-squared tests fail ($p \ll 0.05$). This is the point: the non-circular test *can* fail, and it does. A circular test - measuring marginals against the same marginals used as input - could never fail. The joint test proves the validation is real and quantifies the cost of independence sampling: per-cell MAD averaging 4.8 percentage points.

**Table 6b.** Copula-constrained joint validation: Age × Income (B19037 used as copula input). Sorted by MAD.

| Block Group | Census HH | MAD | JS | $\chi^2$ | Largest Cell Deviation |
|:---|---:|---:|---:|---:|:---|
| College Station TX | 844 | 0.005 | 0.007 | 16.5 | 25-44 × $25k-50k: -3.2 pp |
| Detroit Midtown | 496 | 0.007 | 0.007 | 44.8 | Under 25 × <$25k: +5.2 pp |
| Seattle Cap Hill | 623 | 0.015 | 0.023 | 296.5 | Under 25 × $25k-50k: +8.2 pp |
| Miami Beach | 275 | 0.016 | 0.031 | 82.9 | 25-44 × $50k-100k: +5.8 pp |
| Manhattan UES | 549 | 0.018 | 0.060 | 63.7 | 65+ × $200k+: -4.8 pp |
| Iowa Farm | 601 | 0.023 | 0.040 | 514.1 | Under 25 × $25k-50k: +18.9 pp |
| SF Mission | 560 | 0.029 | 0.054 | 743.1 | Under 25 × $200k+: +12.5 pp |
| Rural Mississippi | 413 | 0.037 | 0.094 | 1696.9 | Under 25 × $25k-50k: +37.1 pp |
| East LA | 405 | 0.041 | 0.105 | 1530.5 | Under 25 × $100k-200k: +25.9 pp |
| Navajo Nation AZ | 411 | 0.043 | 0.159 | 17698.8 | Under 25 × $25k-50k: +35.7 pp |
| South Bronx | 75 | 0.059 | 0.267 | 346.8 | 25-44 × $25k-50k: -36.9 pp |
| Orange County CA | 39 | 0.094 | 0.574 | 878.0 | 25-44 × <$25k: -93.7 pp |
| **Average** |  -  | **0.032** | **0.118** | **1992.7** |  -  |

The copula constraint reduces mean MAD by **33.5%** (0.048 → 0.032) and mean JS by **46.9%** (0.223 → 0.118). One block group (College Station TX) now passes the chi-squared test. The improvement is concentrated in block groups with strong age-income correlations: Seattle Capitol Hill improves 68.2% (from over-generating high-income young households to correctly matching the age-conditional income pattern), Detroit Midtown 78.5%, College Station TX 80.4%.

**Interpretation.** The marginal-only condition demonstrates the cost of independence sampling: without the copula constraint, the sampler applies the neighborhood-wide income distribution equally to all age groups, systematically over-generating high-income young households in affluent areas. The copula condition shows that incorporating a single Census joint table - a straightforward engineering change - captures the age-income correlation and substantially improves joint distribution fidelity.

Three block groups (Navajo Nation AZ, Rural Mississippi, East LA) show inflated chi-squared statistics despite improved MAD because their B19037 data is concentrated in a few cells, creating sharp expected values that amplify small discrepancies. Orange County CA shows no improvement because it has only 39 households, nearly all in one cell - the copula conditional defaults to uniform where the underlying Census counts are too sparse.

A consistent residual pattern remains: the "Under 25" row shows the largest deviations because B19037 measures *age of householder* (few under-25 householders in most neighborhoods), while UnitedSim's age distribution comes from general population table B01001. This universe mismatch inflates the error in young-householder cells specifically and is inherent to the data source rather than the method. Additional Census joint tables (B15002: Sex × Education, B16004: Age × Language × English Proficiency, B27010: Insurance × Age) are available for extending the copula approach to other dimension pairs.

### 5.5 Per-Block-Group Analysis

**Table 7.** Per-block-group marginal summary statistics.

| Block Group | KL (US) | KL (Uni) | TV (US) | TV (Uni) | Chi-sq Pass (US) | Chi-sq Pass (Uni) |
|:---|---:|---:|---:|---:|:---|:---|
| SF Mission | 0.0188 | 0.6323 | 0.0454 | 0.4380 | 14/18 | 0/18 |
| College Station TX | 0.0228 | 0.8508 | 0.0410 | 0.5229 | 16/18 | 0/18 |
| Miami Beach | 0.0244 | 0.6294 | 0.0367 | 0.4355 | 15/18 | 0/18 |
| Iowa Farm | 0.0284 | 0.8083 | 0.0550 | 0.4793 | 14/18 | 0/18 |
| Navajo Nation AZ | 0.0297 | 0.7384 | 0.0468 | 0.4965 | 15/18 | 0/18 |
| East LA | 0.0316 | 0.7628 | 0.0549 | 0.4756 | 15/18 | 0/18 |
| Manhattan UES | 0.0347 | 0.8324 | 0.0470 | 0.5122 | 13/18 | 0/18 |
| Seattle Cap Hill | 0.0363 | 0.7738 | 0.0467 | 0.4980 | 15/18 | 0/18 |
| Detroit Midtown | 0.0385 | 0.7151 | 0.0415 | 0.4832 | 16/18 | 0/18 |
| Rural Mississippi | 0.0419 | 0.7947 | 0.0593 | 0.4810 | 15/18 | 0/18 |
| Orange County CA | 0.0562 | 0.9231 | 0.0376 | 0.5602 | 17/18 | 0/18 |
| South Bronx | 0.0882 | 1.2119 | 0.0828 | 0.6414 | 14/18 | 0/18 |

UnitedSim's KL divergence ranges from 0.019 (SF Mission) to 0.088 (South Bronx), indicating consistent performance regardless of the demographic character of the block group. The South Bronx's higher KL reflects the interaction between its distinctive demographic profile and compatibility masks for employment, marital status, and education.

### 5.6 Qualitative Examples

**Manhattan Upper East Side.** A representative UnitedSim persona: a 55-64-year-old woman, White/European, high income, full-time employed in Finance, Bachelor's degree, commutes by car, English-speaking, renting, single, comprehensive health insurance, dense urban.

The uniform sampler produces for the same block group: a 13-17-year-old non-binary student, Black/African, high income, self-employed in Agriculture, secondary education, Bengali-speaking with basic English proficiency, *married*, rural setting. A married, Bengali-speaking, self-employed 13-year-old farmer assigned to Manhattan's Upper East Side is not a plausible persona for this or any neighborhood.

**Navajo Nation, AZ.** UnitedSim: a 25-34-year-old Indigenous woman, low income, homemaker, some college, commutes by car, large household (5+ people), uninsured, small-town/rural. The uniform sampler produces: a 55-64-year-old Multiracial gig worker in Business Management, Master's degree, commutes by bicycle, Swahili-speaking, military family. A Swahili-speaking, bicycle-commuting gig worker in the Navajo Nation reveals uniform sampling's fundamental inability to generate geographically coherent personas.

---

## 6. Discussion

### 6.1 What Works and Why

Census-conditioned sampling works because geographic distributions are not uniform. Real neighborhoods exhibit highly skewed demographic profiles. Manhattan's UES block group is 93% White with median household income exceeding $130,000. The Navajo Nation block group is 96% Indigenous with median income below $30,000. Uniform sampling assigns equal probability to each category, destroying these signatures.

Moreover, Census block group distributions implicitly capture some joint structure. A block group with high income, high education, and high homeownership rates reflects a real-world correlation among these variables. By conditioning multiple dimensions on the same block group, UnitedSim inherits these correlations without explicitly modeling them - the shared geographic root induces statistical dependencies among conditioned dimensions.

### 6.2 What Doesn't Work

**Joint distributions.** The copula constraint on Age × Income (Section 5.4) demonstrates that incorporating Census joint tables substantially improves cross-dimensional fidelity (33.5% MAD reduction). However, only one dimension pair is currently copula-constrained. The remaining Census-conditioned dimensions are still sampled independently from their marginals. Extending copula constraints to additional joint tables (B15002: Sex × Education, B16004: Age × Language, B27010: Insurance × Age) would capture further correlations.

**Coverage.** Only 18 of 1,305 dimensions (1.4%) receive Census conditioning. The remaining non-geographic, non-constrained dimensions (~1,269) - all personality traits, values, cognitive styles, media preferences, cultural familiarity - are still sampled uniformly. These dimensions likely have geographic correlations (political attitudes vary by region, sports interests by locality), but the Census doesn't provide data on them.

**Ecological fallacy.** Block group distributions are aggregate statistics, not individual-level records. PUMS microdata (available at the PUMA level, typically 100,000+ people) could provide individual-level joint distributions but at coarser geographic resolution.

**ACS margins of error.** The Census ACS 5-year estimates used as ground truth carry margins of error that can be substantial for small populations. Block groups with fewer than ~200 households (e.g., the Orange County CA and South Bronx selections at 39 and 75 households) may have MOEs exceeding 30% for individual categories. The validation treats Census distributions as exact, which overstates the precision of comparisons for small block groups.

**Geographic scope.** The current implementation is U.S.-only. Extending to other countries requires analogous Census infrastructure. Many countries publish comparable small-area statistics (UK Output Areas, Canadian Dissemination Areas, Australian Statistical Areas), but the specific tables and schemas differ.

**Temporal dynamics.** Census distributions represent a snapshot (ACS 5-year estimates, currently 2018-2022). Neighborhoods change through gentrification, demographic shifts, and economic shocks. Updating to each new ACS vintage is straightforward but does not address intra-vintage change.

### 6.3 Scaling to 303 Million

The proof-of-concept uses cached Census data for 12 block groups. Scaling to all ~220,000 U.S. block groups requires:

1. **Census API access** for all 15 tables across all block groups. The Census Bureau's API is free; an API key (also free) is recommended for production-scale pulls to avoid rate limiting. At 0.2 seconds per request with 15 tables per block group, a serial pull takes approximately 183 hours - reduced to under 20 hours with 10 parallel request streams. This is a one-time operation; results are cached.

2. **Address placement** via OpenAddresses (211M U.S. address points with lat/long) or TIGER/Line geocoding. Each block group's addresses are sampled proportional to the block group's population.

3. **Persona generation** at approximately 1,000 personas per second per block group (the benchmark), yielding 303 million personas in under a week on commodity hardware.

The system is designed for this scale. The Census data infrastructure is free, comprehensive, and updated annually. The generation code is deterministic and parallelizable. The bottleneck is data download, not computation.

### 6.4 Why "Unethical Research"

The title is not a provocation. It is the thesis.

Research that needs to happen - testing whether an AI system discriminates against Black users, modeling how a disease spreads through low-income communities, evaluating whether a welfare policy hurts the people it claims to help - would be unethical to conduct on real populations. You cannot randomly assign neighborhoods to receive worse healthcare to study the effects. You cannot deliberately expose communities to biased algorithms to measure the harm. But you can build synthetic versions of those communities, grounded in their real demographic composition, and run the experiments without anyone being affected.

This is what UnitedSim is for. The "unethical research" is research that society needs but cannot ethically perform on real people. Synthetic populations make it possible. A Census-conditioned synthetic population reproduces the demographic structure of real communities - a low-income block group generates predominantly low-income personas, a segregated neighborhood generates a predominantly single-race synthetic neighborhood - not to perpetuate those patterns but to study them. The reproduction captures both marginal distributions and, through copula constraints, key cross-dimensional correlations like the relationship between age and income. Limitations remain - not every dimension pair has a Census joint table - but even partial demographic grounding is a qualitative leap over uniform sampling, which produces communities that bear no resemblance to any real place. You cannot fix what you cannot model, and you cannot model what you refuse to approximate.

Two practical concerns remain. First, **re-identification**: fine-grained geographic placement combined with rich attribute profiles could narrow the identity space enough to match real individuals. I mitigate this by sampling stochastically from distributions rather than reproducing exact counts and by not releasing generated personas with identifiable addresses; $k$-anonymity or differential privacy should be applied to any published synthetic dataset. Second, **misuse at scale**: 303 million realistic synthetic Americans could be repurposed for targeted scam campaigns or social engineering. The underlying data is already public, so the marginal risk comes from the convenience of the tool rather than the existence of the information. This is a deployment consideration, not an argument against the research.

---

## 7. Conclusion

I have presented UnitedSim, a system that grounds synthetic persona generation in real U.S. geography by conditioning attribute sampling on Census block group distributions. The approach is simple - replace uniform categorical priors with Census-derived priors for geographically sensitive dimensions - but the impact is substantial: 21.4× lower KL divergence from Census marginals, 82.9% chi-squared pass rate versus 0.0% for uniform sampling, and 6.5× greater geographic coherence.

Joint validation against Census table B19037 (Age × Income) demonstrates both the limitation of marginal-only sampling and the effectiveness of copula constraints: incorporating the conditional $P(\text{income} \mid \text{age})$ from B19037 reduces mean absolute deviation by 33.5% and Jensen-Shannon divergence by 46.9%. The architecture supports additional copula constraints for other dimension pairs as Census joint tables are added.

The central claim is that **geographic grounding is a tractable, high-impact intervention for synthetic population realism**, and the infrastructure to do it already exists for free. UnitedSim demonstrates that starting with the place - and letting the place shape the person - transforms synthetic population generation from combinatorial fiction into demographic simulation.

The code, schema, DAG specification, Census crosswalks, and copula data are available at https://github.com/alexberman1/unitedsimulation.

Future directions include: extending copula constraints to additional Census joint tables (B15002, B16004, B27010); incorporating PUMS microdata for individual-level joint distributions at PUMA resolution; extending to international Census data (UK, Canada, Australia, EU); modeling temporal demographic dynamics; developing conditioning strategies for non-Census dimensions using survey data or LLM-inferred geographic correlations; and scaling to all 220,000 U.S. block groups with the full OpenAddresses dataset.

---

## References

Chapuis, K., Taillandier, P., Renaud, M., & Drogoul, A. (2022). Generation of synthetic populations in social simulations: A review of methods and practices. *Journal of Artificial Societies and Social Simulation*, 25(2), 6. https://www.jasss.org/25/2/6.html

Ge, Y., et al. (2024). Scaling synthetic data creation with 1,000,000,000 personas. *arXiv preprint arXiv:2406.20094*. https://arxiv.org/abs/2406.20094

Li, Z., et al. (2026). MatrAIx: Simulating the world with 8.3 billion persona agents. *arXiv preprint arXiv:2608.04205*. https://arxiv.org/abs/2608.04205

Rineer, J. I., et al. (2025). A national synthetic populations dataset for the United States. *Nature Scientific Data*. https://www.nature.com/articles/s41597-025-04380-7

Samuel, H., et al. (2025). PersonaGym: Evaluating persona agents and LLMs. *Findings of EMNLP 2025*. https://arxiv.org/abs/2407.18416

U.S. Census Bureau. (2023). American Community Survey 5-Year Estimates, 2018-2022. https://data.census.gov

U.S. Census Bureau. (2023). TIGER/Line Shapefiles. https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.html

U.S. Environmental Protection Agency. (2023). Smart Location Database, Version 3.0. https://www.epa.gov/smartgrowth/smart-location-mapping

U.S. Department of Agriculture, Economic Research Service. (2023). Food Access Research Atlas. https://www.ers.usda.gov/data-products/food-access-research-atlas/

Federal Communications Commission. (2023). Broadband Data Collection. https://broadbandmap.fcc.gov

Federal Emergency Management Agency. (2023). National Risk Index. https://hazards.fema.gov/nri/

Chetty, R., & Hendren, N. (2018). The impacts of neighborhoods on intergenerational mobility I: Childhood exposure effects. *Quarterly Journal of Economics*, 133(3), 1107-1162. [Opportunity Atlas]

Pew Research Center. (2022). About 5% of young adults in the U.S. say their gender is different from their sex assigned at birth. https://www.pewresearch.org/short-reads/2022/06/07/about-5-of-young-adults-in-the-u-s-say-their-gender-is-different-from-their-sex-assigned-at-birth/

Wilson, B. D. M., & Meyer, I. H. (2021). Nonbinary LGBTQ adults in the United States. Williams Institute, UCLA School of Law. https://williamsinstitute.law.ucla.edu/publications/nonbinary-lgbtq-adults-us/

---

## Appendix A: Census Table Details

**Table A1.** Complete list of Census ACS tables used for prior conditioning, with universe restrictions and crosswalk notes.

| Table | Universe | Target Dim | Crosswalk Type | Notes |
|:---|:---|:---|:---|:---|
| B01001 | Total pop. | age_bracket | Aggregation | Proportional split for 10-14 age group |
| B01001 | Total pop. | gender_identity | Adjustment | Census sex scaled to accommodate non-binary (2% fixed prior) |
| B03002 | Total pop. | demo_ethnicity_broad | Mixed | Asian split via national subgroup proportions |
| B15003 | Pop. 25+ | highest_education | Aggregation | Vocational/cert split from some-college |
| B19001 | Households | socioeconomic_band | Aggregation | Income brackets mapped to 5 bands |
| B19001 | Households | demo_household_income | Direct | Finer income brackets |
| B23025 | Pop. 16+ | demo_employment_status | Proportional | CPS ratios for full-time/part-time/self-employed split |
| C24030 | Civ. emp. 16+ | domain | Proportional | NAICS sectors mapped to schema domains |
| B08301 | Workers 16+ | lstyle_commute_mode | Direct | Transportation modes align directly |
| B16001 | Pop. 5+ | primary_language | Proportional | Language groups split via PUMS |
| B16001 | Pop. 5+ | english_proficiency | Proportional | "Very well" vs. "less than very well" |
| B25003 | Occ. units | demo_housing_status | Mixed | Tenure + B25081 mortgage status |
| B12001 | Pop. 15+ | demo_marital_status | Mixed | Never-married split for relationship status |
| B27001 | Civ. noninst. | health_insurance_status | Derived | B27010 for insurance type detail |
| B21001 | Civ. pop. 18+ | demo_veteran_status | Mixed | DoD ratios for reserve/guard |
| B28001 | Households | lstyle_device_ecosystem | Proxy | Device types as OS ecosystem signal |
| B11001 | Households | lstyle_household_size | Mixed | B11016 for detailed size counts |
| C16001 | Pop. 5+ | primary_language | Proportional | Detailed language groups (supplements B16001) |

## Appendix B: Supplementary Data Sources

| Source | Agency | Geographic Level | Dimension |
|:---|:---|:---|:---|
| Smart Location Database v3.0 | EPA | Block group | geo_walkability_index |
| Food Access Research Atlas | USDA ERS | Tract | geo_food_desert |
| Broadband Data Collection | FCC | Block group | geo_broadband_mbps |
| EJScreen | EPA | Block group | geo_air_quality |
| National Risk Index | FEMA | Tract | geo_flood_risk |
| Opportunity Atlas | Harvard/Census | Tract | geo_opportunity_index |
| Rural-Urban Continuum Codes | USDA ERS | County | geo_urban_rural |

## Appendix C: Held-Out Joint Validation Tables

The following Census joint distribution tables are available for non-circular validation and future copula-constrained sampling:

| Table | Cross-Tabulation | Variables | Tested |
|:---|:---|---:|:---|
| B19037 | Age of Householder × Household Income | 70 | Yes (Section 5.4) |
| B15002 | Sex × Educational Attainment | 36 | Available |
| B16004 | Age × Language × English Proficiency | 68 | Available |
| B27010 | Health Insurance Type × Age | 67 | Available |
| B25032 | Housing Tenure × Building Type | 24 | Available |
