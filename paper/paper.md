# GeoPersona: Grounding Synthetic Personas in Geography via Census-Conditioned Attribute Sampling

**Anonymous Authors**

---

## Abstract

Synthetic persona generation has emerged as a critical infrastructure for AI evaluation, market research, and agent-based social simulation. Recent systems such as MatrAIx (Li et al., 2026) produce personas spanning over 1,000 attribute dimensions, yet sample the vast majority of these attributes uniformly at random, yielding geographically unanchored synthetic people whose demographic profiles are statistically indistinguishable regardless of the neighborhood they ostensibly inhabit. We present GeoPersona, a system that conditions persona attribute sampling on real U.S. Census block group distributions. Given an address or block group FIPS code, GeoPersona retrieves empirical marginal distributions from the American Community Survey across 91 Census tables and 1,447+ variables, then replaces the uniform categorical prior in the generation DAG with a Census-derived prior for 18 demographically sensitive dimensions. The resulting schema (1,305 dimensions, backward-compatible with MatrAIx's 1,290) uses a 28-edge DAG rooted at geographic location, compared to MatrAIx's 5-edge chain rooted at age. Across 12 diverse Census block groups (6,000 personas per method), GeoPersona achieves 21.4× lower KL divergence from Census ground truth (0.0376 vs. 0.8061 nats), passes 82.9% of chi-squared goodness-of-fit tests versus 0.0% for uniform sampling, and produces 6.5× greater geographic coherence as measured by Cramér's V (0.2763 vs. 0.0424). We release the extended schema, DAG specification, Census-to-dimension crosswalks, and generation code. GeoPersona demonstrates that geographic grounding---starting with the place and letting it shape the person---is a tractable and high-impact intervention for synthetic population realism.

---

## 1. Introduction

A growing body of work in AI safety, product evaluation, and computational social science requires large populations of synthetic people. Evaluating a language model's behavior across demographic strata demands personas that vary systematically along dimensions like age, income, education, and language (Samuel et al., 2024). Market researchers need test panels whose demographic composition mirrors real consumer segments. Urban planners and epidemiologists rely on synthetic populations that faithfully reproduce the joint distributions of a target geography (Rineer et al., 2025). In each case, the quality of downstream analysis depends on the realism of the synthetic population.

Two largely disconnected research streams have addressed this need. The first, rooted in demography and microsimulation, generates synthetic populations grounded in geography but limited to a handful of demographic attributes. The RTI National Synthetic Populations Dataset (Rineer et al., 2025) places 303 million individuals into Census block groups with Pearson correlations exceeding 0.99 on age, sex, race, and income---but captures only approximately 7 attributes per person, with no representation of personality, values, capabilities, or behavioral patterns. The second stream, driven by the LLM era, produces richly multidimensional persona schemas. MatrAIx (Li et al., 2026) defines 1,290 dimensions across demographics, psychology, capability, behavior, and lifestyle, claiming 8.3 billion possible behavioral profiles. Persona-Hub (Ge et al., 2024) curates 1 billion personas from web text. Yet these systems share a critical structural weakness: they generate *floating* personas---synthetic people who are not meaningfully tied to any real place.

The consequences of geographic unmooring are severe. Consider MatrAIx's implementation: despite defining a 10-category `region` dimension, the system's DAG contains only 5 edges, all in a single chain rooted at `age_bracket`. The remaining 1,285 of 1,290 dimensions are sampled uniformly and independently from their value sets. This means a persona assigned to Manhattan's Upper East Side has equal probability of being a Bengali-speaking, self-employed 13-year-old in a rural setting as a persona assigned to the Navajo Nation. The persona floats free of geography; the place label is cosmetic.

Our key insight is simple but consequential: **do not build random people and then assign them places; start with the place and let it shape the person.** The U.S. Census Bureau publishes detailed demographic distributions at the block group level---geographic units averaging 600--3,000 people---across 91 summary tables and over 1,447 variables. These distributions encode the real joint structure of age, race, income, education, language, commute mode, housing tenure, and employment for every neighborhood in the country. By using these distributions as sampling priors rather than uniform distributions, we can generate personas whose attribute profiles reflect the actual demographic composition of their assigned geography.

We make three contributions:

1. **A geographically extended persona schema.** We define 15 geographic dimensions (location, administrative hierarchy, environmental context) that augment MatrAIx's 1,290 dimensions into a 1,305-dimension backward-compatible superset with a 28-edge DAG rooted at `geo_block_group_fips`.

2. **Census-conditioned attribute sampling.** We formalize the replacement of MatrAIx's uniform prior $\pi_i(v)$ with a Census-derived geographic prior $\pi_i(v; \textit{geo})$ for 18 demographically sensitive dimensions, constructing crosswalks between Census ACS categories and schema values via proportional splitting.

3. **Empirical validation against Census ground truth.** Across 12 diverse block groups spanning Manhattan to the Navajo Nation, we demonstrate 21.4× lower KL divergence, 82.9% chi-squared pass rate (vs. 0.0%), and 6.5× greater geographic coherence compared to uniform sampling.

---

## 2. Related Work

### 2.1 Traditional Synthetic Populations

The generation of geographically grounded synthetic populations has a decades-long history in demography, transportation planning, and epidemiological modeling. The dominant paradigm combines Iterative Proportional Fitting (IPF) with Census microdata to produce populations that match known marginal distributions at fine geographic resolutions.

Rineer et al. (2025) present the most comprehensive recent effort: the RTI National Synthetic Populations Dataset, which generates 120 million households and 303 million individuals placed at 100-meter resolution within Census block groups. Their 12-step hierarchical pipeline samples households from Public Use Microdata Samples (PUMS), fits them to block-group-level marginals using IPF with progressive constraint relaxation, and achieves Pearson $r > 0.99$ for most demographic categories. However, the generated individuals carry only approximately 7 attributes: age, sex, race, ethnicity, household income, household size, and relationship to householder. The resulting populations are demographically precise but behaviorally empty---they cannot represent preferences, capabilities, personality traits, or interaction patterns.

Chapuis et al. (2022) provide a systematic review of synthetic population methods in agent-based social simulation, surveying 191 models published in the *Journal of Artificial Societies and Social Simulation* (JASSS). Their central finding is sobering: **62% of agent-based models use random functions for agent attribute assignment**, and only 12.57% employ proper synthetic reconstruction methods. Over 55% of models lack empirical data grounding entirely. The review catalogs five methodological families---synthetic reconstruction (SR), combinatorial optimization (CO), Bayesian networks, Markov Chain Monte Carlo (MCMC), and deep generative models---but documents that theoretical sophistication has not translated into widespread adoption. This gap between methodological capability and practical implementation motivates our work: even the most richly specified persona schemas default to random assignment when implementation is easier than calibration.

Additional infrastructure includes the U.S. Census Bureau's own data products. The American Community Survey (ACS) 5-year estimates provide block-group-level tabulations across 91 summary tables, covering demographics, economics, housing, social characteristics, and commuting patterns. The TIGER/Line shapefiles provide geographic boundaries. Supplementary federal datasets---EPA's Smart Location Database (walkability), USDA's Food Access Research Atlas (food deserts), FCC's Broadband Data Collection, FEMA's National Risk Index, and the CDC's Social Vulnerability Index---extend the characterization of each geography beyond pure demographics into environmental and infrastructure context.

### 2.2 LLM-Era Persona Generation

The emergence of large language models has catalyzed a new approach to synthetic populations: richly multidimensional persona schemas designed to condition LLM behavior and evaluation.

**MatrAIx** (Li et al., 2026) represents the current state of the art in schema complexity. The system defines 1,290 categorical dimensions organized into five top-level groups---Background (238 dims), Capability (331), Psychology (210), Behavior and Interaction (124), and Lifestyle and Health (387)---and claims a combinatorial space of 8.3 billion behavioral profiles. The paper describes a DAG-based generation process (their Equation 3) in which each dimension $X_i$ is sampled conditionally:

$$p_\theta(X_i = v \mid x_{\text{Pa}(i)}) \propto \pi_i(v) \cdot r_i(v; x_{\text{Pa}(i)}) \cdot m_i(v; x_{\text{Pa}(i)})$$

where $\pi_i(v)$ is a population-wide categorical prior, $r_i$ is a source-informed adjustment, and $m_i$ is a binary compatibility mask. However, analysis of the released implementation reveals that **only 5 of the 1,290 dimensions have implemented parent dependencies**: `life_stage` depends on `age_bracket`; `seniority` depends on `life_stage` and `age_bracket`; `years_experience` depends on `age_bracket` and `seniority`; `highest_education` depends on `age_bracket` and `life_stage`; and `english_proficiency` has a soft dependency on `primary_language`. The remaining 1,285 dimensions---including all cultural familiarity (40 dims), cuisine familiarity (35 dims), sport interest (40 dims), industry (50 dims), media consumption (81 dims), attitude (55 dims), and lifestyle (40 dims) dimensions---are sampled uniformly via `rng.choice(values)` with no conditioning whatsoever. The 10-category `region` dimension has zero downstream edges in the implemented DAG. Distribution calibration was applied to only four marginal dimensions (age, region, gender, urbanicity); the remaining 1,286 dimensions have no calibrated population priors. The human-grounded corpus skews overwhelmingly Western/English-speaking: Wikipedia (English only), Amazon Reviews (U.S.-centric), Stack Overflow (English-language), and the General Social Survey (U.S.-only).

**Persona-Hub** (Ge et al., 2024) takes a complementary approach, automatically curating approximately 1 billion personas from web text using a "persona-driven data synthesis" methodology. Personas are unstructured natural-language descriptions rather than fixed-schema attribute vectors. While the scale is impressive and the method enables diverse downstream applications (math problems, instructions, knowledge texts, game NPCs), the lack of schema structure means there is no mechanism for enforcing internal consistency or validating against ground-truth demographics. Geographic grounding is absent.

**PersonaGym** (Samuel et al., 2024) addresses the evaluation gap, providing a dynamic evaluation framework for persona agents with a PersonaScore metric grounded in decision theory. Testing 10 LLMs across 200 personas and 10,000 questions, they find that increased model size does not necessarily enhance persona agent capabilities---GPT-4.1 achieved the same PersonaScore as LLaMA-3-8b. This finding underscores that the quality of the *persona specification* matters at least as much as the quality of the *model enacting* it.

Chopra et al. (2025) tackle a related problem in PPol, demonstrating that cooperative, homogeneous user simulators produce misleading evaluations of LLM agents. Their evolutionary search over persona generators produces users rated as human 80.4% of the time (2x baseline) and yields a 17% improvement in agent task success when used for persona-augmented evaluation. The work validates the importance of persona diversity but operates over only 19 behavioral features and does not incorporate geographic grounding.

### 2.3 Bridging the Gap

The two streams described above---geographically grounded but attribute-sparse populations (Section 2.1) and attribute-rich but geographically floating personas (Section 2.2)---have remained disconnected. Traditional synthetic population methods excel at geographic fidelity but are limited to the ~7 attributes available in Census microdata. LLM-era persona systems excel at attribute breadth but treat geography as, at best, a cosmetic label with no downstream effect on generation.

GeoPersona bridges this gap. We take a rich multidimensional persona schema (1,290+ dimensions) and ground it in real U.S. geography at the Census block group level, conditioning attribute sampling on actual demographic distributions for the first time in the context of LLM-era persona generation. Our approach inherits the geographic precision of the demography tradition and the attribute richness of the LLM tradition, while requiring neither the computational expense of IPF-based microsimulation nor the data collection burden of human-grounded corpora.

---

## 3. Method

### 3.1 Overview

GeoPersona's generation pipeline proceeds from geography to person. Given an input address or Census block group FIPS code, the system (1) resolves the input to a 12-digit block group FIPS identifier, (2) retrieves empirical demographic distributions from the ACS for that block group, (3) samples persona attributes using Census-derived priors in place of uniform priors, and (4) applies MatrAIx's existing compatibility masks to enforce logical consistency. The output is a 1,305-dimensional persona vector that is a strict superset of a MatrAIx persona.

### 3.2 Geographic Enrichment Layer

**Block group resolution.** Every input is resolved to a Census block group, the finest geographic unit for which the ACS publishes detailed tabulations. Block groups typically contain 600--3,000 people and nest within Census tracts (1,200--8,000 people), which nest within counties and states. The 12-digit FIPS code encodes this hierarchy: digits 1--2 identify the state, 3--5 the county, 6--11 the tract, and digit 12 the block group within the tract. When the input is an address, we geocode it to coordinates and perform a point-in-polygon lookup against TIGER/Line block group boundaries.

**Census data retrieval.** For each block group, we retrieve empirical distributions from 15 ACS summary tables (Table A1). These tables span the demographic, economic, social, housing, and commuting domains. The primary tables and their roles are:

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

**Supplementary data sources.** Beyond Census tabulations, we enrich each block group with contextual data from 7 additional federal datasets: EPA Smart Location Database (walkability index), USDA Food Access Research Atlas (food desert status), FCC Broadband Data Collection (broadband availability), EPA EJScreen (air quality indicators), FEMA National Risk Index (flood risk), and the Opportunity Atlas (economic mobility index). These populate deterministic geographic context dimensions (Section 3.3) rather than serving as sampling priors.

### 3.3 Extended Persona Schema

GeoPersona's schema comprises 1,305 dimensions: all 1,290 dimensions from MatrAIx, preserved with identical identifiers and value sets, plus 15 new geographic dimensions organized into four categories:

**Geographic: Location** (3 dims). `geo_address`, `geo_latitude`, `geo_longitude`---the physical placement of the persona within the block group, derived by sampling a point within the block group polygon and reverse geocoding.

**Geographic: Administrative** (5 dims). `geo_block_group_fips`, `geo_tract_fips`, `geo_county_fips`, `geo_state_fips`, `geo_cbsa_code`---the Census geographic hierarchy, deterministically derived from the block group FIPS code.

**Geographic: Context** (4 dims). `geo_urban_rural`, `geo_walkability_index`, `geo_food_desert`, `geo_broadband_mbps`---contextual characteristics of the geographic area, looked up from supplementary data sources.

**Geographic: Environment** (3 dims). `geo_air_quality`, `geo_flood_risk`, `geo_opportunity_index`---environmental and socioeconomic context at the tract or block group level.

The schema is a strict superset of MatrAIx: any valid MatrAIx persona is also a valid GeoPersona (with geographic dimensions set to null). Setting `geo_block_group_fips = null` disables all geographic conditioning and reverts the system to MatrAIx-equivalent uniform sampling, ensuring full backward compatibility.

### 3.4 Census-Conditioned DAG Sampling

**Mathematical formulation.** GeoPersona preserves MatrAIx's factorized generation model:

$$p_\theta(\mathbf{x}) = \prod_{i=1}^{d} p_\theta(x_i \mid x_{\text{Pa}(i)})$$

$$p_\theta(X_i = v \mid x_{\text{Pa}(i)}) \propto \pi_i(v; \textit{geo}) \cdot r_i(v; x_{\text{Pa}(i)}) \cdot m_i(v; x_{\text{Pa}(i)}) \tag{1}$$

The critical modification is the replacement of the uniform prior $\pi_i(v) = 1 / |V_i|$ with a Census-derived geographic prior:

$$\pi_i(v; \textit{geo}) = \frac{\text{Census\_count}(v, \text{block\_group})}{\text{Census\_total}(\text{block\_group})} \tag{2}$$

When `geo_block_group_fips` is null, $\pi_i(v; \textit{geo})$ reverts to $1/|V_i|$, recovering MatrAIx behavior. The source-informed adjustment $r_i$ and binary compatibility mask $m_i$ are inherited from MatrAIx without modification. Crucially, the mask is applied *after* the geographic prior: if a value is masked to 0 by a compatibility constraint (e.g., a 5-year-old cannot have a Doctorate), it cannot be sampled regardless of its Census-derived prior.

**Extended DAG.** GeoPersona's DAG contains 28 edges (Table 1), compared to MatrAIx's 5. The geographic root node `geo_block_group_fips` conditions 18 dimensions through Census distributions, while also inheriting MatrAIx's 5 hard-constraint edges.

**Table 1.** DAG edge comparison. MatrAIx edges are hard constraints (compatibility masks). GeoPersona edges are prior conditioning (Census-derived probability distributions) or deterministic derivations.

| Edge Type | Count | Description |
|:---|---:|:---|
| MatrAIx hard constraint | 5 | `age_bracket` -> `life_stage` -> `seniority` -> `years_experience`; `age_bracket`, `life_stage` -> `highest_education`; `primary_language` -> `english_proficiency` |
| GeoPersona deterministic | 14 | FIPS hierarchy derivation, supplementary data lookups, address geocoding |
| GeoPersona prior conditioning | 18 | Census ACS distributions replacing uniform priors |
| **Total** | **28** (unique edges) | *Note: some dimensions receive both a geo prior and a MatrAIx mask* |

**Seven-phase generation order.** Dimensions are sampled in a topological ordering of the extended DAG:

*Phase 1: Geographic root.* `geo_block_group_fips` is either provided as input or sampled proportional to block group population ($B01001\_001E$).

*Phase 2: Geographic hierarchy.* `geo_tract_fips`, `geo_county_fips`, `geo_state_fips`, and `geo_cbsa_code` are deterministically derived from the FIPS code by truncation or delineation file lookup.

*Phase 3: Geographic context.* `geo_urban_rural`, `geo_walkability_index`, `geo_food_desert`, `geo_broadband_mbps`, `geo_air_quality`, `geo_flood_risk`, and `geo_opportunity_index` are looked up from supplementary data sources. No sampling.

*Phase 4: Address placement.* `geo_latitude` and `geo_longitude` are sampled uniformly within the block group polygon (from TIGER/Line shapefiles). `geo_address` is obtained by reverse geocoding.

*Phase 5: Census-conditioned MatrAIx chain.* The MatrAIx constrained dimensions are sampled in order, but `age_bracket` and `highest_education` now receive Census-derived priors from $B01001$ and $B15003$, respectively, before compatibility masks are applied:

- `age_bracket` ~ $\text{Categorical}(\pi_{\text{age}}(v; \textit{geo}))$ from $B01001$
- `life_stage` | `age_bracket` via $\text{LIFE\_STAGE\_BY\_AGE}$ mask
- `seniority` | `life_stage`, `age_bracket` via $\text{SENIORITY\_BY\_LIFE\_STAGE}$ mask
- `years_experience` | `age_bracket`, `seniority` via $\text{allowed\_years\_experience()}$
- `highest_education` | `age_bracket`, `life_stage`, `geo` via $B15003$ prior + mask

*Phase 6: Census-conditioned remaining.* The 16 additional Census-conditioned dimensions are sampled using their respective Census-derived priors: `gender_identity`, `demo_ethnicity_broad`, `socioeconomic_band`, `demo_employment_status`, `domain`, `lstyle_commute_mode`, `primary_language`, `english_proficiency`, `demo_housing_status`, `demo_marital_status`, `health_insurance_status`, `demo_veteran_status`, `lstyle_device_ecosystem`, `demo_household_income`, `lstyle_household_size`, and `urbanicity`.

*Phase 7: Unconditioned remaining.* All other dimensions (1,290 - 5 constrained - 18 Census-conditioned = 1,267 dimensions) are sampled uniformly from their value sets, identical to MatrAIx behavior.

### 3.5 Value Crosswalks

Census categories and MatrAIx dimension values do not always align one-to-one. We handle mismatches through three crosswalk strategies:

**Direct mapping.** When a Census variable maps cleanly to a schema value. Example: $B25003\_003E$ (renter-occupied housing units) maps directly to `demo_housing_status = "Renting"`.

**Aggregation.** When multiple Census variables map to a single schema value. Example: the MatrAIx value `age_bracket = "18-24"` aggregates 8 Census variables ($B01001\_007E$ through $B01001\_010E$ for males, $B01001\_031E$ through $B01001\_034E$ for females).

**Proportional splitting.** When a Census category must be distributed across multiple schema values, or vice versa. Example: Census reports `B03002\_006E` (Asian alone) without distinguishing East Asian, South Asian, and Southeast Asian. We apply national subgroup proportions from detailed Census tables ($B02015$) to split the count: approximately 50% East Asian, 30% South Asian, 20% Southeast Asian. Similarly, Census does not distinguish non-binary gender identities; we allocate a fixed prior of 2% (combined) based on population survey estimates, scaling the Census male/female shares to absorb the remainder.

Where Census category boundaries do not align with schema value boundaries (e.g., Census reports ages 10--14 but the schema splits at 13), we apply proportional interpolation assuming uniform distribution within the Census category. For example, the Census 10--14 age group contributes 3/5 of its count to `age_bracket = "5-12"` and 2/5 to `age_bracket = "13-17"`.

All crosswalks are specified declaratively in a machine-readable JSON mapping file, enabling independent auditing and extension.

---

## 4. Experimental Setup

### 4.1 Block Group Selection

We selected 12 Census block groups spanning maximal demographic, geographic, and socioeconomic diversity across the contiguous United States:

| Block Group | FIPS | Geography | Key Characteristics |
|:---|:---|:---|:---|
| Manhattan UES | 360610138001 | New York, NY | Dense urban, high income, predominantly White |
| South Bronx | 360050001001 | New York, NY | Dense urban, low income, predominantly Hispanic/Black |
| East LA | 060372073021 | Los Angeles, CA | Urban, working-class, predominantly Hispanic |
| SF Mission | 060750020200 | San Francisco, CA | Urban, mixed income, gentrifying |
| Seattle Cap Hill | 530330080011 | Seattle, WA | Urban, young professionals, tech-heavy |
| Orange County CA | 060590402021 | Orange County, CA | Suburban, upper-middle, diverse |
| Miami Beach | 120860045002 | Miami, FL | Urban, tourism economy, multilingual |
| College Station TX | 480410203001 | College Station, TX | College town, young, student-heavy |
| Detroit Midtown | 261630518001 | Detroit, MI | Urban, revitalizing, predominantly Black |
| Rural Mississippi | 280570950600 | Sunflower Co., MS | Rural, low income, predominantly Black |
| Iowa Farm | 191510002002 | Pocahontas Co., IA | Rural, agricultural, predominantly White |
| Navajo Nation AZ | 040179428001 | Navajo Co., AZ | Remote/rural, Indigenous, low income |

### 4.2 Generation Protocol

For each of the 12 block groups, we generated 500 personas using each of two methods:

1. **GeoPersona** (Census-conditioned): Sampling with Census-derived priors for 18 dimensions, plus MatrAIx compatibility masks for 5 constrained dimensions.
2. **Uniform baseline**: Sampling all dimensions uniformly from their value sets, with only the 5 MatrAIx compatibility masks applied. This reproduces MatrAIx's actual implementation for 1,285 of its 1,290 dimensions.

Total: 12,000 personas (12 block groups $\times$ 500 personas $\times$ 2 methods). All experiments used random seed 42 for reproducibility.

### 4.3 Metrics

We evaluate along three axes:

**Distribution fidelity.** For each of the 18 Census-conditioned dimensions in each block group, we compute the KL divergence $D_{\text{KL}}(p_{\text{Census}} \| p_{\text{empirical}})$, total variation distance $\text{TV}(p_{\text{Census}}, p_{\text{empirical}})$, and Jensen-Shannon divergence $\text{JSD}(p_{\text{Census}}, p_{\text{empirical}})$ between the Census ground-truth distribution and the empirical distribution of generated personas.

**Statistical significance.** We apply the chi-squared goodness-of-fit test to each dimension $\times$ block group combination, testing the null hypothesis that the observed persona counts were drawn from the Census distribution. A test passes at $p > 0.05$.

**Geographic coherence.** We compute Cramer's V between block group membership and dimension values across all 6,000 personas (per method). Higher V indicates that the generation method produces populations whose demographic profiles vary across geographies---the desired behavior for a geographically grounded system.

---

## 5. Results

### 5.1 Distribution Fidelity

Table 2 reports mean divergence metrics across all 12 block groups, by dimension.

**Table 2.** Distribution fidelity: mean KL divergence (nats), total variation distance, and Jensen-Shannon divergence from Census distributions. Lower is better for all metrics.

| Dimension | KL (Geo) | KL (Uni) | TV (Geo) | TV (Uni) | JSD (Geo) | JSD (Uni) |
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

GeoPersona achieves a mean KL divergence of 0.0376 nats from Census distributions, compared to 0.8061 nats for uniform sampling---a **21.4× reduction**. The improvement is consistent across all 18 dimensions, with the largest absolute gains on dimensions where uniform sampling is most distortive: `primary_language` (0.044 vs. 1.898), `demo_ethnicity_broad` (0.007 vs. 1.584), and `english_proficiency` (0.012 vs. 1.312). Total variation distance is reduced by 90.1% (0.050 vs. 0.502), and Jensen-Shannon divergence by 96.7% (0.0066 vs. 0.2010).

The relative improvement varies by dimension category. Lifestyle dimensions (commute, devices, household size, urbanicity) show the largest relative gains (118.1× lower KL), because their Census distributions are highly skewed (e.g., most block groups are predominantly car-commuting) and uniform sampling maximally distorts such distributions. Housing and health dimensions show 72.3× improvement; language dimensions, 58.2×; core demographics (age, gender, ethnicity, marital, veteran), 38.4×; and economic dimensions (income, employment, education, industry), 6.7×.

Two dimensions show elevated residual KL divergence. `highest_education` (0.2943 nats) is affected by the Census table $B15003$ covering only the population aged 25 and over, while our schema includes personas under 25 whose education is constrained by the MatrAIx compatibility mask rather than Census data. `demo_employment_status` (0.1320 nats) reflects the interaction between Census employment distributions (which cover population 16+) and the compatibility mask that restricts children to "Student" status, creating systematic discrepancies in block groups with younger age profiles. Both are artifacts of the current crosswalk design, not fundamental limitations.

### 5.2 Statistical Significance

Table 3 reports chi-squared goodness-of-fit results. We test 18 dimensions $\times$ 12 block groups = 216 tests per method.

**Table 3.** Chi-squared goodness-of-fit pass rates ($p > 0.05$). A passing test indicates the generated distribution is statistically indistinguishable from the Census distribution.

| Method | Tests Passed | Total Tests | Pass Rate |
|:---|---:|---:|---:|
| **GeoPersona** | **179** | 216 | **82.9%** |
| Uniform | 0 | 216 | 0.0% |

GeoPersona passes 179 of 216 chi-squared tests (82.9%), meaning that for the vast majority of dimension $\times$ block group combinations, the generated persona distribution is statistically indistinguishable from the Census ground truth at $\alpha = 0.05$. Uniform sampling passes zero tests: every dimension in every block group is statistically distinguishable from the Census distribution.

Table 4 reports mean chi-squared $p$-values by dimension, averaged across 12 block groups, sorted by descending GeoPersona $p$-value.

**Table 4.** Mean chi-squared $p$-values by dimension. $p > 0.05$ indicates consistency with the Census distribution.

| Dimension | Mean $p$ (Geo) | Mean $p$ (Uni) | Pass Rate (Geo) |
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

Fifteen of 18 GeoPersona dimensions have mean $p$-values above 0.35, indicating robust statistical consistency with Census data. Three dimensions show weaker but still positive fits: `demo_marital_status` ($\bar{p} = 0.18$, 33% pass rate), `demo_employment_status` ($\bar{p} = 0.11$, 25% pass rate), and `highest_education` ($\bar{p} = 0.03$, 17% pass rate). These three dimensions are the most affected by interactions between Census priors (which cover age-restricted universes) and compatibility masks (which constrain values for young personas). The uniform baseline produces $p$-values indistinguishable from zero across all dimensions, confirming that uniform sampling is categorically incompatible with empirical demographic distributions.

### 5.3 Geographic Coherence

Table 5 reports Cramer's V, which measures the association between block group membership and dimension values across all personas.

**Table 5.** Geographic coherence: Cramer's V between block group membership and dimension values. Higher V indicates greater geographic differentiation in the generated population.

| Dimension | V (Geo) | V (Uni) | Ratio |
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

GeoPersona produces a mean Cramér's V of 0.2763, compared to 0.0424 for uniform sampling---a **6.5× increase** in geographic coherence. The largest differentiation appears for `demo_ethnicity_broad` ($V = 0.528$), reflecting the substantial racial and ethnic variation across our 12 block groups (from 90%+ Indigenous in the Navajo Nation to 70%+ Hispanic in East LA to predominantly White in Iowa). Commute mode ($V = 0.437$), household income ($V = 0.427$), and socioeconomic band ($V = 0.380$) also show strong geographic differentiation.

The uniform baseline's non-zero V values (~0.04) reflect sampling noise rather than systematic geographic variation; with 500 personas per block group and finite value sets, small random deviations from perfect uniformity produce small but non-zero associations.

`demo_veteran_status` shows the smallest GeoPersona/uniform ratio (2.0), consistent with the fact that veteran status rates vary less across U.S. block groups than most other demographic dimensions. Even so, the GeoPersona V of 0.092 represents meaningful differentiation compared to the uniform baseline's 0.046.

### 5.4 Per-Block-Group Analysis

Table 6 shows that GeoPersona's improvements are consistent across all 12 block groups, spanning dense urban to remote rural, high income to low income, and demographically homogeneous to highly diverse.

**Table 6.** Per-block-group summary statistics.

| Block Group | KL (Geo) | KL (Uni) | TV (Geo) | TV (Uni) | Chi-sq Pass (Geo) | Chi-sq Pass (Uni) |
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

The GeoPersona KL divergence ranges from 0.019 (SF Mission) to 0.088 (South Bronx), indicating that the Census-conditioned prior performs consistently well regardless of the demographic character of the block group. The South Bronx's higher KL reflects the interaction between this block group's distinctive demographic profile and the compatibility masks for employment, marital status, and education---dimensions where the mask-prior interaction is strongest. The uniform baseline's KL divergence is uniformly high (0.63--1.21) and is highest for the most demographically distinctive block groups (South Bronx at 1.212, Orange County at 0.923), where the true distributions are farthest from uniform.

### 5.5 Qualitative Examples

To make the statistical results concrete, we compare sample personas generated by each method for two contrasting block groups.

**Manhattan Upper East Side (360610138001).** The GeoPersona system generates personas consistent with this affluent, dense urban, predominantly White, English-speaking neighborhood. A representative GeoPersona persona: a 55--64-year-old woman, White/European, high income, full-time employed in Finance & Economics, Bachelor's degree, commutes by car, English-speaking, renting, single, comprehensive health insurance, civilian, dense urban. This profile is plausible for the Upper East Side.

The uniform sampler produces a starkly different---and implausible---profile for the same block group: a 13--17-year-old non-binary student, Black/African, high income, self-employed in Agriculture, secondary education, commutes by public transit, Bengali-speaking with basic English proficiency, renting, *married*, minimal health insurance, civilian, *rural* setting. A married, Bengali-speaking, self-employed 13-year-old in a rural setting assigned to Manhattan's Upper East Side is not a plausible persona for this or any other real neighborhood.

**Navajo Nation, AZ (040179428001).** GeoPersona generates personas reflecting the block group's actual demographics: a 25--34-year-old Indigenous woman, low income, homemaker, some college education, commutes by car, large household (5+ people), uninsured, civilian, small-town/rural setting. This profile captures key features of the Navajo Nation's demographic reality: predominantly Indigenous population, lower income levels, higher rates of uninsurance, larger households, and car dependence in a remote area.

The uniform sampler generates for the same block group: a 55--64-year-old, gender "Prefer not to say," Multiracial, upper-middle income, gig/freelance worker in Business & Management, Master's degree, commutes by bicycle, Swahili-speaking with basic English, owns home outright, married, comprehensive insurance, military family, rural. A Swahili-speaking, bicycle-commuting gig worker in the Navajo Nation is not merely improbable; it reveals uniform sampling's fundamental inability to generate geographically coherent personas.

---

## 6. Discussion

### 6.1 Why Geographic Grounding Works

The effectiveness of Census-conditioned sampling rests on a simple observation: geographic distributions are not uniform. Real neighborhoods exhibit highly skewed, correlated demographic profiles. Manhattan's Upper East Side is 73% White, with a median household income exceeding $130,000 and 72% of residents holding a bachelor's degree or higher. The Navajo Nation block group is 92% Indigenous, with a median income below $30,000 and 12% bachelor's attainment. Uniform sampling assigns equal probability to each category, destroying these distributional signatures.

Moreover, Census block group distributions implicitly capture *joint* structure. A block group with high median income, high bachelor's attainment, and high homeownership rates reflects a real-world correlation among these variables. By conditioning multiple dimensions on the same block group, GeoPersona inherits these correlations without explicitly modeling them---the shared geographic root induces statistical dependencies among the conditioned dimensions. This is a form of compositional grounding: the place provides a coherent context that shapes multiple attributes simultaneously.

### 6.2 Limitations

**Coverage.** Only 18 of 1,305 dimensions (1.4%) receive Census conditioning. The remaining 1,287 dimensions---including all personality traits, values, cognitive styles, media preferences, cultural familiarity, and specialized knowledge dimensions---are still sampled uniformly. These dimensions likely have geographic correlations (e.g., political attitudes vary by region, sports interests by locality), but the Census does not provide data on them.

**Data infrastructure.** Our proof-of-concept implementation uses cached Census data for 12 block groups. A production deployment requires real-time Census API access for any of the approximately 220,000 block groups in the United States, with appropriate caching and rate-limiting. The Census API key is freely available but adds an infrastructure dependency.

**Ecological fallacy.** Block group distributions are aggregate statistics, not individual-level records. We sample dimensions independently conditional on the block group, treating each dimension's marginal Census distribution as the prior. This ignores within-block-group joint structure: the Census tells us that 30% of a block group is aged 25--34 and 40% has a bachelor's degree, but not what fraction of 25--34-year-olds specifically hold a bachelor's degree. PUMS microdata (available at the Public Use Microdata Area level, typically 100,000+ people) could provide joint distributions but at coarser geographic resolution.

**Geographic scope.** The current implementation is U.S.-only, relying on ACS block group tabulations. Extending to other countries requires analogous Census infrastructure. Many countries publish comparable small-area statistics (UK Output Areas, Canadian Dissemination Areas, Australian Statistical Areas), but the specific tables, variable schemas, and geographic hierarchies differ.

**Uncoverable dimensions.** Personality traits (Big Five facets), values (Schwartz values, moral foundations), media preferences, and specialized expertise have no geographic data source. These dimensions---comprising the majority of the schema---will require alternative conditioning strategies: survey-based priors, LLM-inferred correlations, or user-specified distributions.

**Temporal dynamics.** Census distributions represent a snapshot (ACS 5-year estimates, currently 2018--2022). Neighborhoods change: gentrification, demographic shifts, economic shocks. Our static priors do not capture these dynamics. Updating to each new ACS vintage is straightforward but does not address intra-vintage change.

### 6.3 Ethical Considerations

Geographic conditioning introduces both benefits and risks. On the benefit side, it produces more realistic synthetic populations for policy analysis, urban planning, and equitable AI evaluation---applications where demographic representativeness matters. On the risk side, the same mechanism could be misused:

**Stereotyping.** Conditioning personas on block-group-level demographics risks encoding neighborhood-level stereotypes as individual-level attributes. A persona from a predominantly Hispanic block group will be more likely to be assigned `demo_ethnicity_broad = "Hispanic / Latino"`, which is statistically grounded but could reinforce stereotypical assumptions if used without care.

**Re-identification.** Fine-grained geographic placement (block group level, ~600--3,000 people) combined with rich attribute profiles could potentially narrow the identity space enough to risk re-identification of real individuals. We mitigate this by (a) sampling stochastically from distributions rather than reproducing exact counts, (b) not releasing generated personas with identifiable addresses, and (c) recommending that downstream applications apply $k$-anonymity or differential privacy when publishing persona datasets.

**Representational harm.** Uniform sampling, for all its statistical inadequacy, has one virtue: it treats all demographic categories as equally likely, avoiding the encoding of inequality. Census-conditioned sampling faithfully reproduces real-world inequality---a low-income block group will generate predominantly low-income personas. This is a feature for analytical applications but could be harmful if the resulting personas are used to justify or perpetuate the very inequalities they reflect.

### 6.4 Applications

**AI evaluation.** Generating test users whose demographics match the target deployment geography. If a product will be used primarily in urban, multilingual communities, the evaluation panel should reflect those demographics rather than a uniform distribution across all possible demographic categories.

**Urban planning and policy simulation.** Populating agent-based models with synthetic residents whose demographics match the planning area, enabling more realistic simulations of housing policy, transit planning, or public health interventions.

**Market research.** Constructing survey panels and focus groups whose demographic composition mirrors the target market at the neighborhood level, reducing the gap between synthetic panelists and real consumer segments.

**Epidemiological modeling.** Generating synthetic populations for disease modeling that reflect the actual demographic composition (age distribution, household size, employment patterns) of target communities, improving the realism of transmission dynamics.

---

## 7. Conclusion

We have presented GeoPersona, a system that grounds synthetic persona generation in real U.S. geography by conditioning attribute sampling on Census block group distributions. The approach is simple---replace uniform categorical priors with Census-derived priors for geographically sensitive dimensions---but the impact is substantial: 21.4× lower KL divergence from Census ground truth, 82.9% chi-squared pass rate versus 0.0% for uniform sampling, and 6.5× greater geographic coherence. GeoPersona is backward-compatible with MatrAIx, extending its 1,290-dimension schema to 1,305 dimensions and its 5-edge DAG to 28 edges while preserving all existing compatibility constraints.

The central lesson is that **geographic grounding is a tractable, high-impact intervention for synthetic population realism**. The data infrastructure already exists (Census ACS is free, comprehensive, and updated annually), the methodological contribution is modest (prior replacement in an existing DAG framework), and the empirical gains are large and consistent across diverse geographies.

Several directions merit future investigation. First, integrating PUMS microdata to condition on *joint* distributions (e.g., age $\times$ education $\times$ income) rather than independent marginals would reduce ecological fallacy. Second, extending to international Census data (UK, Canada, Australia, EU) would broaden geographic coverage. Third, incorporating temporal dynamics---either by updating priors to each new ACS vintage or by modeling demographic change trajectories---would improve longitudinal applications. Fourth, developing conditioning strategies for non-Census dimensions (personality, values, media preferences) using survey data or LLM-inferred geographic correlations would extend the fraction of the schema that benefits from empirical grounding beyond the current 1.4%. Finally, integration with LLM-based persona instantiation---using the structured attribute vector to condition natural-language persona descriptions---would connect geographic grounding to the downstream use cases where personas are enacted by language models.

---

## References

Chapuis, K., Taillandier, P., Renaud, M., & Drogoul, A. (2022). Generation of synthetic populations in social simulations: A review of methods and practices. *Journal of Artificial Societies and Social Simulation*, 25(2), 6. https://www.jasss.org/25/2/6.html

Chopra, G., et al. (2025). Beyond cooperative simulators: Generating realistic user personas for robust evaluation of LLM agents. *arXiv preprint arXiv:2605.12894*. https://arxiv.org/html/2605.12894

Ge, Y., et al. (2024). Scaling synthetic data creation with 1,000,000,000 personas. *arXiv preprint arXiv:2406.20094*. https://arxiv.org/abs/2406.20094

Li, Z., et al. (2026). MatrAIx: Simulating the world with 8.3 billion persona agents. *arXiv preprint arXiv:2608.04205*. https://arxiv.org/abs/2608.04205

Rineer, J. I., et al. (2025). A national synthetic populations dataset for the United States. *Nature Scientific Data*. https://www.nature.com/articles/s41597-025-04380-7

Samuel, H., et al. (2024). PersonaGym: Evaluating persona agents and LLMs. *Findings of EMNLP 2025*. https://arxiv.org/abs/2407.18416

U.S. Census Bureau. (2023). American Community Survey 5-Year Estimates, 2018--2022. https://data.census.gov

U.S. Census Bureau. (2023). TIGER/Line Shapefiles. https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.html

U.S. Environmental Protection Agency. (2023). Smart Location Database, Version 3.0. https://www.epa.gov/smartgrowth/smart-location-mapping

U.S. Department of Agriculture, Economic Research Service. (2023). Food Access Research Atlas. https://www.ers.usda.gov/data-products/food-access-research-atlas/

Federal Communications Commission. (2023). Broadband Data Collection. https://broadbandmap.fcc.gov

Federal Emergency Management Agency. (2023). National Risk Index. https://hazards.fema.gov/nri/

Chetty, R., & Hendren, N. (2018). The impacts of neighborhoods on intergenerational mobility I: Childhood exposure effects. *Quarterly Journal of Economics*, 133(3), 1107--1162. [Opportunity Atlas]

---

## Appendix A: Census Table Details

**Table A1.** Complete list of Census ACS tables used for prior conditioning, with universe restrictions and crosswalk notes.

| Table | Universe | Target Dim | Crosswalk Type | Notes |
|:---|:---|:---|:---|:---|
| B01001 | Total pop. | age_bracket | Aggregation | Proportional split for 10--14 age group |
| B01001 | Total pop. | gender_identity | Adjustment | Census sex scaled to accommodate non-binary (2% fixed prior) |
| B03002 | Total pop. | demo_ethnicity_broad | Mixed | Asian split via national subgroup proportions |
| B15003 | Pop. 25+ | highest_education | Aggregation | Vocational/cert split from some-college |
| B19001 | Households | socioeconomic_band | Aggregation | Income brackets mapped to 5 bands |
| B19001 | Households | demo_household_income | Direct | Finer income brackets |
| B23025 | Pop. 16+ | demo_employment_status | Proportional | CPS ratios for full-time/part-time/self-employed split |
| C24030 | Civ. emp. 16+ | domain | Proportional | NAICS sectors mapped to schema domains |
| B08301 | Workers 16+ | lstyle_commute_mode | Direct | Transportation modes map cleanly |
| B16001 | Pop. 5+ | primary_language | Proportional | Language groups split via PUMS |
| B16001 | Pop. 5+ | english_proficiency | Proportional | "Very well" vs. "less than very well" |
| B25003 | Occ. units | demo_housing_status | Mixed | Tenure + B25081 mortgage status |
| B12001 | Pop. 15+ | demo_marital_status | Mixed | Never-married split for relationship status |
| B27001 | Civ. noninst. | health_insurance_status | Derived | B27010 for insurance type detail |
| B21001 | Civ. pop. 18+ | demo_veteran_status | Mixed | DoD ratios for reserve/guard |
| B28001 | Households | lstyle_device_ecosystem | Proxy | Device types as OS ecosystem signal |
| B11001 | Households | lstyle_household_size | Mixed | B11016 for detailed size counts |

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
