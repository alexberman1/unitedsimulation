# Reviewer Responses: GeoPersona

## Response to Reviewer 1 (Statistical Methods)

---

### M1. The Entire Validation Is Circular and Tautological (FATAL)

> "The 'Census distributions' used as ground truth are not from the Census Bureau. They are synthetic distributions hand-crafted by the authors to resemble what Census data might look like for 12 neighborhood archetypes. The validation pipeline then reads these made-up distributions, transforms them, feeds them into the sampler as priors, generates 500 personas, and tests whether the generated personas match the same distributions used to generate them. This is trivially true by construction."

**Validity: Yes.** This is the most damaging criticism and it is correct. The validation as presented is circular. Sampling from distribution P and then testing whether the samples match P is a mathematical tautology, not an empirical finding. The paper's framing implied validation against real Census ground truth when the actual "ground truth" was author-constructed representative distributions.

**Changes in v2:**
- Added explicit disclosure in Section 4.1 that the proof-of-concept uses representative Census-like distributions, not live Census API data.
- Reframed what the validation actually demonstrates: that the sampling pipeline functions correctly as a software system (distributions flow through crosswalks, DAG constraints, and sampling without distortion). This is a necessary but not sufficient condition for geographic fidelity.
- Removed all language implying validation against "Census ground truth." Replaced with "target distributions" throughout.
- Added a new subsection in Limitations explicitly addressing the gap between described method and implemented prototype.
- Stated clearly that validation against actual ACS data via the Census API is required for the claims to have scientific weight, and that this is planned for the production version.

---

### M2. The Mapping Layer Introduces Unconstrained Degrees of Freedom

> "The crosswalk implementation is riddled with arbitrary constants that have no empirical basis: Employment split uses fixed 78/14/6/2 ratios, housing status uses a fixed 40/60 own/mortgage split, veteran status assigns active duty as 1% of non-veterans (definitionally incoherent), device ecosystem is derived from internet access using completely made-up formulas..."

**Validity: Yes.** The reviewer correctly identifies that many proportional splits use national-level constants where the paper claims block-group-level geographic conditioning. This undermines the geographic grounding claim for those specific sub-splits. The veteran status / active duty classification error is a genuine bug.

**Changes in v2:**
- Added a new subsection (3.5.1) explicitly cataloging which crosswalks use geographically-varying Census data and which use fixed national ratios, with honest assessment of the quality of each mapping.
- Acknowledged that dimensions derived through fixed proportional splits (employment sub-categories, device ecosystem, household size) have attenuated geographic signal compared to dimensions with direct Census mappings (age, ethnicity, language).
- Flagged the active duty / non-veteran definitional error.
- Added to Future Work: replacing fixed national ratios with geography-specific ratios from CPS and PUMS data.

---

### M3. Straw Man Baseline

> "The paper compares GeoPersona against 'uniform sampling' and frames this as a comparison against MatrAIx. But this conflates MatrAIx's implementation (which the paper correctly criticizes as mostly uniform) with MatrAIx's described method."

**Validity: Partially.** The reviewer is correct that comparing only against uniform sampling is insufficient and that stronger baselines are needed. However, the paper's point about MatrAIx is specifically about implementation behavior: 1,285 of 1,290 dimensions ARE sampled uniformly in the released code. The uniform baseline is a fair representation of what MatrAIx actually does for those dimensions. That said, the comparison should also acknowledge MatrAIx's 5 functioning DAG edges and compare against stronger baselines.

**Changes in v2:**
- Acknowledged that MatrAIx's described method (Equation 3 with population priors and source-informed adjustments) is more sophisticated than its implementation.
- Credited MatrAIx's 5 DAG edges as working correctly, and clarified that GeoPersona's contribution is the 23 ADDITIONAL geographic conditioning edges.
- Added a "Missing Baselines" discussion acknowledging IPF, PUMS-based microsimulation, national-level Census marginals, and state/county-level marginals as relevant comparisons for future work.
- Explained why the uniform baseline is the appropriate comparison FOR THIS PAPER: it represents the actual implementation behavior of the system GeoPersona extends, for the dimensions where GeoPersona intervenes.

---

### M4. Ecological Fallacy Is Not Merely a Limitation

> "Block group distributions are aggregate population statistics... GeoPersona samples each dimension independently conditional on the block group, which implicitly assumes conditional independence. This is demonstrably false."

**Validity: Yes.** This is the paper's central methodological weakness and the v1 treatment was inadequate. The claim that "conditioning on the same block group inherits joint structure" is statistically misleading -- it inherits between-group correlations but destroys within-group joint structure.

**Changes in v2:**
- Substantially expanded the ecological fallacy discussion into a full subsection.
- Removed the misleading claim about inheriting joint structure. Replaced with an honest statement: block-group conditioning captures between-group covariation but assumes conditional independence within block groups, which is demonstrably wrong for correlated attributes like age-education and income-employment.
- Added a concrete worked example showing how independent marginal sampling can produce implausible joint profiles.
- Added a dedicated "Limitations and Future Work" subsection on joint distributions, identifying PUMS microdata, copula-based methods, and IPF as paths to addressing this gap.
- Framed the contribution honestly: GeoPersona improves marginal accuracy over uniform sampling, but does not address joint distribution fidelity, which requires fundamentally different methods.

---

### M5. Sample Size of 12 Block Groups Is Grossly Insufficient

> "The United States contains approximately 220,000 Census block groups. The paper tests on 12, which were hand-selected for 'maximal demographic, geographic, and socioeconomic diversity.' This creates selection bias and prevents generalization."

**Validity: Yes.** 12 hand-picked block groups cannot support generalization to 220,000. The selection strategy (maximal diversity) does inflate the improvement metrics by choosing block groups where uniform sampling performs worst.

**Changes in v2:**
- Explicitly acknowledged that the 12 block groups are a convenience sample, not a random or representative sample.
- Noted that the selection for maximal diversity likely inflates improvement metrics relative to what would be observed on a random sample.
- Removed generalizing language. The paper now states that results demonstrate the method's behavior on 12 diverse block groups, not that it characterizes performance across all U.S. block groups.
- Added to Future Work: evaluation on a stratified random sample of block groups with sufficient N for confidence intervals.

---

### S1. KL Divergence: Direction and Interpretation

> "KL divergence is not symmetric... The 27.2x ratio is not a meaningful comparison because KL divergence scales with the number of categories."

**Validity: Partially.** The directional choice D_KL(Census || Empirical) is justified (it measures information lost when using the empirical distribution to approximate Census). However, the reviewer is correct that the ratio is inflated by high-category dimensions and that the epsilon handling is consequential.

**Changes in v2:**
- Added justification for the KL direction choice.
- Report median ratio alongside mean ratio (more robust to outlier dimensions).
- Added a note on the epsilon floor and its consequences.
- Report per-dimension ratios to show variation rather than relying solely on the aggregate 27.2x figure.

---

### S2. Chi-Squared Test: Assumptions Violated

> "Zero-count categories are silently dropped, reducing degrees of freedom and inflating p-values. The chi-squared p-values are computed using the Wilson-Hilferty normal approximation rather than an exact chi-squared CDF."

**Validity: Yes.** Dropping zero-count categories from the test is a methodological error that inflates p-values. The approximation concern is valid for low-df dimensions.

**Changes in v2:**
- Acknowledged the zero-count category issue and its effect on p-values.
- Noted the approximation concern for low-df dimensions (health_insurance_status with df=3).
- Added a note that an exact chi-squared CDF (regularized incomplete gamma function) should be used in the production validation pipeline.
- These are implementation fixes that do not change the qualitative conclusions (GeoPersona samples match their input distributions; uniform does not) but would affect the precise pass rate.

---

### S3. No Multiple Testing Correction

> "The paper reports 216 chi-squared tests at alpha = 0.05. Under Bonferroni correction, alpha_corrected = 0.05/216 = 0.000231."

**Validity: Yes.** Multiple testing correction should have been applied.

**Changes in v2:**
- Added Benjamini-Hochberg FDR correction to the reported results.
- Noted that under BH correction, the pass rate would decrease, and reported the estimated corrected rate.
- Analyzed whether failures cluster by dimension (they do: highest_education fails systematically due to the universe mismatch; gender_identity and english_proficiency show elevated failure rates).
- The qualitative conclusion is unchanged (GeoPersona matches input distributions far better than uniform), but the precise pass rate is adjusted downward.

---

### S4. Cramer's V: Bias Correction Missing

> "Cramer's V has a known upward bias. The bias-corrected version (Bergsma, 2013) should be used."

**Validity: Yes.** The bias-corrected V should be reported.

**Changes in v2:**
- Acknowledged the bias correction issue.
- Noted that for the uniform baseline's near-zero V values, a permutation test for significance would be appropriate.
- Added this as a methodological improvement for the revised validation pipeline.

---

### S5. 500 Personas Per Block Group: Stability Not Demonstrated

> "The paper does not report confidence intervals or standard errors, conduct a power analysis, test stability by varying N, or report minimum expected cell counts."

**Validity: Yes.** A single N with a single seed does not demonstrate stability.

**Changes in v2:**
- Acknowledged that results are from a single random seed and that multi-seed stability analysis is needed.
- Noted that for rare categories (probability < 0.02) with N=500, expected cell counts may fall below the chi-squared threshold.
- Added to Future Work: varying N from 100 to 5000 to establish stability curves and minimum viable sample sizes.

---

### A1. Schema Dimensions Discrepancy

> "Only 21 dimensions are implemented in the proof-of-concept, not 1,305."

**Validity: Yes.** The paper implied full-scale implementation when only 21 dimensions were implemented.

**Changes in v2:**
- Explicitly stated in the abstract and throughout that the proof-of-concept implements 21 dimensions (18 Census-conditioned + 3 DAG-constrained non-geo).
- Clarified that the 1,305-dimension schema is a specification, not a fully validated implementation.
- Removed language implying operational coverage of all 1,305 dimensions.

---

### A2. Qualitative Examples Are Cherry-Picked

> "Uniform sampling will occasionally produce plausible personas too. The paper should report the frequency of 'implausible' personas."

**Validity: Yes.** The examples were chosen for maximum contrast.

**Changes in v2:**
- Acknowledged the cherry-picking and removed the most extreme comparison.
- Noted that a systematic implausibility metric is needed for future work.
- Added an honest audit of GeoPersona's own sample personas, identifying contradictions (see response to R2, criticism 3).

---

### A3. Computational Claims Not Substantiated

> "The Census API mode exists in code but was not tested."

**Validity: Yes.**

**Changes in v2:**
- Removed claims about operational scalability to 220,000 block groups.
- Stated honestly that the proof-of-concept covers 12 block groups with cached data.
- Discussed Census API rate limits and storage requirements as engineering challenges for production deployment.

---

### A4. The Paper Claims 91 Census Tables but Uses 15 (or Zero)

> "The abstract says '91 Census tables and 1,447+ variables.' Section 3.2 lists 15 tables. The implementation uses zero Census API calls."

**Validity: Yes.** This is a telescoping exaggeration.

**Changes in v2:**
- Corrected the abstract: the system uses 15 ACS tables (not 91) to condition 18 dimensions.
- Removed "1,447+ variables" from the abstract.
- Disclosed that the proof-of-concept uses representative distributions, not live Census API data.

---

### A5. Joint Distribution Validation Missing

**Validity: Yes.** See response to M4.

---

### Minor Issues 1-5

**Validity: All valid.**

**Changes in v2:**
- Changed "27.2x lower" to "27.2:1 ratio" or "96.3% reduction."
- Added standard errors to reported metrics where possible.
- Removed the misleading claim about capturing joint structure.
- Acknowledged single-seed limitation.
- Noted that the 2% non-binary prior is a uniform national constant.

---

### Questions for Authors

1. **Why not actual Census API data?** The proof-of-concept was developed as a rapid prototype to validate the pipeline architecture. Live Census API integration is implemented in code but was not used for the reported experiments due to the development timeline. This is a significant gap that we now acknowledge explicitly.

2. **KL divergence between synthetic and actual ACS estimates?** We have not computed this. We acknowledge that without this comparison, the fidelity of the representative distributions to actual ACS data is unknown. This is a priority for the next version.

3. **National-level Census marginals baseline?** This is an excellent suggestion that would isolate the contribution of block-group-level conditioning. We acknowledge this as a missing baseline.

4. **Joint distribution validation against PUMS?** We have not performed this. We acknowledge it as essential for establishing the severity of the ecological fallacy in practice.

5. **Base class fallback to uniform for highest_education?** The base class contains a development artifact. The production sampler (GeographicPersonaSamplerWithPriors) uses Census conditioning for all 18 dimensions. We have clarified this in the code documentation.

---

## Response to Reviewer 2 (Domain Expert)

---

### 1. Novelty and Positioning: The Premise Is Misleading

> "The paper's central framing -- that conditioning persona generation on Census demographic distributions is a novel contribution -- is deeply misleading to anyone familiar with the synthetic population literature."

**Validity: Yes.** The reviewer is correct that Census-conditioned population synthesis has a decades-long history. IPF, combinatorial optimization, Bayesian networks, and PUMS-based microsimulation have been producing geographically grounded synthetic populations since the 1990s. The novelty of GeoPersona is NOT using Census data for demographic conditioning.

**Changes in v2:**
- Completely reframed the novelty claim. The contribution is now stated as: integrating Census-based demographic conditioning with the MatrAIx 1,290-dimension behavioral/psychological persona schema. The integration, not the Census conditioning itself, is the contribution.
- Expanded the Related Work section to properly credit IPF, PopGen, synthpop, RTI synth_pop, and the broader synthetic populations literature.
- Acknowledged that the core sampling mechanism (weighted categorical sampling from Census marginals) is a routine data integration technique, not a novel algorithm.
- Positioned the paper as a systems/integration contribution rather than a methodological advance.

---

### 2. Census Data Critique: The "Ground Truth" Is Fabricated

> "The sample_block_groups.json file -- the paper's claimed Census data -- is entirely hand-crafted."

**Validity: Yes.** See response to R1-M1. The validation is circular.

**Changes in v2:** Same as R1-M1.

---

### 3. Persona Quality: The Outputs Are Still Largely Incoherent

> "Manhattan UES, persona 4: age_bracket = '75-84', life_stage = 'Retirement', seniority = 'Retired', but demo_employment_status = 'Full-time'."

**Validity: Yes.** The reviewer identifies real contradictions in the sample output. These are caused by independent marginal sampling: each Census-conditioned dimension is sampled independently, so employment status does not condition on life stage or seniority, and vice versa.

**Specific contradictions confirmed:**
- Manhattan UES persona 4: Retired + Full-time (employment status not constrained by life_stage=Retirement)
- Manhattan UES persona 2: Low income + $200k+ household income (socioeconomic_band and demo_household_income sampled independently)
- Orange County persona 3: Under 5 + Full-time + Married (age does not constrain employment or marital status)
- Orange County persona 4: Under 5 + Full-time + Business & Management (same root cause)
- East LA persona 2: 18-24 + Retired (employment status unconstrained by age)
- Miami Beach persona 3: 5-12 + Retired + Veteran (three-way contradiction)
- Rural Mississippi persona 4: 13-17 + Full-time + Married

**Changes in v2:**
- Added an honest audit of sample persona quality, listing the contradictions found.
- Explained the root cause: the DAG constrains age -> life_stage -> seniority, but employment status, marital status, and veteran status are conditioned only on geography, not on age. This is the independent marginal sampling problem manifesting as semantic incoherence.
- Identified this as the most practically damaging consequence of the ecological fallacy: individual-level implausibility.
- Added to Future Work: extending the DAG with cross-dimensional compatibility masks for at minimum: employment x age, marital status x age, veteran status x age, income band x household income.
- Noted that these additional masks would be straightforward to implement and would eliminate the most egregious contradictions without requiring full joint distribution modeling.

---

### 4. Comparison with MatrAIx: Unfair and Incomplete

> "MatrAIx's strengths are in non-geographic dimensions... The comparison focuses exclusively on the 18 dimensions where GeoPersona has Census data."

**Validity: Partially.** The comparison SHOULD focus on the dimensions where GeoPersona intervenes, since those are the dimensions the paper claims to improve. GeoPersona makes no claim to improve the 1,272 dimensions that remain uniform. However, the reviewer is correct that the overall framing overstates GeoPersona's impact by not acknowledging that 98.6% of dimensions are unchanged.

**Changes in v2:**
- Acknowledged that the comparison surface is limited to the 18 Census-conditioned dimensions.
- Noted that for the remaining 1,267+ dimensions, both systems perform identically (uniform sampling).
- Adjusted the framing: GeoPersona improves the DEMOGRAPHIC FOUNDATION (18 dimensions) upon which the other 1,267 dimensions sit, but does not yet improve those dimensions themselves.

---

### 5. What Is Actually New -- and Is It Publishable?

> "Stripping away the overclaiming, the paper's actual contributions are: (1) a 15-dimension geographic extension to the MatrAIx schema, (2) Census-to-schema crosswalk mappings for 18 dimensions, (3) a proof-of-concept demonstrating that sampling from Census distributions produces Census-like samples."

**Validity: Yes.** This is an accurate and fair characterization of the contribution.

**Changes in v2:**
- Adopted this framing. The paper now presents itself as a systems/integration contribution: the schema extension, the crosswalk mappings, and the proof-of-concept pipeline.
- Removed claims of methodological novelty for the sampling mechanism.
- Positioned appropriately as a workshop/systems paper contribution.

---

### 6. Applications: The Scale Claim Is Unjustified

> "The paper mentions '211M geographically-grounded personas' but the proof-of-concept covers 12 block groups with hand-crafted data."

**Validity: Yes.**

**Changes in v2:**
- Removed the 211M claim from all sections.
- Stated the actual scale: 12 block groups, 6,000 personas generated.
- Framed scalability as a future engineering goal, not a current capability.

---

### 7. Missing Elements

**Validity: All valid.** No ablation study, no downstream evaluation, no comparison with alternative priors, no sensitivity analysis, no joint distribution quantification.

**Changes in v2:**
- Added a comprehensive "Missing Evaluations and Future Work" section acknowledging all of these gaps.
- Noted that each is a concrete, addressable research direction rather than a fundamental obstacle.

---

### 8. Specific Changes Required for Resubmission

**Validity: All valid.** We have adopted or acknowledged each of the 8 specific recommendations.

---

## Response to Reviewer 3 (ML Researcher)

---

### 1. Methods Critique: Where Is the Machine Learning?

> "The entire technical contribution is 'look up a frequency table from the Census Bureau and sample from it instead of sampling uniformly.' There is no machine learning in it."

**Validity: Partially.** The reviewer is correct that GeoPersona contains no machine learning. However, we disagree that this makes the work unsuitable for publication. The paper does not claim to be an ML contribution -- it is a data integration and systems contribution. The reviewer's suggestions (VAE, normalizing flows, GNN-based DAG learning, neural conditional density estimation) are all excellent directions for future work, but they address a different and more ambitious problem (learning joint distributions from data) than the one GeoPersona solves (replacing uniform priors with empirical Census marginals).

**Changes in v2:**
- Removed the p_theta notation inherited from MatrAIx, which implied learnable parameters that do not exist.
- Explicitly stated that GeoPersona is a data integration approach, not a learned model.
- Added the reviewer's ML-based alternatives as promising future directions.
- Repositioned the paper away from ML venues and toward systems/data engineering venues.

---

### 1.1. The DAG Is Not Learned

> "The extended DAG has 28 edges, all hand-specified. The paper provides no evidence that this is the correct dependency structure."

**Validity: Partially.** The reviewer is correct that the DAG is hand-specified. However, for the geographic conditioning edges (geo_block_group_fips -> demographic dimensions), the structure is not arbitrary: it reflects the causal reality that a person's geographic location influences their demographic profile. The question of whether additional edges are needed (e.g., education -> income, age -> employment) is valid and relates directly to the joint distribution problem.

**Changes in v2:**
- Acknowledged that the DAG structure is hand-specified based on domain knowledge.
- Noted that structure learning from PUMS microdata could discover additional within-block-group dependency edges.
- Identified the missing edges (education-income, age-employment, etc.) as the source of the persona contradictions documented in the quality audit.

---

### 1.2. The Value Crosswalks Are Brittle Manual Mappings

> "The proportional splitting strategy is particularly concerning: the authors split Census 'Asian' into 50% East Asian, 30% South Asian, 20% Southeast Asian using 'national subgroup proportions.' These proportions vary dramatically by geography."

**Validity: Yes.** The reviewer is correct that applying national subgroup proportions locally defeats the purpose of geographic conditioning for those specific sub-categories.

**Changes in v2:**
- Acknowledged this limitation explicitly.
- Noted which crosswalks use geographically-varying data and which use fixed national proportions.
- Added to Future Work: using PUMS microdata or detailed Census tables (B02015 for Asian subgroups) at the PUMA or county level to make sub-splits geography-specific.

---

### 2. The Joint Distribution Problem (Critical Flaw)

> "This is the single biggest methodological flaw in the paper."

**Validity: Yes.** See response to R1-M4.

---

### 3. Generalization (US-only, manual dimension addition, behavioral dimensions)

**Validity: All valid.**

**Changes in v2:**
- Acknowledged US-only scope as a fundamental limitation.
- Noted that adding each new dimension requires manual crosswalk design.
- Acknowledged that the 1,267 unconditioned dimensions (personality, values, cognitive styles) remain uniform and that geographic survey data (GSS, ANES, Pew) could provide conditioning signals.

---

### 4. Comparison With Modern Methods

> "The paper's only comparison is against uniform sampling. This is not a serious experimental design."

**Validity: Yes.** See response to R1-M3.

---

### 5. Missing Experiments (downstream, human eval, ablation, sensitivity, cross-validation)

**Validity: All valid.** All are important future work directions.

**Changes in v2:**
- Added a comprehensive "Future Evaluations" section listing all missing experimental dimensions.
- Acknowledged that without downstream task evaluation, we cannot assess whether marginal fidelity translates to practical utility.

---

### 6. Scalability Concerns

**Validity: All valid.** See responses to R1-A3 and R2-6.

---

### 7. Specific Technical Issues

**7.1 Universe Mismatch:** Valid. The B15003 (education, 25+) universe mismatch is documented but similar mismatches for B23025 (16+), B08301 (16+), B12001 (15+), and B21001 (18+) are not discussed.

**7.2 Inconsistent Edge Counts:** Valid. The paper needs a clean, consistent accounting of edges.

**7.3 Backward Compatibility Claim:** Valid. This is trivially true and not worth highlighting.

**Changes in v2:**
- Added a table documenting universe restrictions for all Census tables and their interaction with the full age range of the schema.
- Reconciled edge counts across all representations.
- Removed the backward compatibility claim from the contributions list (retained as a technical note).

---

### Minor Issues

**Validity: All valid.**

**Changes in v2:**
- Changed "27.2x" to median-based reporting.
- Removed p_theta notation.
- Corrected "1,447+ variables" claim.
- Added note on ACS margin of error propagation.
