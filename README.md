# UnitedSim

Census-conditioned persona generation for the MatrAIx schema.

UnitedSim replaces MatrAIx's uniform categorical priors with empirical distributions from the American Community Survey (ACS) for 18 demographically sensitive dimensions, producing personas whose demographic profiles reflect real US neighborhoods at Census block group resolution.

## Quick Start (Proof of Concept)

No dependencies required -- runs on Python 3.10+ stdlib only.

```bash
python run_proof_of_concept.py
```

This generates 6,000 personas (500 per method x 12 block groups) using representative Census-like distributions and outputs validation results to `results/`.

## Full-Scale US Deployment

### 1. Get a Census API Key

Free signup: https://api.census.gov/data/key_signup.html

```bash
export CENSUS_API_KEY="your_key_here"
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Download Census Data

```bash
# Download all 15 ACS tables for all states (~20-40 min)
python scripts/download_census_data.py

# Convert to UnitedSim distribution format
python scripts/download_census_data.py --convert

# Or download a single state for testing
python scripts/download_census_data.py --state 06  # California
```

### 4. Generate Personas

```bash
# Full US (~240K block groups x 500 personas = ~120M personas)
python scripts/generate_full_us.py

# Single state
python scripts/generate_full_us.py --state 06

# Custom personas per block group
python scripts/generate_full_us.py --personas-per-bg 100
```

### 5. (Optional) Address-Level Placement

```bash
# Download OpenAddresses data
python scripts/download_openaddresses.py

# Spatial join to map addresses to block groups
# Requires Census TIGER/Line shapefiles
python scripts/download_openaddresses.py --geocode
```

## Docker

```bash
docker build -t unitedsimulation .
docker run -e CENSUS_API_KEY=your_key unitedsimulation
```

## Project Structure

```
unitedsimulation/
  schema/
    extended_dimensions.json   # 1,305-dim schema (1,290 MatrAIx + 15 geographic)
    extended_dag.json          # 28-edge DAG specification
    census_mapping.json        # ACS table-to-dimension crosswalks
    supplementary_mapping.json # Additional data source mappings
  data/
    sample_block_groups.json   # 12 representative block group distributions
    census_provider.py         # Census data loading (cache + API modes)
    distributions.py           # Statistical utilities
  engine/
    sampler.py                 # GeographicPersonaSampler (core engine)
    baseline.py                # UniformPersonaSampler (MatrAIx baseline)
    compatibility.py           # DAG compatibility masks
  validation/
    distribution_fidelity.py   # KL divergence, chi-squared tests
    geographic_coherence.py    # Cramer's V, between-group variation
    comparison_report.py       # Report generation
    run_validation.py          # Full validation pipeline
  scripts/
    download_census_data.py    # Census ACS bulk download
    download_openaddresses.py  # Address point download
    generate_full_us.py        # Full-scale generation
  results/                     # Proof-of-concept output
  paper/                       # Paper drafts and reviews
  config.py                    # Central configuration
  run_proof_of_concept.py      # Main entry point
```

## Key Results (Proof of Concept)

| Metric | UnitedSim | Uniform (MatrAIx) |
|:---|---:|---:|
| Mean KL divergence (nats) | 0.0223 | 0.6063 |
| Chi-squared pass rate | 87.5% | 0.0% |
| Mean Cramer's V | 0.2085 | 0.0422 |

## Known Limitations

- **Proof-of-concept data**: Current validation uses representative Census-like distributions, not actual Census API data.
- **Independent marginals**: Dimensions are sampled independently within each block group (ecological fallacy). IPF or copula methods would provide joint distribution guarantees.
- **18/1,305 dimensions**: Only 1.4% of the schema is Census-conditioned; the remaining dimensions inherit MatrAIx's uniform sampling.
- **Persona contradictions**: Independent sampling can produce logically inconsistent personas (e.g., employed toddlers). Additional compatibility masks are needed.
- **Single baseline**: Comparison is against uniform sampling only; national/state/county baselines and IPF methods are needed.

## Census Tables Used

| Table | Description | Dimensions |
|:---|:---|:---|
| B01001 | Sex by Age | age_bracket, gender_identity |
| B03002 | Hispanic/Latino by Race | demo_ethnicity_broad |
| B15003 | Educational Attainment | highest_education |
| B19001 | Household Income | socioeconomic_band, demo_household_income |
| B23025 | Employment Status | demo_employment_status |
| C24030 | Industry by Sex | domain |
| B08301 | Transportation to Work | lstyle_commute_mode |
| B16001 | Language at Home | primary_language |
| C16001 | English Proficiency | english_proficiency |
| B25003 | Housing Tenure | demo_housing_status |
| B12001 | Marital Status | demo_marital_status |
| B27001 | Health Insurance | health_insurance_status |
| B21001 | Veteran Status | demo_veteran_status |
| B28001 | Computers/Internet | lstyle_device_ecosystem |
| B11001 | Household Type | lstyle_household_size |

## License

Code: MIT. Census data: public domain. OpenAddresses: ODbL.
