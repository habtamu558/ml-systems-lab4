# Data card: UCI Adult (Census Income), OpenML version 2

## Source
UCI Machine Learning Repository "Adult" dataset (Becker & Kohavi, 1996), extracted from the
1994 US Census database; loaded with `fetch_openml(name='adult', version=2)`.

## License
CC BY 4.0 as listed by UCI (please re-check the license on the UCI page before submitting).

## Size
- Raw: 48842 rows x 15 columns (14 features + income label)
- After 70/30 stratified split: train 34189 rows, test 14653 rows
- After dropping exact duplicates from train only: train 34165 rows
- Processed matrix: 107 columns after one-hot encoding and derived features
- Positive class (>50K) share: 23.9%

## Task
Predict whether yearly income is >50K. Metrics: accuracy and F1 (positive class >50K).

## Known biases and limitations
- Data are from 1994: the 50K threshold, occupations and wages are outdated.
- Strong class imbalance (about 3 of 4 people earn <=50K) so accuracy alone is misleading.
- Sex is imbalanced (about two thirds male) and race is dominated by one group, so group-level
  performance can differ and models can reproduce historical pay-gap patterns.
- native-country is mostly United States; other countries have very few rows.
- `fnlwgt` is a census sampling weight, not a personal attribute.
- Missing values ('?') appear in workclass, occupation and native-country and are probably not
  missing at random; they were imputed with the train mode.
- Duplicate feature rows with conflicting labels exist (see results/label_audit.json).

## Privacy concerns
- No names or direct identifiers, but age, sex, race, marital status and country are
  quasi-identifiers that can enable re-identification when combined with other data.
- Sensitive attributes (race, sex, marital status) are present; use them only for auditing
  fairness, not to make real decisions about people.

## Reproducibility
- Seed 42, config in `config.yaml`, run with `python run_pipeline.py`.
- Processed-data SHA256: `1050f4aebc61c0cd9c98320f7c8b374b578f6a19e99308345707cc705a14bbe2`
