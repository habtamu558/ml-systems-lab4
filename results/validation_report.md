# Validation report

Rows: 48842  |  Columns: 15

## Types
| column | expected | actual | ok |
|---|---|---|---|
| age | int | int64 | True |
| workclass | category | category | True |
| fnlwgt | int | int64 | True |
| education | category | category | True |
| education-num | int | int64 | True |
| marital-status | category | category | True |
| occupation | category | category | True |
| relationship | category | category | True |
| race | category | category | True |
| sex | category | category | True |
| capital-gain | int | int64 | True |
| capital-loss | int | int64 | True |
| hours-per-week | int | int64 | True |
| native-country | category | category | True |
| income | category | category | True |

## Range violations (rows are reported, NOT dropped)
| column | allowed | violations | observed min | observed max |
|---|---|---|---|---|
| age | [17, 90] | 0 | 17.0 | 90.0 |
| hours-per-week | [1, 99] | 0 | 1.0 | 99.0 |
| capital-gain | [0, 99999] | 0 | 0.0 | 99999.0 |
| capital-loss | [0, 4356] | 0 | 0.0 | 4356.0 |

## Missing values (NaN or '?')
| column | NaN | '?' |
|---|---|---|
| workclass | 2799 | 0 |
| occupation | 2809 | 0 |
| native-country | 857 | 0 |

## Labels
Observed: ['<=50K', '>50K'] -> ok = True

## Extra checks
- education_vs_education-num_inconsistent_groups: 0
- exact_duplicate_rows_in_full_data(not dropped): 52