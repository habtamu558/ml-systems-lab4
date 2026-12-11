"""Lab 4 - reproducible, leakage-free data pipeline for UCI Adult.

Run everything with ONE command:   python run_pipeline.py

Steps (matching the lab tasks):
  2. ingest      - read raw data, save it untouched, log shape
  3. validate    - schema / range / missing / label checks (report only, never drop)
  4. clean       - split FIRST, then fit imputer + clipper on train only
  5. engineer    - compare LogisticRegression with and without derived features
  6. label audit - duplicate-conflict audit + 50-row sample for manual checking
  7. hash + card - SHA256 of processed data, manifest YAML, data_card.md
"""
import hashlib
import json
import logging
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from custom_transformers import DERIVED, PercentileClipper, add_derived_features

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"

NUMERIC = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CATEGORICAL = ["workclass", "education", "marital-status", "occupation",
               "relationship", "race", "sex", "native-country"]
FEATURES = NUMERIC + CATEGORICAL            # the 14 input features
TARGET_RAW, TARGET = "class", "income"      # OpenML calls the label "class"

SCHEMA = {
    "age": "int", "workclass": "category", "fnlwgt": "int", "education": "category",
    "education-num": "int", "marital-status": "category", "occupation": "category",
    "relationship": "category", "race": "category", "sex": "category",
    "capital-gain": "int", "capital-loss": "int", "hours-per-week": "int",
    "native-country": "category", "income": "category",
}
RANGES = {"age": (17, 90), "hours-per-week": (1, 99),
          "capital-gain": (0, 99999), "capital-loss": (0, 4356)}

log = logging.getLogger("lab4")


# ----------------------------------------------------------------- helpers
def sha256_files(paths):
    h = hashlib.sha256()
    for p in paths:
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def setup_logging():
    RESULTS.mkdir(exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s | %(levelname)s | %(message)s"
    logging.basicConfig(level=logging.INFO, format=fmt, handlers=[
        logging.FileHandler(RESULTS / "pipeline.log", mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout)])


# --------------------------------------------------------- task 2: ingest
def ingest(cfg):
    bunch = fetch_openml(name=cfg["dataset"]["name"], version=cfg["dataset"]["version"],
                         as_frame=True)
    raw = bunch.frame
    raw_path = RAW_DIR / "adult_raw.csv"
    raw.to_csv(raw_path, index=False, lineterminator="\n")   # saved exactly as downloaded
    rows, cols = raw.shape
    log.info("INGEST: %d rows, %d columns (expected %d x %d)", rows, cols,
             cfg["dataset"]["expected_rows"], cfg["dataset"]["expected_cols"])
    if (rows, cols) != (cfg["dataset"]["expected_rows"], cfg["dataset"]["expected_cols"]):
        log.warning("INGEST: shape differs from the lab's expected shape!")
    log.info("INGEST: raw sha256 = %s", sha256_files([raw_path]))
    # in-memory rename only (the file on disk keeps the original name 'class')
    return raw.rename(columns={TARGET_RAW: TARGET}), sha256_files([raw_path])


# ------------------------------------------------------- task 3: validate
def validate(df):
    rep = {"rows": int(len(df)), "cols": int(df.shape[1]), "types": {}, "missing": {},
           "range_violations": {}, "label_check": {}, "extra_checks": {}}

    for col, kind in SCHEMA.items():
        s = df[col]
        if kind == "int":
            ok = pd.api.types.is_integer_dtype(s) or (
                pd.api.types.is_float_dtype(s) and s.notna().all() and bool((s % 1 == 0).all()))
        else:
            ok = isinstance(s.dtype, pd.CategoricalDtype) or not pd.api.types.is_numeric_dtype(s)
        rep["types"][col] = {"expected": kind, "actual": str(s.dtype), "ok": bool(ok)}

    for col in df.columns:
        s = df[col]
        q = 0
        if not pd.api.types.is_numeric_dtype(s):
            q = int((s.astype(str).str.strip() == "?").sum())
        rep["missing"][col] = {"nan": int(s.isna().sum()), "question_mark": q}

    for col, (lo, hi) in RANGES.items():
        s = df[col]
        bad = s.notna() & ~s.between(lo, hi)
        rep["range_violations"][col] = {
            "allowed": [lo, hi], "violations": int(bad.sum()),
            "observed_min": float(s.min()), "observed_max": float(s.max()),
            "example_row_indices": [int(i) for i in df.index[bad][:5]]}

    labels = sorted(df[TARGET].astype(str).str.strip().unique())
    rep["label_check"] = {"observed": labels,
                          "ok": set(labels) == {"<=50K", ">50K"}}
    g = df.groupby("education", observed=True)["education-num"].nunique()
    rep["extra_checks"]["education_vs_education-num_inconsistent_groups"] = int((g > 1).sum())
    rep["extra_checks"]["exact_duplicate_rows_in_full_data(not dropped)"] = int(df.duplicated().sum())

    n_bad_types = sum(not v["ok"] for v in rep["types"].values())
    n_bad_range = sum(v["violations"] for v in rep["range_violations"].values())
    rep["summary"] = {"type_violations": n_bad_types, "range_violations": n_bad_range}
    log.info("VALIDATE: %d type violations, %d range violations, labels ok=%s",
             n_bad_types, n_bad_range, rep["label_check"]["ok"])
    for c, m in rep["missing"].items():
        if m["nan"] or m["question_mark"]:
            log.info("VALIDATE: missing in %-15s NaN=%d  '?'=%d", c, m["nan"], m["question_mark"])

    (RESULTS / "validation_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    md = ["# Validation report", "", f"Rows: {rep['rows']}  |  Columns: {rep['cols']}", "",
          "## Types", "| column | expected | actual | ok |", "|---|---|---|---|"]
    md += [f"| {c} | {v['expected']} | {v['actual']} | {v['ok']} |" for c, v in rep["types"].items()]
    md += ["", "## Range violations (rows are reported, NOT dropped)",
           "| column | allowed | violations | observed min | observed max |", "|---|---|---|---|---|"]
    md += [f"| {c} | {v['allowed']} | {v['violations']} | {v['observed_min']} | {v['observed_max']} |"
           for c, v in rep["range_violations"].items()]
    md += ["", "## Missing values (NaN or '?')", "| column | NaN | '?' |", "|---|---|---|"]
    md += [f"| {c} | {m['nan']} | {m['question_mark']} |" for c, m in rep["missing"].items()
           if m["nan"] or m["question_mark"]]
    md += ["", "## Labels", f"Observed: {labels} -> ok = {rep['label_check']['ok']}", "",
           "## Extra checks"] + [f"- {k}: {v}" for k, v in rep["extra_checks"].items()]
    (RESULTS / "validation_report.md").write_text("\n".join(md), encoding="utf-8")
    return rep


# ------------------------------------------------------ task 6: label audit
def label_audit(df, cfg):
    work = df.copy()
    for c in CATEGORICAL:
        work[c] = work[c].astype("object")
    out = {}
    for name, cols in [("all 14 features", FEATURES),
                       ("14 features without fnlwgt", [c for c in FEATURES if c != "fnlwgt"])]:
        g = work.groupby(cols, dropna=False)[TARGET].agg(["nunique", "size"])
        conflict = g[(g["nunique"] > 1)]
        out[name] = {"conflicting_feature_groups": int(len(conflict)),
                     "rows_involved": int(conflict["size"].sum())}
        log.info("LABEL AUDIT (%s): %d conflicting groups, %d rows involved",
                 name, len(conflict), int(conflict["size"].sum()))

    sample = df.sample(cfg["audit_sample_size"], random_state=cfg["seed"]).copy()
    sample.insert(0, "row_index", sample.index)
    sample["manual_check_ok"] = ""      # <- YOU fill this in (yes / describe the problem)
    sample.to_csv(RESULTS / "label_audit_sample_50.csv", index=False)
    bad = sum(int((~sample[c].between(lo, hi)).sum()) for c, (lo, hi) in RANGES.items())
    out["sample_automatic_range_violations"] = bad
    log.info("LABEL AUDIT: saved 50-row sample (%d automatic range violations in it)", bad)
    (RESULTS / "label_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# --------------------------------------------------- task 4: cleaning
def normalise_missing(df):
    """Stateless formatting fix: strip spaces and turn '?' into real NaN."""
    out = df.copy()
    for c in CATEGORICAL:
        s = out[c].astype("object")
        s = s.where(s.isna(), s.astype(str).str.strip())
        out[c] = s.mask(s == "?", np.nan)
    return out


def build_preprocessor(numeric_cols, cfg):
    lo, hi = cfg["clip_percentiles"]
    num = Pipeline([("impute", SimpleImputer(strategy="median")),
                    ("clip", PercentileClipper(lo, hi)),
                    ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, numeric_cols), ("cat", cat, CATEGORICAL)],
                             verbose_feature_names_out=False)


# --------------------------------------------------- task 5: evaluation
def evaluate(Xtr, ytr, Xte, yte, use_derived, cfg):
    if use_derived:
        Xtr, Xte = add_derived_features(Xtr), add_derived_features(Xte)
    numeric_cols = NUMERIC + (DERIVED if use_derived else [])
    cols = numeric_cols + CATEGORICAL
    model = Pipeline([("prep", build_preprocessor(numeric_cols, cfg)),
                      ("clf", LogisticRegression(max_iter=1000, random_state=cfg["seed"]))])
    model.fit(Xtr[cols], ytr)                    # everything is fitted on TRAIN only
    pred = model.predict(Xte[cols])
    metrics = {"accuracy": float(accuracy_score(yte, pred)), "f1": float(f1_score(yte, pred))}
    return metrics, model, Xtr[cols], Xte[cols]


def write_data_card(cfg, info):
    card = f"""# Data card: UCI Adult (Census Income), OpenML version {cfg['dataset']['version']}

## Source
UCI Machine Learning Repository "Adult" dataset (Becker & Kohavi, 1996), extracted from the
1994 US Census database; loaded with `fetch_openml(name='adult', version=2)`.

## License
CC BY 4.0 as listed by UCI (please re-check the license on the UCI page before submitting).

## Size
- Raw: {info['raw_rows']} rows x {info['raw_cols']} columns (14 features + income label)
- After 70/30 stratified split: train {info['n_train_raw']} rows, test {info['n_test']} rows
- After dropping exact duplicates from train only: train {info['n_train_clean']} rows
- Processed matrix: {info['n_features_out']} columns after one-hot encoding and derived features
- Positive class (>50K) share: {info['pos_rate']:.1%}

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
- Seed {cfg['seed']}, config in `config.yaml`, run with `python run_pipeline.py`.
- Processed-data SHA256: `{info['hash']}`
"""
    (ROOT / "data_card.md").write_text(card, encoding="utf-8")


# ------------------------------------------------------------------- main
def main():
    setup_logging()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))

    df, raw_hash = ingest(cfg)                                   # task 2
    validate(df)                                                 # task 3
    audit = label_audit(df, cfg)                                 # task 6

    # task 4: SPLIT FIRST, before anything is learned from the data
    y = (df[TARGET].astype(str).str.strip() == ">50K").astype(int)
    X = df[FEATURES]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=cfg["test_size"],
                                          stratify=y, random_state=cfg["seed"])
    n_train_raw = len(Xtr)
    log.info("SPLIT: train=%d test=%d (stratified, seed=%d)", len(Xtr), len(Xte), cfg["seed"])
    Xtr, Xte = normalise_missing(Xtr), normalise_missing(Xte)

    dup = Xtr.assign(_y=ytr).duplicated()                        # train only; test untouched
    log.info("CLEAN: dropping %d exact duplicate rows from TRAIN only", int(dup.sum()))
    Xtr, ytr = Xtr[~dup], ytr[~dup]

    # task 5: with and without derived features
    base, _, _, _ = evaluate(Xtr, ytr, Xte, yte, False, cfg)
    full, model, Xtr_c, Xte_c = evaluate(Xtr, ytr, Xte, yte, True, cfg)
    pre = model.named_steps["prep"]
    log.info("LOGREG without derived features: acc=%.4f f1=%.4f", base["accuracy"], base["f1"])
    log.info("LOGREG with derived features:    acc=%.4f f1=%.4f", full["accuracy"], full["f1"])

    joblib.dump(pre, RESULTS / "preprocessor.joblib")
    log.info("Saved fitted preprocessor to results/preprocessor.joblib")

    # trained classifier + full pipeline (preprocessor + classifier) + metrics file
    joblib.dump(model.named_steps["clf"], RESULTS / "classifier.joblib")
    joblib.dump(model, RESULTS / "model_pipeline.joblib")
    metrics = {"seed": cfg["seed"], "train_rows": int(len(Xtr_c)), "test_rows": int(len(Xte_c)),
               "without_derived": base, "with_derived": full}
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    log.info("Saved results/classifier.joblib, results/model_pipeline.joblib, results/metrics.json")

    # processed dataset + hash (task 7)
    names = pre.get_feature_names_out()
    paths = []
    for tag, Xp, yp in [("train", Xtr_c, ytr), ("test", Xte_c, yte)]:
        out = pd.DataFrame(pre.transform(Xp), columns=names)
        out[TARGET] = yp.to_numpy()
        p = PROC_DIR / f"adult_{tag}_processed.csv"
        out.to_csv(p, index=False, float_format="%.6f", lineterminator="\n")
        paths.append(p)
    data_hash = sha256_files(paths)
    log.info("PROCESSED DATA SHA256: %s", data_hash)

    manifest = {
        "config": cfg,
        "raw_sha256": raw_hash,
        "processed_sha256": data_hash,
        "processed_files": [p.name for p in paths],
        "shapes": {"train_rows": int(len(Xtr_c)), "test_rows": int(len(Xte_c)),
                   "n_features_out": int(len(names))},
        "metrics": {"without_derived": base, "with_derived": full},
        "label_audit": audit,
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
    }
    (RESULTS / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False),
                                           encoding="utf-8")
    write_data_card(cfg, {"raw_rows": df.shape[0], "raw_cols": df.shape[1],
                          "n_train_raw": n_train_raw, "n_test": len(Xte),
                          "n_train_clean": len(Xtr), "n_features_out": len(names),
                          "pos_rate": float(y.mean()), "hash": data_hash})
    log.info("DONE. See the results/ folder and data_card.md")


if __name__ == "__main__":
    main()