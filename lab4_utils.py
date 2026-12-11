import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

NUM_COLS = ["age", "fnlwgt", "education-num", "capital-gain",
            "capital-loss", "hours-per-week"]
CAT_COLS = ["workclass", "education", "marital-status", "occupation",
            "relationship", "race", "sex", "native-country"]
DERIVED = ["capital_net", "hours_per_age"]
TARGET = "income"

SCHEMA = {**{c: "int" for c in NUM_COLS},
          **{c: "category" for c in CAT_COLS + [TARGET]}}
MISSING_ALLOWED = {"workclass", "occupation", "native-country"}
ALLOWED_VALUES = {"sex": {"Male", "Female"}, "income": {"<=50K", ">50K"}}


# ---------- Validation (Q3) ----------
def validate(df, cfg):
    rep = {"type_violations": [], "range_violations": {}, "missing_counts": {},
           "unexpected_nulls": {}, "bad_category_values": {}, "duplicates": {}}
    for col, kind in SCHEMA.items():
        if col not in df.columns:
            rep["type_violations"].append({"column": col, "problem": "missing column"})
            continue
        s = df[col]
        if kind == "int":
            ok = pd.api.types.is_integer_dtype(s)
        else:
            ok = isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object
        if not ok:
            rep["type_violations"].append(
                {"column": col, "expected": kind, "found": str(s.dtype)})
    for col, (lo, hi) in cfg["ranges"].items():
        bad = (df[col] < lo) | (df[col] > hi)
        rep["range_violations"][col] = int(bad.sum())
    for col in df.columns:
        s = df[col].astype(object)
        n_missing = int((s.isna() | (s == "?")).sum())   # '?' or NaN = missing
        rep["missing_counts"][col] = n_missing
        if n_missing and col not in MISSING_ALLOWED:
            rep["unexpected_nulls"][col] = n_missing
    for col, allowed in ALLOWED_VALUES.items():
        found = set(df[col].dropna().astype(str).unique())
        rep["bad_category_values"][col] = sorted(found - allowed)
    rep["duplicates"]["exact_duplicate_rows"] = int(df.duplicated().sum())
    return rep


def write_md(report, path):
    lines = ["# Validation report", ""]
    for k, v in report.items():
        lines += [f"## {k}", "```json", json.dumps(v, indent=2, default=str), "```", ""]
    Path(path).write_text("\n".join(lines))


# ---------- Label quality (Q6) ----------
def duplicate_conflicts(df, target=TARGET):
    """Rows with identical features but different income labels."""
    t = df.astype(str)
    feats = [c for c in t.columns if c != target]
    n_labels = t.groupby(feats)[target].transform("nunique")
    conflict = t[n_labels > 1]
    return {"conflicting_groups": int(conflict.drop_duplicates(subset=feats).shape[0]),
            "conflicting_rows": int(len(conflict))}


def impossible_value_checks(df):
    out = {}
    m = df.groupby("education", observed=True)["education-num"].nunique()
    out["education_with_multiple_education_num"] = m[m > 1].index.astype(str).tolist()
    out["husband_but_female"] = int(((df["relationship"] == "Husband") & (df["sex"] == "Female")).sum())
    out["wife_but_male"] = int(((df["relationship"] == "Wife") & (df["sex"] == "Male")).sum())
    out["age_under_20_with_masters_or_higher"] = int(
        (df["education"].isin(["Masters", "Doctorate", "Prof-school"]) & (df["age"] < 20)).sum())
    return out


# ---------- Transformers (Q4, Q5) ----------
class PercentileClipper(BaseEstimator, TransformerMixin):
    """Learns the 1st/99th percentile on TRAIN (fit), clips any data (transform)."""
    def __init__(self, lower=1, upper=99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.low_ = np.percentile(X, self.lower, axis=0)
        self.high_ = np.percentile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def clean_frame(X):
    """Stateless: turn '?' into NaN, make types consistent. Uses no statistics -> no leakage."""
    X = X.copy()
    for c in CAT_COLS:
        s = X[c].astype(object)
        X[c] = s.where(s != "?", np.nan)
    X[NUM_COLS] = X[NUM_COLS].astype(float)
    return X


def clean_and_derive(X):
    """Same as clean_frame + 2 derived features (row-by-row math, so no leakage)."""
    X = clean_frame(X)
    X["capital_net"] = X["capital-gain"] - X["capital-loss"]
    X["hours_per_age"] = X["hours-per-week"] / (X["age"] - 16)   # age >= 17, so no /0
    return X


# ---------- Hash (Q7) ----------
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()