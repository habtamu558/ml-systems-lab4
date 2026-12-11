"""Custom scikit-learn transformers and feature engineering.

Kept in its own module (not inside run_pipeline.py) so that the file saved with
joblib.dump can be loaded again later from any script.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class PercentileClipper(BaseEstimator, TransformerMixin):
    """Clip every column to the [lower, upper] percentiles learned in fit().

    fit() is called on TRAIN data only, so the test set never influences the
    clipping limits (this is what "leakage-free" means in practice).
    """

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


DERIVED = ["capital_net", "hours_per_age"]


def add_derived_features(df):
    """Stateless row-wise features: nothing is learned, so no leakage risk."""
    out = df.copy()
    out["capital_net"] = out["capital-gain"] - out["capital-loss"]
    # age is 17-90 in Adult, but guard against division by zero anyway
    out["hours_per_age"] = out["hours-per-week"] / (out["age"] - 16).clip(lower=1)
    return out