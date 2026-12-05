"""Transformer kustom untuk feature engineering.

Dipisahkan ke modul sendiri agar model hasil joblib bisa dimuat ulang
oleh aplikasi Streamlit (app.py) tanpa error import.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Membuang fitur yang korelasinya (absolut) di atas ambang dengan fitur lain.

    Dipelajari HANYA dari data latih (fit), sehingga tidak ada kebocoran data.
    Untuk setiap pasangan fitur berkorelasi tinggi, fitur yang muncul belakangan
    dibuang.
    """

    def __init__(self, threshold=0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        corr = X.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        self.columns_to_drop_ = [c for c in upper.columns if (upper[c] > self.threshold).any()]
        self.columns_to_keep_ = [c for c in X.columns if c not in self.columns_to_drop_]
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        return X[self.columns_to_keep_]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.columns_to_keep_)
