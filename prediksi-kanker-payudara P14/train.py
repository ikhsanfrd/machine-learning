"""Mini Project End-to-End (CRISP-DM): Prediksi Kanker Payudara.

Dataset : Breast Cancer Wisconsin (Diagnostic), UCI Repository
          (disertakan di scikit-learn, 569 sampel, 30 fitur numerik).
Model   : Logistic Regression, Random Forest, SVM (+ tuning GridSearchCV).
Metrik  : F1-Score (kelas positif = ganas/malignant), plus Recall & ROC-AUC.

Jalankan: python train.py
Keluaran: folder `output/` (grafik, tabel hasil, model.joblib, meta.json)
"""
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from fitur import CorrelationFilter

warnings.filterwarnings("ignore")
SEED = 42
OUT = Path("output")
OUT.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")

# ---------------------------------------------------------------------------
# 1. DATA UNDERSTANDING
# ---------------------------------------------------------------------------
raw = load_breast_cancer(as_frame=True)
df = raw.frame.copy()
# Di scikit-learn: 0 = malignant, 1 = benign. Kita balik agar 1 = GANAS (kelas positif),
# karena kesalahan terburuk dalam konteks medis adalah melewatkan kasus ganas.
df["target"] = 1 - df["target"]
FEATURES = [c for c in df.columns if c != "target"]

print("=== DATA UNDERSTANDING ===")
print("Dimensi data      :", df.shape)
print("Missing value     :", int(df.isna().sum().sum()))
print("Duplikat baris    :", int(df.duplicated().sum()))
dist = df["target"].value_counts().sort_index()
print("Distribusi kelas  : jinak =", dist[0], "| ganas =", dist[1],
      f"({dist[1] / len(df):.1%} ganas)")

# Outlier (aturan IQR) per fitur
q1, q3 = df[FEATURES].quantile(0.25), df[FEATURES].quantile(0.75)
iqr = q3 - q1
outlier_count = ((df[FEATURES] < q1 - 1.5 * iqr) | (df[FEATURES] > q3 + 1.5 * iqr)).sum()
outlier_total_rows = int(((df[FEATURES] < q1 - 1.5 * iqr) | (df[FEATURES] > q3 + 1.5 * iqr)).any(axis=1).sum())
print("Baris dgn >=1 outlier (IQR):", outlier_total_rows, "dari", len(df))

# Grafik: distribusi kelas
fig, ax = plt.subplots(figsize=(4.5, 3.6))
sns.countplot(x=df["target"].map({0: "Jinak", 1: "Ganas"}), order=["Jinak", "Ganas"],
              palette=["#4C78A8", "#E45756"], ax=ax)
for p in ax.patches:
    ax.annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom")
ax.set_xlabel("Diagnosis")
ax.set_ylabel("Jumlah sampel")
ax.set_title("Distribusi Kelas")
fig.tight_layout()
fig.savefig(OUT / "01_distribusi_kelas.png", dpi=150)
plt.close(fig)

# Grafik: korelasi fitur (heatmap)
fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(df[FEATURES].corr(), cmap="coolwarm", center=0, ax=ax,
            xticklabels=True, yticklabels=True, cbar_kws={"shrink": 0.7})
ax.set_title("Matriks Korelasi 30 Fitur")
plt.setp(ax.get_xticklabels(), fontsize=7)
plt.setp(ax.get_yticklabels(), fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "02_korelasi_fitur.png", dpi=150)
plt.close(fig)

# Grafik: 6 fitur paling berkorelasi dengan target
corr_target = df[FEATURES].corrwith(df["target"]).abs().sort_values(ascending=False)
top6 = list(corr_target.index[:6])
fig, axes = plt.subplots(2, 3, figsize=(11, 6))
for ax, feat in zip(axes.ravel(), top6):
    sns.boxplot(data=df, x=df["target"].map({0: "Jinak", 1: "Ganas"}), y=feat,
                order=["Jinak", "Ganas"], palette=["#4C78A8", "#E45756"], ax=ax)
    ax.set_xlabel("")
    ax.set_title(feat, fontsize=9)
fig.suptitle("Boxplot 6 Fitur dengan Korelasi Tertinggi terhadap Diagnosis")
fig.tight_layout()
fig.savefig(OUT / "03_boxplot_top6.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# 2. DATA PREPARATION
# ---------------------------------------------------------------------------
X, y = df[FEATURES], df["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED
)
print("\n=== DATA PREPARATION ===")
print("Train:", X_train.shape, "| Test:", X_test.shape)
print("Proporsi ganas  train/test:",
      f"{y_train.mean():.3f} / {y_test.mean():.3f}")

# Fitur yang akan dibuang oleh CorrelationFilter (ditentukan dari data latih saja)
cf = CorrelationFilter(threshold=0.95).fit(X_train)
print(f"Fitur dibuang (|r|>0.95): {len(cf.columns_to_drop_)} -> {cf.columns_to_drop_}")
print(f"Fitur tersisa           : {len(cf.columns_to_keep_)}")


def make_pipe(clf):
    """Pipeline identik untuk semua model -> perbandingan adil, tanpa data leakage."""
    return Pipeline([
        ("corr", CorrelationFilter(threshold=0.95)),
        ("scaler", StandardScaler()),
        ("clf", clf),
    ])


# ---------------------------------------------------------------------------
# 3. MODELING (baseline + tuning)
# ---------------------------------------------------------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

models = {
    "Logistic Regression": (
        LogisticRegression(max_iter=5000, random_state=SEED),
        {"clf__C": [0.01, 0.1, 1, 10, 100], "clf__penalty": ["l2"],
         "clf__class_weight": [None, "balanced"]},
    ),
    "Random Forest": (
        RandomForestClassifier(random_state=SEED, n_jobs=-1),
        {"clf__n_estimators": [100, 300], "clf__max_depth": [None, 5, 10],
         "clf__min_samples_split": [2, 5], "clf__min_samples_leaf": [1, 2]},
    ),
    "SVM (RBF)": (
        SVC(kernel="rbf", probability=True, random_state=SEED),
        {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", 0.01, 0.001],
         "clf__class_weight": [None, "balanced"]},
    ),
}

scoring = {"f1": "f1", "recall": "recall", "precision": "precision",
           "roc_auc": "roc_auc", "accuracy": "accuracy"}

print("\n=== MODELING ===")
rows, tuned_models, best_params = [], {}, {}
for name, (clf, grid) in models.items():
    # (a) baseline: hyperparameter default
    t0 = time.time()
    base = cross_validate(make_pipe(clf), X_train, y_train, cv=cv, scoring=scoring)
    base_f1 = base["test_f1"].mean()

    # (b) tuning dengan GridSearchCV (optimasi F1)
    gs = GridSearchCV(make_pipe(clf), grid, scoring="f1", cv=cv, n_jobs=-1, refit=True)
    gs.fit(X_train, y_train)
    train_time = time.time() - t0
    tuned_models[name] = gs.best_estimator_
    best_params[name] = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}

    # CV lengkap untuk model terbaik hasil tuning
    tuned_cv = cross_validate(gs.best_estimator_, X_train, y_train, cv=cv, scoring=scoring)

    # (c) evaluasi pada data uji (hanya sekali, setelah semua keputusan dibuat)
    est = gs.best_estimator_
    t1 = time.time()
    y_pred = est.predict(X_test)
    infer_ms = (time.time() - t1) / len(X_test) * 1000
    y_proba = est.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    rows.append({
        "Model": name,
        "CV F1 (default)": base_f1,
        "CV F1 (tuned)": tuned_cv["test_f1"].mean(),
        "CV F1 std": tuned_cv["test_f1"].std(),
        "CV Recall": tuned_cv["test_recall"].mean(),
        "CV Precision": tuned_cv["test_precision"].mean(),
        "CV ROC-AUC": tuned_cv["test_roc_auc"].mean(),
        "Test Accuracy": accuracy_score(y_test, y_pred),
        "Test Precision": precision_score(y_test, y_pred),
        "Test Recall": recall_score(y_test, y_pred),
        "Test F1": f1_score(y_test, y_pred),
        "Test ROC-AUC": roc_auc_score(y_test, y_proba),
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
        "Waktu tuning (s)": train_time,
        "Inferensi (ms/sampel)": infer_ms,
    })
    print(f"\n{name}\n  Best params : {best_params[name]}")
    print(f"  CV F1 default -> tuned : {base_f1:.4f} -> {tuned_cv['test_f1'].mean():.4f}"
          f" (+/- {tuned_cv['test_f1'].std():.4f})")
    print(f"  Test F1 / Recall / AUC : {rows[-1]['Test F1']:.4f} / "
          f"{rows[-1]['Test Recall']:.4f} / {rows[-1]['Test ROC-AUC']:.4f}")
    print(f"  Confusion (TN FP FN TP): {tn} {fp} {fn} {tp}")

res = pd.DataFrame(rows).set_index("Model")
res.to_csv(OUT / "hasil_perbandingan.csv")
with open(OUT / "best_params.json", "w") as f:
    json.dump(best_params, f, indent=2, default=str)

# ---------------------------------------------------------------------------
# 4. EVALUATION
# ---------------------------------------------------------------------------
print("\n=== EVALUATION ===")
print(res[["CV F1 (default)", "CV F1 (tuned)", "CV Recall", "Test F1",
           "Test Recall", "Test ROC-AUC", "FN", "FP"]].round(4).to_string())

# Aturan pemilihan model (ditetapkan dari data latih / CV, BUKAN dari data uji):
#   1) ambil model dgn CV F1 (tuned) tertinggi;
#   2) jika ada model lain dalam selisih <= 0.01, pilih yang paling interpretable
#      (Logistic Regression > Random Forest > SVM).
interpret_rank = {"Logistic Regression": 0, "Random Forest": 1, "SVM (RBF)": 2}
top_cv = res["CV F1 (tuned)"].max()
candidates = res[res["CV F1 (tuned)"] >= top_cv - 0.01].index.tolist()
best_name = sorted(candidates, key=lambda n: interpret_rank[n])[0]
print(f"\nKandidat (selisih CV F1 <= 0.01 dari terbaik): {candidates}")
print("MODEL TERPILIH:", best_name)

# Grafik: perbandingan CV F1 default vs tuned
fig, ax = plt.subplots(figsize=(7, 4))
x = np.arange(len(res))
w = 0.38
b1 = ax.bar(x - w / 2, res["CV F1 (default)"], w, label="Default", color="#9ecae1")
b2 = ax.bar(x + w / 2, res["CV F1 (tuned)"], w, yerr=res["CV F1 std"], capsize=3,
            label="Setelah tuning", color="#3182bd")
for bars in (b1, b2):
    for b in bars:
        ax.annotate(f"{b.get_height():.3f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=8, xytext=(0, 3), textcoords="offset points")
ax.set_xticks(x)
ax.set_xticklabels(res.index)
lo = min(res["CV F1 (default)"].min(), res["CV F1 (tuned)"].min()) - 0.05
ax.set_ylim(max(0, lo), 1.0)
ax.set_ylabel("F1-Score (5-fold Stratified CV)")
ax.set_title("Perbandingan Performa Model: Default vs Tuning")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "04_perbandingan_model.png", dpi=150)
plt.close(fig)

# Grafik: confusion matrix 3 model
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, (name, est) in zip(axes, tuned_models.items()):
    ConfusionMatrixDisplay.from_estimator(
        est, X_test, y_test, display_labels=["Jinak", "Ganas"], cmap="Blues",
        colorbar=False, ax=ax)
    ax.set_title(name)
    ax.grid(False)
fig.suptitle("Confusion Matrix pada Data Uji")
fig.tight_layout()
fig.savefig(OUT / "05_confusion_matrix.png", dpi=150)
plt.close(fig)

# Grafik: kurva ROC
fig, ax = plt.subplots(figsize=(5.5, 4.5))
for name, est in tuned_models.items():
    RocCurveDisplay.from_estimator(est, X_test, y_test, name=name, ax=ax)
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_title("Kurva ROC pada Data Uji")
fig.tight_layout()
fig.savefig(OUT / "06_roc_curve.png", dpi=150)
plt.close(fig)

# Grafik: interpretasi model terpilih
best = tuned_models[best_name]
kept = list(best.named_steps["corr"].columns_to_keep_)
clf = best.named_steps["clf"]
if hasattr(clf, "coef_"):
    imp = pd.Series(clf.coef_[0], index=kept).sort_values(key=np.abs, ascending=False).head(10)
    title, xlabel = f"10 Koefisien Terbesar ({best_name}, fitur terstandarisasi)", "Koefisien"
elif hasattr(clf, "feature_importances_"):
    imp = pd.Series(clf.feature_importances_, index=kept).sort_values(ascending=False).head(10)
    title, xlabel = f"10 Fitur Terpenting ({best_name})", "Importance"
else:
    # Model tanpa koefisien/importance bawaan (mis. SVM RBF): pakai permutation importance
    # pada data uji (penurunan F1 saat sebuah fitur diacak), dihitung pada fitur asli.
    from sklearn.inspection import permutation_importance
    pi = permutation_importance(best, X_test, y_test, scoring="f1", n_repeats=30,
                                random_state=SEED, n_jobs=-1)
    imp = pd.Series(pi.importances_mean, index=X_test.columns).sort_values(ascending=False).head(10)
    title = f"10 Fitur Terpenting ({best_name}, permutation importance)"
    xlabel = "Penurunan F1 saat fitur diacak"
if imp is not None:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    imp.sort_values().plot.barh(ax=ax, color=["#E45756" if v > 0 else "#4C78A8" for v in imp.sort_values()])
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    fig.tight_layout()
    fig.savefig(OUT / "07_interpretasi_model.png", dpi=150)
    plt.close(fig)
    imp.to_csv(OUT / "interpretasi_top10.csv", header=["nilai"])
    print("\nTop-10 interpretasi:\n", imp.round(3).to_string())

print("\nClassification report (model terpilih, data uji):")
rep = classification_report(y_test, best.predict(X_test), target_names=["Jinak", "Ganas"], digits=4)
print(rep)
(OUT / "classification_report.txt").write_text(rep)

# ---------------------------------------------------------------------------
# 5. DEPLOYMENT (simpan artefak untuk Streamlit)
# ---------------------------------------------------------------------------
joblib.dump(best, OUT / "model.joblib")
meta = {
    "model_name": best_name,
    "best_params": best_params[best_name],
    "features": FEATURES,
    "kept_features": kept,
    "feature_stats": {
        c: {"min": float(df[c].min()), "max": float(df[c].max()),
            "mean": float(df[c].mean()), "median": float(df[c].median())}
        for c in FEATURES
    },
    "sample_benign": X_test[y_test == 0].iloc[0].to_dict(),
    "sample_malignant": X_test[y_test == 1].iloc[0].to_dict(),
    "test_metrics": {k: float(res.loc[best_name, k]) for k in
                     ["Test Accuracy", "Test Precision", "Test Recall", "Test F1", "Test ROC-AUC"]},
}
with open(OUT / "meta.json", "w") as f:
    json.dump(meta, f, indent=2)

summary = {
    "n_samples": int(len(df)), "n_features": len(FEATURES),
    "n_benign": int(dist[0]), "n_malignant": int(dist[1]),
    "missing": int(df.isna().sum().sum()), "duplicates": int(df.duplicated().sum()),
    "rows_with_outlier": outlier_total_rows,
    "n_train": int(len(X_train)), "n_test": int(len(X_test)),
    "dropped_features": cf.columns_to_drop_, "n_kept": len(cf.columns_to_keep_),
    "top6_corr": {k: float(v) for k, v in corr_target.head(6).items()},
    "best_model": best_name,
}
with open(OUT / "ringkasan_eda.json", "w") as f:
    json.dump(summary, f, indent=2)
print("\nSelesai. Artefak tersimpan di folder:", OUT.resolve())
