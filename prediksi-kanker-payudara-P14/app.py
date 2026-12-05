"""Aplikasi deployment: Prediksi Kanker Payudara (Streamlit).

Jalankan: streamlit run app.py
Pastikan `python train.py` sudah dijalankan agar folder output/ berisi model.
"""
import json
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

import fitur  # noqa: F401  (diperlukan agar CorrelationFilter bisa di-unpickle)

OUT = Path(__file__).parent / "output"

st.set_page_config(page_title="Prediksi Kanker Payudara", page_icon="🩺", layout="wide")


def _latih_ulang():
    """Melatih ulang model (dipakai bila model belum ada / beda versi scikit-learn)."""
    subprocess.run([sys.executable, "train.py"], cwd=Path(__file__).parent, check=True)


@st.cache_resource(show_spinner="Menyiapkan model...")
def muat_model():
    try:
        model = joblib.load(OUT / "model.joblib")
        meta = json.loads((OUT / "meta.json").read_text())
    except Exception:
        _latih_ulang()
        model = joblib.load(OUT / "model.joblib")
        meta = json.loads((OUT / "meta.json").read_text())
    return model, meta


try:
    model, meta = muat_model()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

FEATURES = meta["features"]
STATS = meta["feature_stats"]

st.title("🩺 Prediksi Diagnosis Kanker Payudara")
st.caption(
    f"Model: **{meta['model_name']}** | Dataset: Breast Cancer Wisconsin (Diagnostic) | "
    "Proyek Mini Machine Learning (CRISP-DM)"
)
st.warning(
    "Aplikasi ini hanya untuk keperluan pembelajaran dan **bukan alat diagnosis medis**. "
    "Keputusan klinis harus dibuat oleh tenaga medis."
)

# Inisialisasi nilai input (default = median tiap fitur)
if "nilai" not in st.session_state:
    st.session_state.nilai = {f: STATS[f]["median"] for f in FEATURES}


def isi_contoh(kunci):
    for f, v in meta[kunci].items():
        st.session_state.nilai[f] = float(v)
        st.session_state[f"in_{f}"] = float(v)


def isi_median():
    for f in FEATURES:
        st.session_state.nilai[f] = STATS[f]["median"]
        st.session_state[f"in_{f}"] = STATS[f]["median"]


with st.sidebar:
    st.header("Contoh Data")
    st.button("Isi contoh kasus jinak", on_click=isi_contoh, args=("sample_benign",))
    st.button("Isi contoh kasus ganas", on_click=isi_contoh, args=("sample_malignant",))
    st.button("Reset ke nilai median", on_click=isi_median)
    st.divider()
    st.header("Performa Model (data uji)")
    m = meta["test_metrics"]
    st.metric("F1-Score", f"{m['Test F1']:.3f}")
    st.metric("Recall (ganas)", f"{m['Test Recall']:.3f}")
    st.metric("ROC-AUC", f"{m['Test ROC-AUC']:.3f}")
    st.caption(f"Hyperparameter terbaik: {meta['best_params']}")

st.subheader("Masukkan nilai fitur hasil pengukuran sel")
st.caption("Nilai awal adalah median dataset. Rentang input mengikuti nilai minimum-maksimum data latih.")

grup = {
    "Rata-rata (mean)": [f for f in FEATURES if f.startswith("mean ")],
    "Galat standar (error)": [f for f in FEATURES if f.endswith(" error")],
    "Nilai terburuk (worst)": [f for f in FEATURES if f.startswith("worst ")],
}
tabs = st.tabs(list(grup))
for tab, (nama, fitur_grup) in zip(tabs, grup.items()):
    with tab:
        kolom = st.columns(3)
        for i, f in enumerate(fitur_grup):
            s = STATS[f]
            span = s["max"] - s["min"]
            with kolom[i % 3]:
                st.session_state.nilai[f] = st.number_input(
                    f,
                    min_value=0.0,
                    max_value=float(s["max"] + span * 0.5),
                    value=float(st.session_state.nilai[f]),
                    step=float(max(span / 200, 1e-4)),
                    format="%.5f",
                    key=f"in_{f}",
                )

st.divider()
if st.button("🔍 Prediksi", type="primary"):
    x = pd.DataFrame([st.session_state.nilai])[FEATURES]
    proba = float(model.predict_proba(x)[0, 1])  # probabilitas ganas
    pred = int(proba >= 0.5)

    c1, c2 = st.columns(2)
    with c1:
        if pred == 1:
            st.error("### Prediksi: **GANAS (malignant)**")
        else:
            st.success("### Prediksi: **JINAK (benign)**")
        st.write(f"Probabilitas ganas: **{proba:.1%}** | Probabilitas jinak: **{1 - proba:.1%}**")
        st.progress(proba)
    with c2:
        st.info(
            "Catatan: model dilatih pada 455 sampel dengan 23 fitur (setelah pembuangan fitur "
            "berkorelasi >0,95). Probabilitas dihitung dari kalibrasi Platt bawaan SVM, "
            "sehingga hanya perkiraan."
        )
    with st.expander("Lihat nilai input yang dikirim ke model"):
        st.dataframe(x.T.rename(columns={0: "nilai"}))
