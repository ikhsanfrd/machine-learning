# Prediksi Diagnosis Kanker Payudara (Mini Project ML)

Perbandingan Logistic Regression, Random Forest, dan SVM (GridSearchCV) pada dataset Breast Cancer Wisconsin (Diagnostic), dengan aplikasi Streamlit.

> Aplikasi ini hanya untuk pembelajaran dan bukan alat diagnosis medis.

## Menjalankan lokal
```bash
pip install -r requirements.txt
python train.py        # opsional: melatih ulang dan memperbarui output/
streamlit run app.py
```

## Berkas
- `train.py`: EDA, preprocessing, tuning, evaluasi, simpan model
- `fitur.py`: transformer `CorrelationFilter`
- `app.py`: aplikasi Streamlit (melatih ulang otomatis bila model tidak cocok/hilang)
- `output/`: model, grafik, dan tabel hasil
- `LAPORAN.md`, `PRESENTASI.md`: laporan dan slide
