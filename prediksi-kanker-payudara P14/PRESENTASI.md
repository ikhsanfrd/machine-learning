---
marp: true
theme: default
paginate: true
title: Prediksi Kanker Payudara - Mini Project ML
---

<!-- Format: Markdown dengan pemisah slide "---" (kompatibel dengan Marp / Marp for VS Code).
     Catatan pembicara ada di komentar HTML. Durasi total target: ±12 menit. -->

# Prediksi Diagnosis Kanker Payudara
## Perbandingan Logistic Regression, Random Forest, dan SVM
### Mini Project End-to-End (CRISP-DM) + Deployment Streamlit

**Ikhsan** · NPM 202343500163
Teknik Informatika, Universitas Indraprasta PGRI
Mata Kuliah Machine Learning · Desember 2026

<!-- 30 detik. Perkenalan diri dan judul. -->

---

# 1. Masalah dan Tujuan

- **Masalah:** mengklasifikasikan tumor payudara sebagai **jinak** atau **ganas** dari fitur citra sel (FNA)
- **Mengapa penting:** melewatkan kasus ganas (*false negative*) jauh lebih berbahaya daripada alarm palsu
- **Kelas positif = ganas**, sehingga metrik utama: **F1-Score** dan **Recall**, bukan hanya akurasi
- **Tujuan:** membangun pipeline end-to-end (CRISP-DM), membandingkan 3 algoritma secara adil, dan men-deploy model terbaik

<!-- 1 menit. Tekankan bahwa akurasi saja menyesatkan di konteks medis. -->

---

# 2. Alur CRISP-DM

1. **Business Understanding**: tentukan masalah dan metrik
2. **Data Understanding**: EDA dataset
3. **Data Preparation**: split, seleksi fitur, standardisasi
4. **Modeling**: 3 algoritma + GridSearchCV
5. **Evaluation**: 5-fold CV, lalu data uji
6. **Deployment**: aplikasi web Streamlit

<!-- 30 detik. Bagian berikutnya mengikuti urutan ini. -->

---

# 3. Data Understanding

**Breast Cancer Wisconsin (Diagnostic)**, UCI Repository

| | |
|---|---|
| Sampel | 569 |
| Fitur | 30 numerik (mean, error, worst dari 10 ukuran inti sel) |
| Missing / duplikat | 0 / 0 |
| Jinak : Ganas | 357 : 212 (37,3% ganas) |
| Baris dgn outlier (IQR) | 171 (30,1%) |

Imbalance ringan → tidak perlu resampling

<!-- 1 menit. Outlier tidak dibuang karena merupakan variasi biologis yang valid. -->

---

# 4. Temuan EDA

![bg right:48% fit](output/03_boxplot_top6.png)

- Tumor ganas punya inti sel **lebih besar dan lebih tidak beraturan**
- Korelasi tertinggi dengan diagnosis:
  - *worst concave points* (0,79)
  - *worst perimeter* (0,78)
  - *mean concave points* (0,78)
- Radius, perimeter, dan area **saling berkorelasi sangat tinggi** → redundan

<!-- 1 menit. Transisi: redundansi ini yang ditangani di data preparation. -->

---

# 5. Data Preparation

- **Split stratified 80:20** → 455 latih / 114 uji (proporsi ganas terjaga: 37,4% vs 36,8%)
- **Feature engineering:** buang fitur berkorelasi |r| > 0,95 → **30 → 23 fitur**
  - dibuang: perimeter & area (mean/error/worst), worst radius
- **StandardScaler** untuk semua model
- Semua langkah **di dalam Pipeline**, hanya belajar dari data latih → **tanpa data leakage**
- Data uji **tidak disentuh** sampai evaluasi akhir

<!-- 1 menit. Poin kunci: pipeline mencegah leakage dan membuat perbandingan adil. -->

---

# 6. Modeling: Protokol Adil

Pipeline sama · split sama · **5-fold Stratified CV** sama · metrik sama (**F1 kelas ganas**)

| Model | Hyperparameter terbaik (GridSearchCV) |
|---|---|
| Logistic Regression | C = 0,1 · class_weight = balanced |
| Random Forest | n_estimators = 100 · min_samples_split = 5 |
| **SVM (RBF)** | **C = 10 · gamma = 0,01 · class_weight = balanced** |

Ruang pencarian: 10 / 24 / 24 kombinasi × 5 fold

<!-- 1 menit. Sebutkan bahwa baseline (default) juga dihitung untuk melihat efek tuning. -->

---

# 7. Hasil Validasi Silang

![bg right:50% fit](output/04_perbandingan_model.png)

| Model | CV F1 tuning |
|---|---|
| Logistic Regression | 0,965 ± 0,012 |
| Random Forest | 0,948 ± 0,028 |
| **SVM (RBF)** | **0,976 ± 0,015** |

- Tuning menaikkan F1 di semua model
- Paling besar di SVM: **0,955 → 0,976**
- Random Forest paling bervariasi antar-fold

<!-- 1 menit. -->

---

# 8. Hasil pada Data Uji (114 sampel)

| Model | Akurasi | Recall | F1 | AUC | FN | FP |
|---|---|---|---|---|---|---|
| Logistic Regression | 0,974 | 0,952 | 0,964 | 0,996 | 2 | 1 |
| Random Forest | 0,947 | 0,881 | 0,925 | 0,994 | 5 | 1 |
| **SVM (RBF)** | **0,982** | 0,952 | **0,976** | 0,996 | **2** | **0** |

- Urutan konsisten dengan CV: **SVM > LR > RF**
- ⚠️ Data uji kecil: selisih 1 sampel = ±2,4 poin recall. Selisih SVM vs LR **belum tentu signifikan**

<!-- 1,5 menit. Jujur soal keterbatasan: data uji hanya 42 kasus ganas. -->

---

# 9. Confusion Matrix dan ROC

![w:1000](output/05_confusion_matrix.png)

Kurva ROC ketiga model hampir berimpit (AUC ≥ 0,994)

<!-- 45 detik. Random Forest melewatkan 5 dari 42 kasus ganas. -->

---

# 10. Pemilihan Model

**Aturan (ditetapkan sebelum melihat data uji):** CV F1 tertinggi; bila selisih ≤ 0,01, pilih yang paling interpretabel.

| Kriteria | LR | RF | **SVM** |
|---|---|---|---|
| CV F1 | 0,965 | 0,948 | **0,976** |
| Recall ganas (uji) | 0,952 | 0,881 | 0,952 |
| Interpretabilitas | **Tinggi** | Sedang | Rendah |
| Inferensi (ms/sampel) | 0,012 | 0,215 | 0,018 |

➡️ **SVM (RBF) dipilih** (selisih dengan LR = 0,012). **LR = alternatif** bila penjelasan keputusan lebih diutamakan.

<!-- 1 menit. Sebutkan bahwa ambang 0,01 adalah kebijakan desain. -->

---

# 11. Interpretasi Model

![bg right:52% fit](output/07_interpretasi_model.png)

*Permutation importance* pada data uji (SVM tidak punya koefisien):

1. worst texture
2. mean radius
3. radius error
4. mean concave points
5. worst symmetry

Ukuran, kecekungan, dan tekstur inti sel paling berpengaruh → **sejalan dengan EDA**

<!-- 45 detik. -->

---

# 12. Deployment: Aplikasi Streamlit

- Menyimpan **seluruh pipeline** (`joblib`) → input mentah diproses sama seperti saat pelatihan
- Input 30 fitur (3 tab: mean / error / worst), nilai awal = median
- Tombol **contoh kasus jinak / ganas**
- Output: label prediksi + **probabilitas** + peringatan "bukan alat diagnosis"
- Teruji otomatis: contoh ganas → **GANAS**, contoh jinak → **JINAK**

```bash
python train.py
streamlit run app.py
```

<!-- 1 menit + demo langsung bila memungkinkan (±1 menit). -->

---

# 13. Keterbatasan dan Saran

**Keterbatasan**
- Dataset kecil, satu sumber, tanpa validasi eksternal
- Data uji hanya 114 sampel → estimasi tidak stabil
- Ambang keputusan tetap 0,5; bukan untuk penggunaan klinis

**Saran**
- Nested CV / multi-seed, validasi pada data lain
- Turunkan ambang untuk memaksimalkan recall
- Penjelasan per-prediksi (SHAP); coba Gradient Boosting / MLP

<!-- 45 detik. -->

---

# 14. Kesimpulan

1. Ketiga model sangat baik (CV F1 0,948 – 0,976)
2. **Tuning GridSearchCV** menaikkan F1, terbesar pada SVM
3. **SVM RBF terpilih:** akurasi **0,982**, presisi **1,000**, recall **0,952**, F1 **0,976**, AUC **0,996**
4. Model berhasil di-**deploy** sebagai aplikasi Streamlit
5. Perbedaan antar-model kecil → perlu validasi lebih lanjut

### Terima kasih · Tanya jawab

<!-- 30 detik, lalu tanya jawab. -->
