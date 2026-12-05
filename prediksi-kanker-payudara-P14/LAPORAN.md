# PERBANDINGAN LOGISTIC REGRESSION, RANDOM FOREST, DAN SVM UNTUK PREDIKSI DIAGNOSIS KANKER PAYUDARA DENGAN PENDEKATAN CRISP-DM DAN DEPLOYMENT STREAMLIT

**Laporan Mini Project End-to-End, Mata Kuliah Machine Learning**

| | |
|---|---|
| Nama | Ikhsan |
| NPM | 202343500163 |
| Program Studi | Teknik Informatika, Universitas Indraprasta PGRI (UNINDRA) |
| Dosen Pengampu | *(isi nama dosen)* |
| Tanggal | 5 Desember 2026 |

---

## ABSTRAK

Kanker payudara adalah salah satu penyakit dengan angka kejadian tinggi, dan keterlambatan deteksi kasus ganas (malignant) berdampak serius pada penanganan pasien. Penelitian ini membangun dan membandingkan tiga algoritma klasifikasi, yaitu Logistic Regression, Random Forest, dan Support Vector Machine (SVM) kernel RBF, untuk memprediksi diagnosis tumor payudara (jinak atau ganas) dari 30 fitur numerik citra sel pada dataset Breast Cancer Wisconsin (Diagnostic) yang berisi 569 sampel. Alur kerja mengikuti CRISP-DM: eksplorasi data, pembuangan 7 fitur berkorelasi tinggi (|r| > 0,95), standardisasi, tuning hyperparameter dengan GridSearchCV (5-fold Stratified CV, optimasi F1-Score kelas ganas), serta evaluasi pada 20% data uji yang dipisahkan sejak awal. Hasil validasi silang menunjukkan SVM terbaik dengan F1 0,976 (±0,015), diikuti Logistic Regression 0,965 dan Random Forest 0,948. Pada data uji (114 sampel), SVM mencapai akurasi 0,982, F1 0,976, recall 0,952, presisi 1,000, dan ROC-AUC 0,996, dengan 2 kasus ganas terlewat dan tanpa alarm palsu. Model terpilih dibungkus menjadi aplikasi web Streamlit yang menerima 30 nilai fitur dan menampilkan prediksi beserta probabilitasnya. Selisih performa antar-model pada data uji sangat kecil (satu hingga tiga sampel), sehingga kesimpulan perlu dibaca secara hati-hati; aplikasi ini ditujukan untuk pembelajaran dan bukan alat diagnosis klinis.

**Kata kunci:** klasifikasi, kanker payudara, SVM, Random Forest, Logistic Regression, GridSearchCV, CRISP-DM, Streamlit

---

## BAB I PENDAHULUAN

### 1.1 Latar Belakang

Diagnosis tumor payudara umumnya melibatkan pemeriksaan fine needle aspirate (FNA), yaitu pengambilan sampel sel yang kemudian dianalisis di bawah mikroskop. Dari citra sel tersebut dapat diekstraksi ciri numerik seperti radius, tekstur, kehalusan, dan kecekungan inti sel. Pendekatan machine learning dapat memanfaatkan ciri-ciri ini sebagai alat bantu keputusan (decision support) untuk membedakan tumor jinak dan ganas secara konsisten.

Dalam konteks medis, jenis kesalahan prediksi tidak setara. Kasus ganas yang diprediksi jinak (*false negative*) lebih berbahaya daripada kasus jinak yang diprediksi ganas (*false positive*), karena yang pertama dapat menunda penanganan. Karena itu, evaluasi tidak boleh hanya bertumpu pada akurasi, tetapi juga pada recall dan F1-Score untuk kelas ganas.

### 1.2 Rumusan Masalah

1. Bagaimana performa Logistic Regression, Random Forest, dan SVM dalam memprediksi diagnosis tumor payudara pada dataset Breast Cancer Wisconsin (Diagnostic)?
2. Seberapa besar peningkatan performa yang diperoleh dari tuning hyperparameter dengan GridSearchCV?
3. Model mana yang paling layak dipilih, dengan mempertimbangkan akurasi, recall kasus ganas, interpretabilitas, dan kecepatan?
4. Bagaimana model terpilih dapat disajikan sebagai aplikasi web sederhana?

### 1.3 Tujuan

Membangun pipeline machine learning end-to-end (CRISP-DM), membandingkan tiga algoritma secara adil, memilih model terbaik dengan alasan yang dapat dipertanggungjawabkan, dan men-deploy-nya sebagai aplikasi Streamlit.

### 1.4 Batasan Masalah

- Dataset tunggal (Breast Cancer Wisconsin Diagnostic) dengan klasifikasi biner.
- Tiga algoritma: Logistic Regression, Random Forest, SVM RBF.
- Tidak ada validasi eksternal pada data dari rumah sakit lain, dan model tidak dimaksudkan untuk penggunaan klinis.

---

## BAB II TINJAUAN PUSTAKA

### 2.1 CRISP-DM

CRISP-DM (Cross-Industry Standard Process for Data Mining) adalah kerangka kerja proyek data mining yang terdiri dari enam fase: Business Understanding, Data Understanding, Data Preparation, Modeling, Evaluation, dan Deployment (Chapman dkk., 2000). Laporan ini disusun mengikuti urutan fase tersebut.

### 2.2 Logistic Regression

Logistic Regression memodelkan probabilitas kelas positif melalui fungsi sigmoid atas kombinasi linear fitur. Model ini cepat dilatih dan koefisiennya dapat ditafsirkan, sehingga sering dipakai sebagai pembanding dasar (baseline). Parameter regularisasi *C* mengendalikan kekuatan regularisasi (nilai kecil berarti regularisasi lebih kuat).

### 2.3 Random Forest

Random Forest adalah ensemble dari banyak pohon keputusan yang dilatih pada sampel bootstrap dan subset fitur acak, lalu digabung melalui voting (Breiman, 2001). Model ini mampu menangkap hubungan non-linear dan tidak sensitif terhadap skala fitur, tetapi lebih sulit ditafsirkan dibandingkan satu pohon atau model linear.

### 2.4 Support Vector Machine (SVM)

SVM mencari hyperplane pemisah dengan margin maksimum (Cortes & Vapnik, 1995). Dengan kernel RBF, SVM dapat membentuk batas keputusan non-linear. Parameter *C* mengatur kompromi antara margin lebar dan kesalahan klasifikasi, sedangkan *gamma* mengatur jangkauan pengaruh satu sampel latih. Probabilitas kelas diperoleh melalui kalibrasi Platt.

### 2.5 Metrik Evaluasi

Untuk kelas positif (ganas): *precision* = TP/(TP+FP), *recall* = TP/(TP+FN), dan *F1-Score* adalah rata-rata harmonik precision dan recall. *ROC-AUC* mengukur kemampuan model memisahkan kedua kelas pada semua ambang. Karena biaya false negative tinggi, F1 dan recall dijadikan metrik utama.

---

## BAB III METODOLOGI

### 3.1 Business Understanding

- **Masalah:** mengklasifikasikan tumor payudara sebagai jinak (0) atau ganas (1) berdasarkan fitur citra sel.
- **Kelas positif:** ganas. Label asli scikit-learn (0 = ganas, 1 = jinak) dibalik agar kelas positif adalah kelas yang paling penting dideteksi.
- **Kriteria keberhasilan:** F1-Score kelas ganas pada validasi silang setinggi mungkin, recall kelas ganas tinggi, dan model dapat dijalankan sebagai aplikasi.

### 3.2 Data Understanding

Dataset Breast Cancer Wisconsin (Diagnostic) berasal dari UCI Machine Learning Repository (Street, Wolberg, & Mangasarian, 1993) dan disertakan dalam pustaka scikit-learn (Pedregosa dkk., 2011). Setiap sampel memiliki 30 fitur numerik: 10 ukuran inti sel (radius, tekstur, perimeter, luas, kehalusan, kekompakan, kecekungan, titik cekung, simetri, dimensi fraktal), masing-masing dalam tiga bentuk, yaitu rata-rata (*mean*), galat standar (*error*), dan nilai terburuk (*worst*).

| Aspek | Hasil |
|---|---|
| Jumlah sampel | 569 |
| Jumlah fitur | 30 (semua numerik) |
| Missing value | 0 |
| Baris duplikat | 0 |
| Kelas jinak / ganas | 357 (62,7%) / 212 (37,3%) |
| Baris dengan ≥1 outlier (aturan IQR) | 171 (30,1%) |

![Distribusi kelas](output/01_distribusi_kelas.png)

*Gambar 1. Distribusi kelas. Ketidakseimbangan tergolong ringan (37,3% ganas).*

Fitur dengan korelasi absolut tertinggi terhadap diagnosis adalah *worst concave points* (0,794), *worst perimeter* (0,783), *mean concave points* (0,777), *worst radius* (0,776), *mean perimeter* (0,743), dan *worst area* (0,734).

![Boxplot fitur terkuat](output/03_boxplot_top6.png)

*Gambar 2. Distribusi enam fitur dengan korelasi tertinggi pada kedua kelas. Tumor ganas cenderung memiliki nilai yang lebih besar.*

![Matriks korelasi](output/02_korelasi_fitur.png)

*Gambar 3. Matriks korelasi 30 fitur. Terdapat blok korelasi sangat tinggi antara radius, perimeter, dan area (ketiganya saling menurunkan secara geometris).*

### 3.3 Data Preparation

1. **Pemisahan data.** 80% latih (455 sampel) dan 20% uji (114 sampel) dengan `stratify=y` dan `random_state=42`. Proporsi ganas terjaga: 37,4% pada data latih dan 36,8% pada data uji. Data uji tidak disentuh sampai evaluasi akhir.
2. **Penanganan missing value:** tidak diperlukan (0 missing).
3. **Penanganan outlier:** tidak dibuang. Nilai ekstrem pada fitur seperti luas inti sel adalah variasi biologis yang sah dan justru informatif untuk kelas ganas. Dampak skala diredam dengan standardisasi.
4. **Penanganan imbalance:** ketidakseimbangan ringan sehingga tidak dilakukan resampling. Opsi `class_weight` (None atau balanced) dimasukkan sebagai hyperparameter pada Logistic Regression dan SVM.
5. **Feature engineering (seleksi fitur).** Transformer `CorrelationFilter` membuang fitur dengan korelasi absolut > 0,95 terhadap fitur lain. Transformer ini dipelajari hanya dari data latih (di dalam pipeline) agar tidak terjadi kebocoran data. Tujuh fitur dibuang (*mean perimeter, mean area, perimeter error, area error, worst radius, worst perimeter, worst area*), tersisa 23 fitur.
6. **Standardisasi** dengan `StandardScaler` (rata-rata 0, simpangan baku 1), juga di dalam pipeline.

### 3.4 Modeling

Ketiga algoritma memakai pipeline identik (`CorrelationFilter` → `StandardScaler` → model), split yang sama, dan skema validasi yang sama, yaitu **5-fold Stratified CV** dengan `random_state=42`, sehingga perbandingan adil. Tuning memakai **GridSearchCV** dengan skor F1 (kelas ganas).

| Model | Ruang pencarian | Kombinasi × fold |
|---|---|---|
| Logistic Regression | C ∈ {0,01; 0,1; 1; 10; 100}, penalty = l2, class_weight ∈ {None, balanced} | 10 × 5 = 50 |
| Random Forest | n_estimators ∈ {100, 300}, max_depth ∈ {None, 5, 10}, min_samples_split ∈ {2, 5}, min_samples_leaf ∈ {1, 2} | 24 × 5 = 120 |
| SVM (RBF) | C ∈ {0,1; 1; 10; 100}, gamma ∈ {scale, 0,01; 0,001}, class_weight ∈ {None, balanced} | 24 × 5 = 120 |

Hyperparameter terbaik hasil tuning:

| Model | Hyperparameter terbaik |
|---|---|
| Logistic Regression | C = 0,1; penalty = l2; class_weight = balanced |
| Random Forest | n_estimators = 100; max_depth = None; min_samples_split = 5; min_samples_leaf = 1 |
| SVM (RBF) | C = 10; gamma = 0,01; class_weight = balanced |

### 3.5 Evaluation (rancangan)

Evaluasi memakai dua tahap. (1) F1, recall, presisi, dan ROC-AUC dari 5-fold CV pada data latih, yang dipakai untuk **memilih** model. (2) Data uji dipakai sekali di akhir untuk **melaporkan** performa. Aturan pemilihan model ditetapkan sebelum melihat data uji: pilih model dengan CV F1 (setelah tuning) tertinggi; bila ada model lain dengan selisih ≤ 0,01, pilih yang paling interpretabel (Logistic Regression, lalu Random Forest, lalu SVM).

### 3.6 Deployment (rancangan)

Model terpilih (seluruh pipeline) disimpan dengan `joblib` dan dimuat oleh aplikasi Streamlit (`app.py`). Aplikasi menerima 30 nilai fitur melalui form input, menampilkan label prediksi dan probabilitasnya, serta disertai peringatan bahwa aplikasi bukan alat diagnosis.

---

## BAB IV HASIL DAN PEMBAHASAN

### 4.1 Hasil Validasi Silang

| Model | CV F1 default | CV F1 tuning (±std) | CV Recall | CV Presisi | CV ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0,957 | 0,965 (±0,012) | 0,959 | 0,971 | 0,994 |
| Random Forest | 0,940 | 0,948 (±0,028) | 0,918 | 0,981 | 0,990 |
| **SVM (RBF)** | 0,955 | **0,976 (±0,015)** | 0,971 | 0,983 | 0,997 |

![Perbandingan model](output/04_perbandingan_model.png)

*Gambar 4. F1-Score (5-fold CV) sebelum dan sesudah tuning. Garis hitam adalah simpangan baku antar-fold.*

Tuning meningkatkan F1 pada ketiga model, paling besar pada SVM (0,955 → 0,976, +0,021), diikuti Logistic Regression (+0,007) dan Random Forest (+0,008). Peningkatan terbesar pada SVM wajar karena SVM RBF sangat sensitif terhadap pasangan C dan gamma; kombinasi default (C = 1, gamma = "scale") ternyata kurang optimal dibanding hasil tuning (C = 10, gamma = 0,01). Random Forest memiliki simpangan baku antar-fold terbesar (0,028), artinya kinerjanya paling bervariasi bergantung pada pembagian data.

### 4.2 Hasil pada Data Uji

| Model | Akurasi | Presisi | Recall | F1 | ROC-AUC | TP | TN | FP | FN |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0,974 | 0,976 | 0,952 | 0,964 | 0,996 | 40 | 71 | 1 | 2 |
| Random Forest | 0,947 | 0,974 | 0,881 | 0,925 | 0,994 | 37 | 71 | 1 | 5 |
| **SVM (RBF)** | **0,982** | **1,000** | 0,952 | **0,976** | 0,996 | 40 | 72 | 0 | 2 |

![Confusion matrix](output/05_confusion_matrix.png)

*Gambar 5. Confusion matrix ketiga model pada data uji (114 sampel; 42 ganas, 72 jinak).*

![Kurva ROC](output/06_roc_curve.png)

*Gambar 6. Kurva ROC pada data uji. Ketiga model hampir tumpang tindih (AUC ≥ 0,994).*

Pada data uji, SVM menghasilkan 2 false negative dan 0 false positive; Logistic Regression 2 FN dan 1 FP; Random Forest 5 FN dan 1 FP. Urutan performa pada data uji (SVM > Logistic Regression > Random Forest) konsisten dengan urutan pada validasi silang.

Perlu dicatat bahwa data uji hanya berisi 114 sampel (42 ganas). Selisih satu sampel mengubah recall sebesar 2,4 poin persentase. Karena itu, perbedaan antara SVM dan Logistic Regression (satu false positive) **tidak cukup kuat** untuk menyimpulkan bahwa SVM unggul secara signifikan secara statistik. Simpangan baku CV (0,012–0,015) juga saling tumpang tindih. Perbedaan Random Forest (5 FN) lebih jelas, tetapi tetap berasal dari sampel kecil.

### 4.3 Pemilihan Model

Berdasarkan aturan di Bab 3.5, model dengan CV F1 tertinggi adalah SVM (0,976). Selisihnya dengan Logistic Regression (0,965) adalah 0,012, sedikit di atas ambang 0,01, sehingga aturan interpretabilitas tidak memicu dan **SVM (RBF) dipilih**. Ambang 0,01 adalah kebijakan desain penulis; dengan ambang 0,02, Logistic Regression yang akan terpilih. Pertimbangan praktis:

| Kriteria | Logistic Regression | Random Forest | SVM (RBF) |
|---|---|---|---|
| Akurasi / F1 (CV) | Baik | Terendah | **Terbaik** |
| Recall kasus ganas (uji) | 0,952 | 0,881 | 0,952 |
| Interpretabilitas | **Tinggi** (koefisien) | Sedang | Rendah (perlu permutation importance) |
| Waktu CV default + tuning | 1,5 detik | 15,9 detik | 1,3 detik |
| Waktu inferensi | 0,012 ms/sampel | 0,215 ms/sampel | 0,018 ms/sampel |

Waktu bergantung pada mesin dan dapat berbeda antar-eksekusi. Semua model sangat cepat untuk skala data ini, sehingga kecepatan bukan faktor pembeda. Random Forest paling tidak menguntungkan: tuning paling lama, variasi tertinggi, dan recall terendah. Jika kebutuhan utama adalah penjelasan keputusan kepada tenaga medis, Logistic Regression adalah alternatif yang masuk akal dengan selisih performa kecil.

### 4.4 Interpretasi Model Terpilih

SVM RBF tidak memiliki koefisien bawaan, sehingga pentingnya fitur dihitung dengan *permutation importance* pada data uji (penurunan F1 saat sebuah fitur diacak, 30 pengulangan).

![Interpretasi](output/07_interpretasi_model.png)

*Gambar 7. Sepuluh fitur terpenting menurut permutation importance.*

Fitur teratas adalah *worst texture* (0,067), *mean radius* (0,059), *radius error* (0,045), *mean concave points* (0,044), dan *worst symmetry* (0,037). Fitur ukuran (radius), kecekungan (concave points), dan tekstur inti sel berperan paling besar, selaras dengan temuan EDA bahwa tumor ganas memiliki inti sel lebih besar dan lebih tidak beraturan. Permutation importance menggambarkan kontribusi prediktif, bukan hubungan sebab-akibat, dan nilainya dapat terdistribusi di antara fitur yang berkorelasi.

### 4.5 Deployment: Aplikasi Streamlit

Aplikasi (`app.py`) memuat pipeline dari `output/model.joblib` dan menyediakan:

- form input 30 fitur yang dikelompokkan dalam tiga tab (mean, error, worst), dengan nilai awal median dataset dan batas input mengikuti rentang data latih;
- tombol pengisian contoh kasus jinak dan ganas dari data uji, serta reset ke median;
- tombol **Prediksi** yang menampilkan label (jinak/ganas), probabilitas kedua kelas, dan bilah probabilitas;
- ringkasan performa model pada sidebar dan peringatan bahwa aplikasi bukan alat diagnosis.

Konsistensi dengan tahap pelatihan dijaga karena yang disimpan adalah **seluruh pipeline** (filter korelasi, scaler, dan model), sehingga input mentah 30 fitur diproses persis seperti saat pelatihan. Uji otomatis dengan `streamlit.testing` menunjukkan contoh kasus ganas diprediksi **GANAS** dan contoh kasus jinak diprediksi **JINAK** tanpa error.

Cara menjalankan:

```bash
pip install -r requirements.txt
python train.py          # melatih, mengevaluasi, dan menyimpan model + grafik ke output/
streamlit run app.py     # menjalankan aplikasi web
```

### 4.6 Keterbatasan

1. Dataset kecil (569 sampel) dan satu sumber; tidak ada validasi eksternal sehingga generalisasi ke populasi atau alat ukur lain belum terbukti.
2. Data uji hanya 114 sampel, sehingga estimasi performa memiliki ketidakpastian yang besar. Validasi silang bersarang (*nested CV*) atau pengulangan dengan beberapa seed akan memberi estimasi lebih stabil.
3. Ambang klasifikasi dibiarkan 0,5. Karena biaya false negative tinggi, ambang yang lebih rendah dapat menaikkan recall dengan konsekuensi lebih banyak false positive; hal ini belum dieksplorasi.
4. Model bekerja pada fitur hasil ekstraksi citra yang sudah tersedia; aplikasi tidak memproses citra mentah.
5. Hasil tidak ditujukan untuk penggunaan klinis.

---

## BAB V KESIMPULAN DAN SARAN

### 5.1 Kesimpulan

1. Ketiga algoritma mampu memprediksi diagnosis tumor payudara dengan sangat baik (CV F1 0,948–0,976; ROC-AUC data uji ≥ 0,994) pada dataset ini.
2. Tuning dengan GridSearchCV menaikkan F1 validasi silang pada semua model, paling besar pada SVM (0,955 → 0,976).
3. **SVM (RBF)** dengan C = 10, gamma = 0,01, dan class_weight = balanced dipilih sebagai model terbaik: pada data uji menghasilkan akurasi 0,982, presisi 1,000, recall 0,952, F1 0,976, dan ROC-AUC 0,996 (2 false negative, 0 false positive). Keunggulannya atas Logistic Regression kecil dan belum tentu signifikan secara statistik; Random Forest paling lemah (recall 0,881).
4. Model berhasil di-deploy sebagai aplikasi web Streamlit yang menampilkan prediksi dan probabilitas.

### 5.2 Saran

- Validasi pada dataset lain atau data klinis nyata dan gunakan nested CV untuk estimasi yang lebih stabil.
- Eksplorasi penyesuaian ambang keputusan untuk memaksimalkan recall, serta kalibrasi probabilitas.
- Tambahkan penjelasan per-prediksi (misalnya SHAP) agar keputusan model dapat dikomunikasikan kepada tenaga medis.
- Coba algoritma lain (Gradient Boosting, MLP) sebagai pembanding tambahan.

---

## DAFTAR PUSTAKA

Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5-32.

Chapman, P., Clinton, J., Kerber, R., Khabaza, T., Reinartz, T., Shearer, C., & Wirth, R. (2000). *CRISP-DM 1.0: Step-by-step data mining guide*. SPSS Inc.

Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning, 20*(3), 273-297.

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., ... & Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825-2830.

Street, W. N., Wolberg, W. H., & Mangasarian, O. L. (1993). Nuclear feature extraction for breast tumor diagnosis. *Proceedings of IS&T/SPIE International Symposium on Electronic Imaging, 1905*, 861-870.

*(Sesuaikan gaya sitasi dengan pedoman penulisan kampus dan tambahkan referensi dari modul perkuliahan.)*

---

## LAMPIRAN

**Lampiran A. Struktur berkas proyek**

```
proyek_ml/
├── train.py            # EDA, preprocessing, tuning, evaluasi, simpan model
├── fitur.py            # CorrelationFilter (transformer kustom)
├── app.py              # aplikasi Streamlit
├── requirements.txt
├── LAPORAN.md
├── PRESENTASI.md
└── output/             # grafik, tabel hasil, model.joblib, meta.json, log_training.txt
```

**Lampiran B. Laporan klasifikasi model terpilih (data uji)**

| Kelas | Presisi | Recall | F1 | Support |
|---|---|---|---|---|
| Jinak | 0,973 | 1,000 | 0,986 | 72 |
| Ganas | 1,000 | 0,952 | 0,976 | 42 |
| Akurasi | | | 0,982 | 114 |

Seluruh angka pada laporan ini bersumber dari `output/log_training.txt` dan `output/hasil_perbandingan.csv` hasil eksekusi `train.py` dengan `random_state=42`.
