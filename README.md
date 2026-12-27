# Fruit Type and Quality Classification

### A Comparative Study of Convolutional Neural Network and MobileNetV2 Architectures for Fruit Type and Quality Classification with Grad-CAM-Based Interpretability

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow 2.22](https://img.shields.io/badge/TensorFlow-2.22-orange.svg)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-app-red.svg)](https://streamlit.io/)
[![PDM](https://img.shields.io/badge/PDM-package%20manager-blueviolet.svg)](https://pdm-project.org/)

[![Live Demo](https://img.shields.io/badge/Live%20Demo-buka%20aplikasi-success)](https://klasifikasi-kualitas-buah.streamlit.app)

![Best accuracy](https://img.shields.io/badge/Best%20accuracy-99.63%25-brightgreen)
![Models](https://img.shields.io/badge/Models-2-blue)
![Classes](https://img.shields.io/badge/Classes-10-purple)

---

## Daftar Isi

- [Ringkasan](#ringkasan)
  - [Cek Poin Ketentuan UAP](#cek-poin-ketentuan-uap)
- [Dataset](#dataset)
- [Exploratory Data Analysis (EDA)](#exploratory-data-analysis-eda)
- [Arsitektur Model](#arsitektur-model)
- [Perbandingan Performa](#perbandingan-performa)
- [Performa per Kelas](#performa-per-kelas)
- [Analisis Kesalahan (Error Analysis)](#analisis-kesalahan-error-analysis)
- [Interpretabilitas (Grad-CAM dan LIME)](#interpretabilitas-grad-cam-dan-lime)
- [Perbandingan Menyeluruh](#perbandingan-menyeluruh)
- [Pengaruh Augmentasi (4 Skenario)](#pengaruh-augmentasi-4-skenario)
- [Fitur Aplikasi Web](#fitur-aplikasi-web)
- [Instalasi](#instalasi)
- [Penggunaan](#penggunaan)
- [Live Demo](#live-demo)
- [Struktur Proyek](#struktur-proyek)
- [Teknologi](#teknologi)
- [Keterbatasan](#keterbatasan)
- [Pengembangan Selanjutnya](#pengembangan-selanjutnya)
- [Referensi](#referensi)
- [Penulis](#penulis)
- [Statistik Ringkas](#statistik-ringkas)

---

## Ringkasan

Proyek ini membangun sistem klasifikasi citra yang mengenali **jenis buah** sekaligus **kualitasnya** dari satu foto. Ada lima buah (apel, pisang, jambu biji, jeruk nipis, jeruk) dan dua kualitas (baik dan buruk), sehingga totalnya **10 kelas**.

Dua arsitektur deep learning dibandingkan:

1. **CNN custom**, dirancang dan dilatih dari nol sebagai baseline.
2. **MobileNetV2**, memakai transfer learning dari bobot ImageNet.

Keduanya dievaluasi dengan accuracy, precision, recall, F1 per kelas, confusion matrix, dan uji McNemar. Setelah itu dilakukan analisis kesalahan dan interpretasi dengan Grad-CAM (serta LIME sebagai pembanding) untuk melihat bagian gambar mana yang dipakai model saat memutuskan.

### Konteks Akademik

- **Mata kuliah:** Machine Learning
- **Institusi:** Universitas Muhammadiyah Malang
- **Jenis proyek:** Ujian Akhir Praktikum (UAP)
- **Tema:** Agriculture

### Cek Poin Ketentuan UAP

Ketentuan diambil dari modul Ujian Akhir Praktikum Machine Learning (Final Exam v2.2) dan catatan kelas.

| No | Ketentuan | Yang dilakukan di proyek ini | Bagian terkait | Status |
|---:|---|---|---|---|
| 1 | Dataset citra minimal 5.000 gambar dengan minimal 3 kelas target | 11.325 gambar FruitNet (CC BY 4.0), 10 kelas: 5 buah × baik/buruk | [Informasi Dataset](#informasi-dataset), [Distribusi Kelas](#distribusi-kelas) | Terpenuhi |
| 2 | Augmentasi boleh, maksimal 1 : 4 (asli : augmentasi) | Augmentasi offline hanya pada data train, 1 salinan per gambar (7.577 : 7.577 = 1 : 1) | [Keseimbangan Kelas dan Augmentasi](#keseimbangan-kelas-dan-augmentasi) | Terpenuhi |
| 3 | Minimal 2 model deep learning yang berbeda | CNN custom dilatih dari nol dan MobileNetV2 dengan transfer learning dari ImageNet | [Arsitektur Model](#arsitektur-model) | Terpenuhi |
| 4 | Perbandingan model dengan accuracy dan F1 | Accuracy, precision, recall, macro F1, F1 per kelas, confusion matrix, dan uji McNemar pada test set 1.624 gambar | [Perbandingan Performa](#perbandingan-performa), [Performa per Kelas](#performa-per-kelas) | Terpenuhi |
| 5 | Akurasi minimal 80% tanpa overfitting maupun underfitting | Akurasi test 99,57% (CNN custom) dan 99,63% (MobileNetV2); selisih train dan test 0,42 dan 0,37 poin | [Cek Overfitting](#cek-overfitting) | Terpenuhi |
| 6 | Analisis kesalahan pada kelas yang salah diklasifikasi | Pola kesalahan, analisis confidence, dan contoh gambar salah untuk kedua model | [Analisis Kesalahan](#analisis-kesalahan-error-analysis) | Terpenuhi |
| 7 | Explainable AI (Grad-CAM/SHAP/LIME), dianjurkan | Grad-CAM untuk kedua model (juga tampil di aplikasi web) dan LIME sebagai pembanding | [Interpretabilitas](#interpretabilitas-grad-cam-dan-lime) | Terpenuhi |
| 8 | Aplikasi web dan deploy (Streamlit diperbolehkan) | Aplikasi Streamlit yang sudah online di Streamlit Community Cloud, plus versi Flask untuk dijalankan lokal | [Fitur Aplikasi Web](#fitur-aplikasi-web), [Live Demo](#live-demo) | Terpenuhi |
| 9 | Demo langsung dengan data | 500 foto demo disisihkan sebelum pembagian data; aplikasi bisa mengecek foto contoh, foto unggahan, atau kamera | [Sanity Check pada Data Demo](#sanity-check-pada-data-demo) | Terpenuhi |
| 10 | Memakai PDM | `pyproject.toml` untuk PDM, instalasi dengan `pdm install` | [Instalasi](#instalasi) | Terpenuhi |
| 11 | Repository GitHub dengan README berisi deskripsi, instalasi, model, hasil, dan link live demo | README ini memuat semua bagian tersebut | [Ringkasan](#ringkasan), [Instalasi](#instalasi), [Arsitektur Model](#arsitektur-model), [Perbandingan Performa](#perbandingan-performa), [Live Demo](#live-demo) | Terpenuhi |

### Sorotan Proyek

- Dua model deep learning dengan pendekatan berbeda (dari nol vs transfer learning)
- Kedua model mencapai akurasi test di atas 99,5% tanpa overfitting
- Analisis kesalahan lengkap untuk setiap model, termasuk analisis confidence
- Interpretabilitas dengan Grad-CAM dan LIME
- Eksperimen tambahan: kedua model dilatih ulang tanpa augmentasi untuk mengukur pengaruh augmentasi (4 skenario)
- 500 gambar demo yang disisihkan sejak awal dan tidak pernah dilihat model
- Model siap pakai untuk web (`.keras`, `.tflite`, `label_map.json`, `model_config.json`)

---

## Dataset

### Informasi Dataset

- **Sumber:** [FruitNet: Indian Fruits Dataset with Quality](https://data.mendeley.com/datasets/b6fftwbr2v/3), Mendeley Data V3, lisensi CC BY 4.0
- **Paper:** Meshram, V., & Patil, K. (2022). *Data in Brief*, 40, 107686
- **Total gambar asli:** 19.526 (6 buah, kualitas baik/buruk/campuran)
- **Gambar yang dipakai:** 11.325 (10 kelas)
- **Format:** JPG berwarna (RGB), difoto dengan kamera ponsel pada berbagai latar dan pencahayaan
- **Ukuran gambar:** 256×256 (6.843 gambar), 192×256 (3.428), 256×192 (1.033), sisanya ukuran lain. Semua di-resize ke **224×224** untuk training.
- **Pembersihan:** tidak ditemukan file rusak maupun duplikat (cek dengan hash MD5)

**Data yang tidak dipakai:**

- *Pomegranate* (delima): kelas Good berisi 5.940 gambar, sekitar 5 kali kelas lain, sehingga akan membuat data sangat tidak seimbang.
- *Mixed Quality*: satu foto berisi campuran buah baik dan buruk, jadi tidak punya satu label kualitas yang jelas.

### Distribusi Kelas

Sebelum pembagian data, **50 gambar per kelas (500 total) disisihkan** ke `data/demo/` untuk demo web. Sisanya dibagi secara stratified 70/15/15.

| Kelas | Train | Validation | Test | Demo | Total |
|---|---:|---:|---:|---:|---:|
| Apel - Baik | 769 | 165 | 165 | 50 | 1.149 |
| Apel - Buruk | 764 | 164 | 163 | 50 | 1.141 |
| Pisang - Baik | 744 | 159 | 160 | 50 | 1.113 |
| Pisang - Buruk | 726 | 156 | 155 | 50 | 1.087 |
| Jambu Biji - Baik | 771 | 165 | 166 | 50 | 1.152 |
| Jambu Biji - Buruk | 755 | 162 | 162 | 50 | 1.129 |
| Jeruk Nipis - Baik | 731 | 156 | 157 | 50 | 1.094 |
| Jeruk Nipis - Buruk | 725 | 155 | 155 | 50 | 1.085 |
| Jeruk - Baik | 816 | 175 | 175 | 50 | 1.216 |
| Jeruk - Buruk | 776 | 167 | 166 | 50 | 1.159 |
| **Total** | **7.577** | **1.624** | **1.624** | **500** | **11.325** |

Tidak ada gambar identik yang muncul di lebih dari satu subset (train, validation, test, demo).

### Keseimbangan Kelas dan Augmentasi

Kelas terbanyak adalah Jeruk - Baik (1.216 gambar) dan tersedikit Jeruk Nipis - Buruk (1.085 gambar), dengan **rasio imbalance 1,12**. Karena data sudah seimbang secara alami, **tidak dipakai class weight maupun oversampling/undersampling**.

Augmentasi dilakukan **offline dan hanya pada data train**, sebanyak 1 salinan per gambar:

| | Jumlah |
|---|---:|
| Gambar train asli | 7.577 |
| Gambar hasil augmentasi | 7.577 |
| Rasio asli : augmentasi | **1 : 1** (batas ketentuan 1 : 4) |
| Total data untuk training | 15.154 |

Transformasi yang dipakai: flip horizontal dan vertikal, rotasi sekitar ±22°, zoom −15% sampai +10%, translasi ±8%, brightness ±12%, dan contrast ±15%. Hue dan saturasi sengaja **tidak diubah** karena warna adalah petunjuk utama buah busuk atau segar.

![Contoh augmentasi](assets/07_contoh_augmentasi.png)

---

## Exploratory Data Analysis (EDA)

EDA dilakukan sebelum training untuk menjawab empat pertanyaan: apakah kelas seimbang, seperti apa wujud tiap kelas, apakah ukuran gambar seragam, dan bagaimana karakter warnanya. Jawabannya menentukan metrik, strategi resize, dan jenis augmentasi yang aman dipakai. Semua grafik berasal dari bagian 4 di notebook utama.

### 1. Distribusi Kelas

Kelas terbanyak adalah Jeruk - Baik (1.216 gambar) dan tersedikit Jeruk Nipis - Buruk (1.085 gambar), dengan rasio imbalance 1,12. Jumlah gambar baik (5.724) dan buruk (5.601) juga hampir sama. Karena itu tidak dipakai class weight maupun resampling, dan akurasi tetap bermakna sebagai metrik utama (macro F1 tetap dilaporkan).

![Distribusi kelas](assets/01_distribusi_kelas.png)

![Komposisi split](assets/06_split.png)

### 2. Contoh Gambar per Kelas

Latar dan pencahayaan sangat bervariasi, sehingga model dipaksa belajar dari buahnya, bukan dari latar. Buah buruk ditandai bercak cokelat atau hitam, kulit keriput, dan jamur, yang sebagian besar berupa ciri warna dan tekstur. Pasangan yang berpotensi tertukar adalah jeruk dan jeruk nipis, serta buah baik dan buruk yang kerusakannya masih kecil.

![Contoh gambar per kelas](assets/02_contoh_gambar.png)

### 3. Ukuran Gambar dan Ukuran File

Semua gambar berwarna RGB. Sebagian besar berukuran 256×256 (6.843 gambar), lalu 192×256 (3.428) dan 256×192 (1.033), dan hanya 21 gambar berukuran 144×256 atau 256×144. Karena ukurannya hampir seragam, semua gambar cukup di-resize ke 224×224, ukuran input asli MobileNetV2, dan kedua model memakai ukuran yang sama supaya perbandingannya adil. Ukuran file kebanyakan 15 sampai 30 KB dan tidak dipakai sebagai fitur.

![Ukuran gambar dan file](assets/03_ukuran_gambar.png)

### 4. Analisis Warna

Rata-rata warna dihitung dari 150 sampel per kelas. Buah buruk umumnya lebih pucat: saturasinya lebih rendah daripada buah baik, misalnya apel (72 vs 97), pisang (48 vs 71), dan jeruk (66 vs 96). Kecerahannya justru sedikit lebih tinggi, misalnya jeruk (195 vs 165) dan apel (172 vs 151), yang kemungkinan juga dipengaruhi latar. Jeruk nipis menjadi pengecualian karena saturasi buah baik dan buruknya hampir sama (55), sehingga model harus lebih mengandalkan bercak dan tekstur. Temuan ini menjadi alasan augmentasi hanya mengubah brightness dan contrast sedikit (±12–15%), sedangkan hue dan saturasi tidak diubah supaya buah segar tidak terlihat busuk atau sebaliknya.

![Analisis warna](assets/04_analisis_warna.png)

### 5. Gambar Rata-rata per Kelas

Pada gambar rata-rata, buah hampir selalu berada di tengah frame dengan latar abu-abu atau putih. Warna rata-rata kelas buruk cenderung bergeser ke cokelat, paling jelas pada pisang, jambu biji, dan jeruk nipis, sedangkan kelas baik mempertahankan warna khas buahnya (hijau untuk jambu biji dan jeruk nipis, kuning untuk pisang).

![Gambar rata-rata per kelas](assets/05_gambar_rata_rata.png)

---

## Arsitektur Model

### 1. CNN Custom (Baseline)

**Alur arsitektur:**

```
Input 224x224x3 (piksel 0-255)
    |
Rescaling (1/255)
    |
Conv2D(32)  -> BatchNorm -> ReLU -> MaxPool              224 -> 112
    |
[Conv2D(64)  -> BatchNorm -> ReLU] x2 -> MaxPool         112 -> 56
    |
[Conv2D(128) -> BatchNorm -> ReLU] x2 -> MaxPool          56 -> 28
    |
[Conv2D(256) -> BatchNorm -> ReLU] x2  (last_conv, dipakai Grad-CAM)
    |
GlobalAveragePooling2D -> Dropout(0.5)
    |
Dense(10, softmax)
```

**Ciri utama:**

- Jumlah filter naik bertahap 32 -> 64 -> 128 -> 256
- Dua konvolusi 3×3 per blok (receptive field setara 5×5 dengan parameter lebih sedikit)
- Batch Normalization setelah setiap konvolusi, L2 regularization 1e-4
- Global Average Pooling sebagai pengganti Flatten agar parameter tetap kecil
- Blok terakhir tanpa pooling agar heatmap Grad-CAM beresolusi 28×28
- **Total parameter:** 1.168.362 (trainable 1.166.506)

**Konfigurasi training:**

- Optimizer: Adam (lr = 0,001)
- Loss: sparse categorical crossentropy
- Epoch: 40 (maksimum 40, dengan EarlyStopping dan ReduceLROnPlateau)
- Batch size: 32
- Waktu training: sekitar 404 menit di CPU

---

### 2. MobileNetV2 (Transfer Learning)

**Alur arsitektur:**

```
Input 224x224x3 (piksel 0-255)
    |
Rescaling (1/127.5, offset -1)      -> rentang -1 sampai 1
    |
MobileNetV2 backbone (bobot ImageNet, tanpa top)
    |
out_relu 7x7x1280 (dipakai Grad-CAM)
    |
GlobalAveragePooling2D -> Dropout(0.3)
    |
Dense(10, softmax)
```

**Strategi training dua fase:**

- **Fase 1 (feature extraction):** backbone dibekukan, hanya head yang dilatih. Learning rate 1e-3, maksimum 10 epoch. Parameter trainable: 12.810.
- **Fase 2 (fine-tuning):** layer mulai `block_13_expand` dibuka, BatchNormalization tetap beku. Learning rate 1e-5, maksimum 15 epoch. Parameter trainable: 1.676.170.
- **Total parameter:** 2.270.794
- Total 25 epoch, waktu training sekitar 44 menit di CPU

**Keunggulan arsitektur:**

- Ringan berkat depthwise separable convolution dan inverted residual
- Cocok untuk aplikasi web dan perangkat dengan sumber daya terbatas
- Fitur ImageNet membuat model konvergen jauh lebih cepat

**Preprocessing:**

- Normalisasi ke rentang [-1, 1] dilakukan **di dalam model**, sama seperti `mobilenet_v2.preprocess_input`
- Aplikasi web cukup mengirim gambar RGB 224×224 dengan piksel 0-255

---

### Ringkasan Konfigurasi Training

| Model | Optimizer | Learning rate | Epoch | Batch size | Total parameter | Parameter trainable |
|---|---|---|---:|---:|---:|---:|
| CNN custom | Adam | 1e-3 | 40 | 32 | 1.168.362 | 1.166.506 |
| MobileNetV2 | Adam | 1e-3 (fase 1), 1e-5 (fase 2) | 25 | 32 | 2.270.794 | 1.676.170 |

Callbacks yang dipakai pada kedua model: EarlyStopping (pantau `val_loss`, kembalikan bobot terbaik), ReduceLROnPlateau (faktor 0,3), ModelCheckpoint, dan CSVLogger.

---

## Perbandingan Performa

### Perbandingan Keseluruhan (Test Set, 1.624 gambar)

| Model | Accuracy | Precision | Recall | F1-Score | Parameter | Ukuran file | Epoch | Waktu training |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **MobileNetV2** | **99,63%** | **0,9963** | **0,9963** | **0,9963** | 2,27 juta | 23,1 MB | 25 | 44 menit |
| CNN custom | 99,57% | 0,9958 | 0,9958 | 0,9958 | 1,17 juta | 14,1 MB | 40 | 404 menit |

Precision, recall, dan F1 adalah rata-rata macro.

**Uji signifikansi (McNemar):** CNN benar tapi MobileNetV2 salah pada 4 gambar, sebaliknya pada 5 gambar. p-value = 1,0, sehingga **perbedaan akurasi kedua model tidak signifikan secara statistik**. MobileNetV2 tetap dipilih sebagai model utama karena macro F1-nya sedikit lebih tinggi, dilatih jauh lebih cepat (44 vs 404 menit), dan inferensinya lebih cepat (729 vs 5.239 ms per gambar di CPU laptop).

### Cek Overfitting

| Model | Train acc | Val acc | Test acc | Selisih train - test | Kesimpulan |
|---|---:|---:|---:|---:|---|
| CNN custom | 99,99% | 99,51% | 99,57% | +0,42% | Good fit |
| MobileNetV2 | 100,00% | 99,75% | 99,63% | +0,37% | Good fit |

Selisih akurasi train dan test di bawah 0,5 poin pada kedua model, jadi tidak ada indikasi overfitting maupun underfitting.

### Jenis Buah vs Kualitas

| Model | Akurasi 10 kelas | Akurasi jenis buah | Akurasi kualitas |
|---|---:|---:|---:|
| CNN custom | 99,57% | 99,69% | 99,88% |
| MobileNetV2 | 99,63% | 99,88% | 99,69% |

CNN custom sedikit lebih baik dalam menilai kualitas, sedangkan MobileNetV2 sedikit lebih baik dalam mengenali jenis buah.

### Visualisasi Perbandingan

![Perbandingan model](assets/12_perbandingan_model.png)

### Kurva Akurasi dan Loss

#### CNN Custom

![Riwayat training CNN](assets/08_kurva_cnn.png)

Akurasi validasi CNN naik-turun tajam di 10 epoch pertama (selisih train - val sempat mencapai 28 poin). Setelah ReduceLROnPlateau menurunkan learning rate di epoch 11 dan 18, kurva menjadi stabil dan selisihnya mendekati nol. Val loss terbaik tercapai di epoch 39 (val acc 99,51%).

#### MobileNetV2

![Riwayat training MobileNetV2](assets/09_kurva_mobilenetv2.png)

MobileNetV2 sudah mencapai val acc 99,01% di fase 1 hanya dengan melatih head. Fine-tuning di fase 2 menaikkannya menjadi 99,88%. Perbandingan kedua fase ini ditampilkan di panel kanan bawah ("Akurasi val terbaik per fase"): kenaikan dari fine-tuning sebesar +0,87 poin, atau sekitar +0,88% relatif terhadap fase 1. Kenaikannya kecil karena fitur ImageNet saja sudah hampir cukup untuk dataset ini. Kurva train dan validasi berimpit sejak awal, jauh lebih stabil daripada CNN.

---

## Performa per Kelas

### Ringkasan F1 per Kelas

![F1 per kelas](assets/11_f1_per_kelas.png)

| Kelas | F1 CNN | F1 MobileNetV2 | Pemenang |
|---|---:|---:|---|
| Apel - Baik | 0,991 | **0,997** | MobileNetV2 |
| Apel - Buruk | 0,997 | **1,000** | MobileNetV2 |
| Pisang - Baik | **1,000** | 0,997 | CNN custom |
| Pisang - Buruk | 0,997 | 0,997 | Seri |
| Jambu Biji - Baik | 0,988 | **0,994** | MobileNetV2 |
| Jambu Biji - Buruk | 1,000 | 1,000 | Seri |
| Jeruk Nipis - Baik | **1,000** | 0,994 | CNN custom |
| Jeruk Nipis - Buruk | **0,997** | 0,994 | CNN custom |
| Jeruk - Baik | 0,991 | **0,997** | MobileNetV2 |
| Jeruk - Buruk | **0,997** | 0,994 | CNN custom |

Hasilnya imbang: masing-masing model unggul di 4 kelas dan seri di 2 kelas.

### Rincian Kelas yang Paling Menantang

Kolom "Selisih confidence" adalah rata-rata keyakinan saat prediksi benar dikurangi saat salah, untuk gambar dari kelas tersebut. Tanda "-" berarti tidak ada kesalahan di kelas itu.

#### Jambu Biji - Baik

| Model | Precision | Recall | F1 | Akurasi kelas | Selisih confidence |
|---|---:|---:|---:|---:|---:|
| MobileNetV2 | 1,000 | 0,988 | 0,994 | 98,8% | 0,211 |
| CNN custom | 0,994 | 0,982 | 0,988 | 98,2% | 0,198 |

**Pemenang: MobileNetV2.** Ini kelas dengan akurasi terendah di kedua model. Jambu biji yang masih hijau sering mirip apel hijau atau jeruk.

#### Jeruk Nipis - Baik

| Model | Precision | Recall | F1 | Akurasi kelas | Selisih confidence |
|---|---:|---:|---:|---:|---:|
| CNN custom | 1,000 | 1,000 | 1,000 | 100,0% | - |
| MobileNetV2 | 1,000 | 0,987 | 0,994 | 98,7% | 0,202 |

**Pemenang: CNN custom.** Kedua kesalahan MobileNetV2 di kelas ini adalah jeruk nipis baik yang dianggap buruk.

#### Apel - Baik

| Model | Precision | Recall | F1 | Akurasi kelas | Selisih confidence |
|---|---:|---:|---:|---:|---:|
| MobileNetV2 | 0,994 | 1,000 | 0,997 | 100,0% | - |
| CNN custom | 0,994 | 0,988 | 0,991 | 98,8% | 0,080 |

**Pemenang: MobileNetV2.** Selisih confidence CNN di kelas ini kecil (0,080), artinya saat CNN salah menebak apel baik, ia tetap sangat yakin.

#### Jeruk - Baik

| Model | Precision | Recall | F1 | Akurasi kelas | Selisih confidence |
|---|---:|---:|---:|---:|---:|
| MobileNetV2 | 0,994 | 1,000 | 0,997 | 100,0% | - |
| CNN custom | 0,989 | 0,994 | 0,991 | 99,4% | 0,465 |

**Pemenang: MobileNetV2.**

#### Pisang - Buruk

| Model | Precision | Recall | F1 | Akurasi kelas | Selisih confidence |
|---|---:|---:|---:|---:|---:|
| CNN custom | 1,000 | 0,994 | 0,997 | 99,4% | 0,471 |
| MobileNetV2 | 1,000 | 0,994 | 0,997 | 99,4% | 0,002 |

**Seri.** Namun selisih confidence MobileNetV2 hampir nol: satu-satunya kesalahannya (pisang buruk dianggap baik) terjadi dengan confidence 0,998.

Tabel lengkap untuk 10 kelas ada di `reports/per_class_metrics.csv`.

---

## Analisis Kesalahan (Error Analysis)

### Jenis Kesalahan

| Jenis kesalahan | CNN custom | MobileNetV2 |
|---|---:|---:|
| Salah jenis buah | 5 | 1 |
| Salah kualitas | 2 | 4 |
| Salah buah dan kualitas | 0 | 1 |
| **Total salah** | **7 dari 1.624** | **6 dari 1.624** |

Pola kedua model berlawanan. Kesalahan CNN didominasi salah mengenali jenis buah, sedangkan kesalahan MobileNetV2 didominasi salah menilai kualitas.

![Confusion matrix kedua model](assets/10_confusion_matrix.png)

### MobileNetV2 (Model Terbaik)

#### Pola Kesalahan

| Label asli | Prediksi | Jumlah | Porsi dari kesalahan kelas asli | Rata-rata confidence |
|---|---|---:|---:|---:|
| Jeruk Nipis - Baik | Jeruk Nipis - Buruk | 2 | 100% | 0,798 |
| Pisang - Buruk | Pisang - Baik | 1 | 100% | 0,998 |
| Jambu Biji - Baik | Apel - Baik | 1 | 50% | 0,625 |
| Jambu Biji - Baik | Jeruk - Buruk | 1 | 50% | 0,950 |
| Jeruk - Buruk | Jeruk - Baik | 1 | 100% | 0,513 |

#### Temuan Utama

1. **Kesalahan kualitas mendominasi** (4 dari 6). Jenis buahnya benar, tapi tingkat kerusakannya salah dinilai. Contohnya jeruk nipis baik dengan bintik atau perubahan warna kecil yang dianggap buruk.
2. **Jambu biji baik** adalah satu-satunya kelas yang tertukar jenis buahnya (dengan apel dan jeruk), karena warna hijau dan bentuk bulatnya mirip.
3. **Model bisa membedakan kapan ia yakin:**
   - Confidence rata-rata saat benar: **0,999**
   - Confidence rata-rata saat salah: **0,780**
   - **Selisih: 0,218**

#### Kesalahan per Tingkat Confidence

| Tingkat confidence | Jumlah kesalahan | Persentase |
|---|---:|---:|
| Rendah (< 0,6) | 1 | 16,7% |
| Sedang (0,6 - 0,8) | 2 | 33,3% |
| Tinggi (≥ 0,8) | 3 | 50,0% |

Setengah kesalahan terjadi dengan confidence tinggi. Artinya ada beberapa gambar yang memang "menipu" model secara sistematis (misalnya pisang buruk yang tampak masih kuning), bukan sekadar model ragu. Dengan threshold 0,7, model masih menjawab 99,7% gambar test dengan akurasi 99,81%, jadi aplikasi web memakai threshold ini untuk menampilkan peringatan "kurang yakin".

![Analisis kesalahan MobileNetV2](assets/mobilenetv2_analisis_kesalahan.png)

#### Contoh Salah Klasifikasi

![Contoh salah MobileNetV2](assets/mobilenetv2_contoh_salah.png)

![Distribusi confidence model terbaik](assets/15_distribusi_confidence.png)

---

### CNN Custom

#### Pola Kesalahan

| Label asli | Prediksi | Jumlah | Porsi dari kesalahan kelas asli | Rata-rata confidence |
|---|---|---:|---:|---:|
| Jambu Biji - Baik | Jeruk - Baik | 2 | 66,7% | 0,892 |
| Apel - Baik | Apel - Buruk | 1 | 50,0% | 0,992 |
| Apel - Baik | Jambu Biji - Baik | 1 | 50,0% | 0,834 |
| Pisang - Buruk | Jeruk Nipis - Buruk | 1 | 100% | 0,528 |
| Jambu Biji - Baik | Apel - Baik | 1 | 33,3% | 0,607 |
| Jeruk - Baik | Jeruk - Buruk | 1 | 100% | 0,532 |

#### Analisis Confidence

- Confidence rata-rata saat benar: **0,996**
- Confidence rata-rata saat salah: **0,754**
- **Selisih: 0,242** (sedikit lebih baik daripada MobileNetV2)

| Tingkat confidence | Jumlah kesalahan | Persentase |
|---|---:|---:|
| Rendah (< 0,6) | 2 | 28,6% |
| Sedang (0,6 - 0,8) | 1 | 14,3% |
| Tinggi (≥ 0,8) | 4 | 57,1% |

**Catatan:** kesalahan CNN berpusat pada tiga buah yang mirip, yaitu jambu biji, apel, dan jeruk. Jambu Biji - Baik dianggap Jeruk - Baik dua kali dengan confidence 0,89. Ada juga kesalahan yang aneh, yaitu pisang buruk yang dianggap jeruk nipis. Ini menunjukkan CNN sesekali bergantung pada warna dan tekstur kulit, bukan bentuk buah.

![Analisis kesalahan CNN](assets/cnn_analisis_kesalahan.png)

#### Contoh Salah Klasifikasi

![Contoh salah CNN](assets/cnn_contoh_salah.png)

---

## Interpretabilitas (Grad-CAM dan LIME)

Kedua model dijelaskan dengan dua metode XAI:

- **Grad-CAM** menyorot area gambar yang paling memengaruhi prediksi (merah = paling berpengaruh). Layer yang dipakai: `last_conv` (28×28) untuk CNN custom dan `out_relu` (7×7) untuk MobileNetV2.
- **LIME** memecah gambar menjadi superpixel lalu melihat bagian mana yang paling menaikkan probabilitas kelas. Metode ini tidak bergantung pada gradien, jadi dipakai untuk memvalidasi silang Grad-CAM.

| Visualisasi | CNN custom | MobileNetV2 |
|---|:---:|:---:|
| Grad-CAM per kelas (prediksi benar) | Ya | Ya |
| Grad-CAM pada prediksi salah | Ya | Ya |
| LIME vs Grad-CAM | Ya | Ya |

### Grad-CAM per Kelas: CNN Custom vs MobileNetV2

Satu gambar test per kelas. Baris kedua adalah Grad-CAM **CNN custom** dan baris ketiga **MobileNetV2**.

![Grad-CAM per kelas](assets/16_gradcam_per_kelas.png)

**Temuan:**

- **MobileNetV2** konsisten memusatkan perhatian pada **badan buah** di semua kelas, termasuk saat ada beberapa buah sekaligus dalam satu foto.
- **CNN custom** menghasilkan heatmap lebih detail (28×28), tetapi beberapa kali menyorot area di luar buah, misalnya tepi gambar dan alas kain pada jambu biji baik. Pada beberapa kelas (pisang, jeruk buruk) aktivasinya lemah dan menyebar walaupun prediksinya benar.
- Ini menjelaskan kenapa CNN lebih sering salah jenis buah: sebagian keputusannya dipengaruhi konteks di sekitar buah.

### MobileNetV2

#### Grad-CAM pada Kesalahan

Kolom tengah menunjukkan area yang membuat model memilih kelas yang salah, dan kolom kanan menunjukkan bukti untuk kelas yang benar.

![Grad-CAM pada kesalahan MobileNetV2](assets/17_gradcam_kesalahan.png)

Pada beberapa kesalahan, perhatian MobileNetV2 tidak jatuh di buah. Contohnya jeruk nipis baik yang dipegang dengan sarung tangan putih: model menyorot sarung tangan dan memprediksi "buruk". Pada jambu biji di atas latar biru terang, heatmap juga menyebar ke latar. Artinya latar dan benda di sekitar buah yang tidak lazim masih bisa mengecoh model.

#### LIME vs Grad-CAM

![LIME vs Grad-CAM MobileNetV2](assets/18_lime_vs_gradcam.png)

Pada apel baik dan pisang buruk, LIME dan Grad-CAM sama-sama menunjuk badan buah. Pada jeruk nipis baik, LIME ikut menandai sebagian tangan, sedangkan Grad-CAM tetap di kedua buah.

### CNN Custom

#### Grad-CAM pada Kesalahan

![Grad-CAM pada kesalahan CNN](assets/17_gradcam_kesalahan_cnn.png)

#### LIME vs Grad-CAM

Tiga gambar yang dipakai sama dengan gambar LIME MobileNetV2, jadi kedua model bisa dibandingkan langsung.

![LIME vs Grad-CAM CNN](assets/18_lime_vs_gradcam_cnn.png)

---

## Perbandingan Menyeluruh

### Kelebihan dan Kekurangan

| Model | Kelebihan | Kekurangan | Penggunaan yang cocok |
|---|---|---|---|
| **MobileNetV2** | Akurasi dan macro F1 tertinggi (99,63% / 0,9963)<br>Paling jarang salah jenis buah (2 dari 6 kesalahan)<br>Grad-CAM fokus pada badan buah<br>Training 9 kali lebih cepat (44 menit)<br>Inferensi lebih cepat (729 ms/gambar di CPU)<br>Tersedia versi TFLite 4,5 MB | Ukuran file lebih besar (23,1 MB)<br>Lebih sering salah menilai kualitas (4 dari 6)<br>Satu kesalahan dengan confidence 0,998 | Model utama aplikasi web |
| **CNN custom** | Parameter paling sedikit (1,17 juta) dan file 14,1 MB<br>Akurasi kualitas tertinggi (99,88%)<br>Selisih confidence benar vs salah terbesar (0,242)<br>Tidak bergantung bobot pretrained | Training lama (404 menit) dan kurva awal tidak stabil<br>Inferensi lambat di CPU (5.239 ms/gambar) karena konvolusi pada resolusi penuh<br>Lebih sering tertukar antar buah mirip (jambu biji, apel, jeruk)<br>Grad-CAM kadang menyorot latar | Baseline dan pembanding |

### Sanity Check pada Data Demo

Model terbaik diuji pada 500 gambar demo yang tidak pernah dipakai untuk training, validasi, maupun pemilihan model:

| | Akurasi |
|---|---:|
| Test set | 99,63% |
| Data demo | **99,40%** (macro F1 0,9940) |

Akurasi per kelas di data demo 100% untuk 7 kelas dan 98% untuk Jeruk Nipis - Baik, Jeruk Nipis - Buruk, dan Jeruk - Baik. Angka ini konsisten dengan test set, jadi pipeline preprocessing web sudah sesuai.

---

## Pengaruh Augmentasi (4 Skenario)

Untuk melihat seberapa besar peran augmentasi, kedua model dilatih ulang **hanya dengan 7.577 foto train asli** (tanpa salinan augmentasi). Setelan lainnya sama persis dengan training utama: daftar train/val/test, seed 42, arsitektur, learning rate, batch size, epoch maksimum, EarlyStopping, dan ReduceLROnPlateau. Keempat model diuji dengan test set yang sama (1.624 gambar). Eksperimen ini ada di `source_code/fruit_quality_classification_ori.ipynb`, dan hasilnya disimpan terpisah di `model/ori/`, `reports/ori/`, dan `assets/ori/`.

| Model | Data latih | Gambar latih | Accuracy | Macro F1 | Salah ditebak | Epoch | Waktu training |
|---|---|---:|---:|---:|---:|---:|---:|
| CNN custom | Asli saja | 7.577 | 99,20% | 0,9921 | 13 | 40 | 235 menit |
| CNN custom | Asli + augmentasi | 15.154 | 99,57% | 0,9958 | 7 | 40 | 404 menit |
| MobileNetV2 | Asli saja | 7.577 | 99,51% | 0,9951 | 8 | 25 | 42 menit |
| **MobileNetV2** | **Asli + augmentasi** | 15.154 | **99,63%** | **0,9963** | **6** | 25 | 44 menit |

**Uji McNemar (asli saja vs asli + augmentasi, model yang sama):**

| Model | Benar hanya dengan augmentasi | Benar hanya tanpa augmentasi | p-value | Kesimpulan |
|---|---:|---:|---:|---|
| CNN custom | 7 | 1 | 0,070 | Tidak signifikan |
| MobileNetV2 | 3 | 1 | 0,625 | Tidak signifikan |

**Cek overfitting model tanpa augmentasi:**

| Model | Train acc | Val acc | Test acc | Selisih train - test | Kesimpulan |
|---|---:|---:|---:|---:|---|
| CNN custom (asli saja) | 99,92% | 99,45% | 99,20% | +0,72% | Good fit |
| MobileNetV2 (asli saja) | 99,99% | 99,69% | 99,51% | +0,48% | Good fit |

**Temuan:**

- Augmentasi menaikkan akurasi **kedua** model. Kesalahan CNN custom turun dari 13 menjadi 7 gambar, dan MobileNetV2 dari 8 menjadi 6 gambar.
- **CNN custom paling terbantu** (+0,37 poin). Model ini belajar dari nol, sehingga variasi tambahan dari augmentasi lebih berguna. MobileNetV2 hanya naik +0,12 poin karena sudah membawa pengetahuan dari ImageNet.
- Tanpa augmentasi, selisih train - test sedikit lebih besar (0,72 vs 0,42 poin pada CNN), tetapi masih jauh di bawah batas 5 poin, jadi tetap good fit.
- Menurut uji McNemar, perbedaannya **belum signifikan** (p > 0,05). Arahnya konsisten positif, tetapi dengan akurasi yang sudah di atas 99%, selisih beberapa gambar masih bisa terjadi karena kebetulan.
- Biayanya: augmentasi menggandakan data latih, sehingga training CNN custom lebih lama (404 vs 235 menit). Pada MobileNetV2 waktunya hampir sama karena backbone dibekukan pada fase pertama.

![Perbandingan 4 skenario](assets/ori/03_perbandingan_4_skenario.png)

![Grad-CAM 4 skenario](assets/ori/07_gradcam_4_skenario.png)

**Contoh augmentasi.** Setiap foto train asli punya satu salinan augmentasi (rasio 1:1) dengan flip, rotasi kecil, zoom, geser, serta perubahan kecerahan dan kontras. Variasi inilah yang tidak dilihat oleh model versi asli saja.

![Contoh augmentasi](assets/ori/10_contoh_augmentasi_sebelum_sesudah.png)

**Kurva training gabungan.** Garis putus-putus adalah train dan garis utuh adalah validation. Pada CNN custom, akurasi validasi versi asli saja jauh lebih naik-turun, bahkan masih turun ke sekitar 87% di epoch 22 dan 92% di epoch 32. Sebaliknya, versi dengan augmentasi sudah stabil sejak sekitar epoch 18. Pada MobileNetV2, kedua kurva hampir berimpit karena bobot ImageNet sudah membuat training stabil. Pada epoch terbaik, selisih akurasi train dan validation keempat model hanya 0,2 sampai 0,3 poin, jadi tidak ada yang overfitting. Manfaat augmentasi lebih terlihat pada stabilitas training CNN custom dan jumlah kesalahan di test set.

![Kurva training gabungan](assets/ori/09_kurva_gabungan_4_skenario.png)

---

## Fitur Aplikasi Web

### Gambaran Dashboard

Aplikasi web **Cek Buah** dipakai untuk mengecek jenis dan kondisi buah dari satu foto, lalu menunjukkan bagian foto yang paling memengaruhi keputusan model. Aplikasi ini punya tiga halaman: **Cek foto**, **Riwayat**, dan **Tentang model**.

Alur pemakaiannya:

1. Di halaman **Cek foto**, unggah foto buah, ambil lewat kamera, atau pilih salah satu dari lima foto contoh (satu per jenis buah, diambil acak dari data demo).
2. Model menampilkan jenis buah, kondisinya (masih bagus atau sudah busuk), tingkat keyakinan, peluang tiap kelas, dan heatmap Grad-CAM yang bisa digeser untuk dibandingkan dengan foto aslinya. Ikon buah di kartu hasil ikut berekspresi sesuai kondisinya dan memberi keterangan singkat di balon kata.
3. Hasil yang sama bisa dibandingkan dengan model lainnya. Ada juga pilihan untuk menampilkan versi yang dilatih tanpa augmentasi, sehingga terlihat 4 skenario sekaligus.
4. Setiap pengecekan tersimpan di halaman **Riwayat**, lengkap dengan grafik bagus vs busuk per jenis buah. Galerinya menampilkan 5 pengecekan terbaru, dan sisanya bisa dibuka dengan tombol **Lihat semua riwayat**. Riwayat ini terpisah untuk tiap pengunjung dan kosong lagi kalau halaman di-refresh.
5. Halaman **Tentang model** merangkum performa kedua model, biaya komputasinya, hasil eksperimen augmentasi, dan galeri foto uji yang salah ditebak beserta Grad-CAM-nya.

| Halaman Cek foto | Hasil pengecekan |
|:---:|:---:|
| ![Halaman Cek foto](assets/dashboard/01_cek_foto.png) | ![Hasil pengecekan](assets/dashboard/02_hasil_cek.png) |
| **Bandingkan dua model** | **Bandingkan 4 skenario** |
| ![Bandingkan dua model](assets/dashboard/03_bandingkan_model.png) | ![Bandingkan 4 skenario](assets/dashboard/06_bandingkan_4_skenario.png) |
| **Riwayat** | **Tentang model** |
| ![Riwayat](assets/dashboard/04_riwayat.png) | ![Tentang model](assets/dashboard/05_tentang_model.png) |

Semua tangkapan layar di atas memakai foto dari `data/demo/`.

### Daftar Fitur

- **Unggah foto:** prediksi jenis dan kualitas buah dari foto sendiri
- **Contoh dari data demo:** lima foto acak dari `data/demo/` (satu per jenis buah) yang tidak pernah dilihat model
- **Top-3 prediksi** beserta probabilitasnya
- **Heatmap Grad-CAM** untuk melihat area yang dipakai model
- **Peringatan confidence rendah** jika keyakinan model di bawah 0,7, ditampilkan di balon kata berwarna kuning
- **Pilihan model** antara MobileNetV2 dan CNN custom
- **Bandingkan model:** hasil CNN custom dan MobileNetV2 untuk foto yang sama ditampilkan berdampingan beserta Grad-CAM-nya, dengan opsi menampilkan juga versi data asli saja (4 skenario)
- **Riwayat pengecekan** dalam bentuk galeri (5 terbaru, bisa dibuka semua), lengkap dengan grafik bagus vs busuk dan filter jenis buah serta kondisi. Riwayat disimpan per pengunjung di memori sesi (maksimal 30 pengecekan), jadi tidak terlihat oleh pengunjung lain
- **Mode tebak-tebakan:** pengguna menebak kondisi buah dulu, lalu jawabannya dibandingkan dengan model
- **Halaman Tentang model:** grafik perbandingan kedua model, F1 per kelas, kurva latihan, hasil 4 skenario, dan galeri salah tebak (6 foto uji yang salah ditebak MobileNetV2 beserta Grad-CAM-nya)

Aplikasi tersedia dalam dua versi: **Streamlit** (`app.py`) dan **Flask** (folder `web/`).

---

## Instalasi

### Prasyarat

- Python 3.10 sampai 3.13
- PDM (atau pip)
- RAM minimal 8 GB
- GPU opsional (di Windows, TensorFlow hanya memakai CPU)

### Langkah 1: Clone Repository

```bash
git clone https://github.com/aamaliadiin/Project_UAP_ML-fruit_quality_classification_cnn_mobilenetv2.git fruit-quality-classification-cnn-mobilenetv2
cd fruit-quality-classification-cnn-mobilenetv2
```

Di Windows, letakkan folder di path pendek (misalnya `D:\fruit-quality-classification-cnn-mobilenetv2\`) agar tidak terkena batas panjang path.

### Langkah 2: Install Dependensi

Menggunakan PDM:

```bash
pip install pdm
pdm install
```

Menggunakan pip:

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Dengan pip, yang terpasang hanya paket untuk menjalankan aplikasi Streamlit. Untuk menjalankan notebook (training, Grad-CAM, LIME), pakai PDM.

### Langkah 3: Model

Model hasil training sudah tersedia di folder `model/`:

- `model/mobilenetv2_fruitnet.keras` (model utama)
- `model/cnn_fruitnet.keras`
- `model/*_fp16.tflite` (versi ringan)
- `model/label_map.json` dan `model/model_config.json`
- `model/mobilenetv2_imagenet_notop.h5` dan `model/cek_buah.npz` (pengekstrak fitur MobileNetV2 bawaan ImageNet dan regresi logistik kecil, dipakai aplikasi untuk cek "foto buah atau bukan")

### Langkah 4 (opsional): Melatih Ulang

1. Unduh `FruitNetDataset.zip` dari [Mendeley Data](https://data.mendeley.com/datasets/b6fftwbr2v/3) dan letakkan di `data/raw/FruitNet/` (tidak perlu diekstrak).
2. Buka `source_code/fruit_quality_classification.ipynb` di VS Code, pilih kernel `.venv`, lalu Run All.
3. Ubah `FORCE_RETRAIN = True` jika ingin melatih ulang walaupun model sudah ada.
4. (Opsional) Untuk eksperimen tanpa augmentasi, jalankan `source_code/fruit_quality_classification_ori.ipynb`. Notebook ini memakai daftar split yang sama dan menyimpan hasilnya di `model/ori/`, `reports/ori/`, dan `assets/ori/`, sehingga model utama tidak tertimpa. Jika terhenti di tengah jalan, cukup Run All lagi untuk melanjutkan.

---

## Penggunaan

### Menjalankan Aplikasi

```bash
pdm run app
# atau
streamlit run app.py
```

Aplikasi terbuka di `http://localhost:8501`.

### Contoh Pemakaian Model di Python

```python
import json
import numpy as np
import keras
from PIL import Image

model = keras.models.load_model("model/mobilenetv2_fruitnet.keras")
labels = json.load(open("model/label_map.json"))["classes"]

img = Image.open("foto_buah.jpg").convert("RGB").resize((224, 224))
x = np.asarray(img, dtype="float32")[None]      # piksel 0-255, normalisasi ada di dalam model

probs = model.predict(x)[0]
best = int(probs.argmax())
print(labels[best]["display_name"], f"{probs[best]:.1%}")
```

---

## Live Demo

Aplikasi web dapat dicoba di:

**[https://klasifikasi-kualitas-buah.streamlit.app](https://klasifikasi-kualitas-buah.streamlit.app)**

Gambar untuk mencoba tersedia di folder `data/demo/` (50 gambar per kelas).

---

## Struktur Proyek

```
fruit-quality-classification-cnn-mobilenetv2/
├── assets/                     grafik dan visualisasi untuk README
│   ├── dashboard/              tangkapan layar aplikasi Streamlit
│   └── ori/                    grafik eksperimen tanpa augmentasi
├── data/
│   ├── raw/FruitNet/           dataset asli (tidak di-commit)
│   ├── demo/                   500 gambar demo (50 per kelas)
│   └── splits/                 daftar file train/val/test/demo
├── model/
│   ├── mobilenetv2_fruitnet.keras
│   ├── mobilenetv2_fruitnet_fp16.tflite
│   ├── cnn_fruitnet.keras
│   ├── cnn_fruitnet_fp16.tflite
│   ├── label_map.json
│   ├── model_config.json
│   └── ori/                    model yang dilatih tanpa augmentasi
├── reports/                    metrik, riwayat training, tabel analisis (.csv/.json)
│   └── ori/                    hasil eksperimen tanpa augmentasi dan perbandingan 4 skenario
├── source_code/
│   ├── fruit_quality_classification.ipynb
│   └── fruit_quality_classification_ori.ipynb   eksperimen tanpa augmentasi
├── web/                        aplikasi versi Flask
├── app.py                      aplikasi Streamlit
├── pyproject.toml              konfigurasi PDM
├── requirements.txt
├── SETUP_VSCODE.md
└── README.md
```

---

## Teknologi

| Kategori | Library |
|---|---|
| Deep learning | TensorFlow 2.22, Keras 3 |
| Web | Streamlit |
| Data | NumPy, pandas, Pillow |
| Evaluasi | scikit-learn, SciPy |
| Visualisasi | Matplotlib, Seaborn |
| Interpretabilitas | Grad-CAM (implementasi sendiri), LIME, scikit-image |
| Manajemen paket | PDM |

---

## Keterbatasan

Hal-hal berikut perlu diingat saat membaca hasil model dan memakai aplikasinya.

**Dari sisi model dan data**

1. **Hanya mengenal 5 jenis buah.** Model 10 kelas selalu memilih salah satu kelas (apel, pisang, jambu biji, jeruk nipis, jeruk × baik/buruk), bahkan untuk foto wajah atau benda, dan confidence-nya bisa tetap di atas 0,9. Karena itu aplikasi Streamlit menjalankan cek terpisah "foto buah atau bukan": fitur dari MobileNetV2 bawaan ImageNet (belum dilatih ulang) masuk ke regresi logistik yang dilatih dengan 100 foto dari data train FruitNet (10 per kelas, ditambah versi cerminnya) sebagai buah dan foto bukan buah (orang, potongan kepala dan badan, hewan, benda, ruangan) dari Imagenette, Caltech-101, dan PASCAL VOC 2007. Kalau peluang "foto buah" di bawah 0,5, aplikasi menulis "Ini bukan buah" tanpa menyebut nama buah, vonis, atau persentase. Untuk pengujian, cek ini dilatih dulu dengan sekitar 5.200 foto bukan buah, lalu diuji pada foto yang tidak dipakai melatihnya (kategori Caltech-101 dan foto PASCAL VOC yang berbeda): buah yang salah ditolak 5 dari 500 foto `data/demo/` dan 2 dari 148 foto data uji FruitNet; foto bukan buah yang lolos 4 dari 3.701 (0,11%). Dari 400 foto wajah Caltech-101, 1.200 potongan orang/kepala/badan PASCAL VOC, dan 26 foto lain termasuk swafoto, tidak ada yang lolos. Keterbatasannya: semua contoh buah berasal dari FruitNet, jadi foto buah dengan latar atau cahaya yang sangat berbeda bisa ikut dianggap bukan buah; buah lain di luar 5 jenis (misalnya mangga) kemungkinan tetap lolos dan ditebak sebagai salah satu dari 5 jenis; benda bulat mirip buah masih bisa lolos; dan foto tangan kosong tidak diuji secara khusus (tangan hanya muncul di potongan foto orang). Versi yang dipakai aplikasi dilatih ulang dengan semua 8.876 foto bukan buah itu. Selain itu, kalau confidence model 10 kelas di bawah 0,7, aplikasi menulis "Belum yakin" tanpa vonis dan persentase.
2. **Akurasi diukur pada foto dari dataset yang sama.** Angka 99,63% (test set) dan 99,40% (data demo) sama-sama berasal dari FruitNet, yang difoto dengan cara dan latar yang mirip. Akurasi pada foto ponsel sehari-hari dengan latar, pencahayaan, dan varietas yang berbeda **belum diuji**, dan bisa lebih rendah. Ini disebut *domain shift*: foto yang sangat berbeda dari FruitNet, misalnya foto buah yang diambil dari layar, foto dengan banyak benda lain di sekitarnya, atau latar yang jauh berbeda, bisa ditolak sebagai "Ini bukan buah" atau salah ditebak walaupun isinya salah satu dari 5 buah. Contohnya, satu foto pisang yang difoto dari layar ponsel ditolak oleh cek "foto buah atau bukan". Penyebab pastinya belum diuji, tetapi dugaan terkuat adalah tampilan layar dan menu di sekitar pisang, dan Grad-CAM model 10 kelas juga paling banyak menyorot latar di atas pisang, bukan pisangnya.
3. **Hanya menilai tampilan luar.** Kualitas ditebak dari warna, bercak, dan tekstur kulit di foto. Kerusakan di dalam buah, rasa, atau tingkat kematangan yang tidak terlihat dari luar tidak bisa dideteksi.
4. **Kualitas hanya dua tingkat**, baik atau buruk. Buah yang mulai layu atau setengah busuk tetap dipaksa masuk ke salah satunya.
5. **Bisa salah walaupun sangat yakin.** Setengah kesalahan MobileNetV2 terjadi dengan confidence di atas 0,8, misalnya pisang buruk yang tampak masih kuning ditebak baik dengan confidence 0,998 (lihat [Analisis Kesalahan](#analisis-kesalahan-error-analysis)).
6. **Latar dan benda di sekitar buah bisa mengecoh.** Grad-CAM menunjukkan sarung tangan putih atau latar biru terang kadang ikut diperhatikan model, dan CNN custom beberapa kali menyorot latar (lihat [Interpretabilitas](#interpretabilitas-grad-cam-dan-lime)).
7. **Dataset berasal dari India.** Varietas lokal Indonesia, misalnya jeruk hijau, belum ada di data latih.
8. **Satu foto dianggap satu buah.** Foto berisi beberapa buah dengan kondisi berbeda hanya mendapat satu label.

**Dari sisi aplikasi**

- CNN custom lambat di CPU (sekitar 5,2 detik per foto), jadi aplikasi memakai MobileNetV2 sebagai model utama.
- Di versi online, riwayat hanya tersimpan selama halaman terbuka (paling banyak 30 pengecekan) dan kosong lagi kalau halaman di-refresh.
- Versi gratis Streamlit Community Cloud memorinya terbatas dan aplikasinya tidur kalau lama tidak dibuka, jadi pembukaan pertama bisa lambat.

---

## Pengembangan Selanjutnya

1. **Tingkat kualitas bertingkat**, misalnya segar, mulai layu, dan busuk, bukan hanya baik/buruk.
2. **Buah lokal Indonesia**: dataset ini berasal dari India, sehingga varietas lokal (misalnya jeruk hijau) perlu diuji.
3. **Deteksi beberapa buah sekaligus** dalam satu foto dengan model deteksi objek.
4. **Data jambu biji tambahan** untuk mengurangi kebingungan dengan apel dan jeruk.
5. **Deployment ringan** memakai TFLite di perangkat mobile.
6. **Data yang lebih beragam**: menambah foto 5 buah yang sama dari luar FruitNet (latar, pencahayaan, dan cara memotret yang berbeda) untuk melatih model dan cek "foto buah atau bukan", agar tidak mudah terkecoh *domain shift*.

---

## Referensi

**Dataset**

- Meshram, V., & Patil, K. (2022). FruitNet: Indian fruits image dataset with quality for machine learning applications. *Data in Brief*, 40, 107686. https://doi.org/10.1016/j.dib.2021.107686
- Meshram, V., & Patil, K. (2021). FruitNet: Indian Fruits Dataset with quality (Good, Bad & Mixed quality). Mendeley Data, V3. https://data.mendeley.com/datasets/b6fftwbr2v/3

**Model dan metode**

- Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. *CVPR*.
- Selvaraju, R. R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. *ICCV*.
- Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why Should I Trust You?": Explaining the Predictions of Any Classifier. *KDD*.
- McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), 153-157.

---

## Penulis

- **Amalia Dinda A** (202310370311360), Program Studi Informatika, Universitas Muhammadiyah Malang

---

## Statistik Ringkas

| Metrik | Nilai |
|---|---|
| Akurasi terbaik | 99,63% (MobileNetV2) |
| Macro F1 terbaik | 0,9963 (MobileNetV2) |
| Akurasi pada data demo | 99,40% |
| Jumlah model | 2 arsitektur, masing-masing dilatih dengan dan tanpa augmentasi |
| Akurasi tanpa augmentasi | 99,51% (MobileNetV2), 99,20% (CNN custom) |
| Jumlah kelas | 10 |
| Gambar dipakai | 11.325 |
| Gambar test | 1.624 |
| Kesalahan pada test | 6 (MobileNetV2), 7 (CNN custom) |
| Latensi MobileNetV2 (CPU laptop, 1 gambar) | 729 ms |
| Ukuran model TFLite MobileNetV2 | 4,5 MB |
