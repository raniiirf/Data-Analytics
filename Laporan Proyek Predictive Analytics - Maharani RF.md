# Laporan Proyek Predictive Analytics

**Nama:** Maharani Rizki Febrianti
**ID:** MC011D5X1270
**Grup:** MC-12

---

## Project Overview

Kesehatan mental merupakan hal yang fundamental. Kesehatan mental sama pentingnya dengan kesehatan fisik. Kita tidak bisa hanya menjaga salah satunya saja, kedua hal tersebut harus sejalan dan seimbang. World Health Organization (WHO) menyebutkan bahwa depresi adalah gangguan mental yang umum terjadi, depresi melibatkan perasaan yang tertekan atau kehilangan kesenangan dan menganggu aktivitas sehari-hari dalam waktu yang lama. Lebih dari 700000 orang di dunia melakukan bunuh diri setiap tahunnya [1]. Depresi bisa terjadi pada siapa saja. Secara nasional prevalensi depresi di Indonesia pada tahun 2023 sebesar 1.4% dengan prevalensi depresi paling tinggi ada pada kelompok anak muda (15-24 tahun), yaitu sebesar 2%. Tingginya proporsi depresi pada kelompok anak muda yang sering dikenal dengan gen Z atau generasi strawberi memerlukan perhatian [2]. Generasi ini sering menghadapi tekanan akademik, tuntutan sosial, krisis identitas, hingga kecemasan masa depan, yang meningkatkan risiko gangguan mental. Hal ini menandakan bahwa mahasiswa merupakan kelompok rentan yang perlu mendapatkan perhatian khusus dalam upaya deteksi dan penanganan dini depresi.

Masalah depresi pada mahasiswa tidak hanya berdampak pada kesehatan mental individu, tetapi juga dapat memengaruhi kinerja akademik, relasi sosial, dan bahkan berujung pada keputusan tragis seperti bunuh diri. Dalam konteks institusi pendidikan dan masyarakat, hal ini bisa menimbulkan kerugian sosial, psikologis, dan ekonomi yang cukup besar. Sayangnya, banyak kasus depresi tidak terdeteksi sejak dini karena kurangnya kesadaran atau akses layanan kesehatan mental.

Dengan berkembangnya teknologi, pendekatan berbasis machine learning dapat dimanfaatkan untuk membangun sistem deteksi dini depresi secara otomatis. Melalui pengumpulan dan analisis data mahasiswa seperti kebiasaan tidur, tekanan akademik, dan tingkat kepuasan hidup, kita dapat melatih model klasifikasi untuk memprediksi kemungkinan depresi.

> **Referensi**
> \[1] WHO. Depression. [https://www.who.int/news-room/fact-sheets/detail/depression](https://www.who.int/news-room/fact-sheets/detail/depression)
> \[2] Badan Kebijakan Pembangunan Kesehatan Kemenkes RI. [https://repository.badankebijakan.kemkes.go.id/id/eprint/5532/](https://repository.badankebijakan.kemkes.go.id/id/eprint/5532/)

---

##  Business Understanding

###  Problem Statements

1. Bagaimana memprediksi apakah mahasiswa mengalami depresi berdasarkan faktor akademik, gaya hidup, dan tekanan pribadi?
2. Algoritma machine learning mana yang paling efektif dalam mengklasifikasikan status depresi pada mahasiswa?

### Goals

1. Mengembangkan model prediktif untuk klasifikasi risiko depresi mahasiswa, serta mengidentifikasi hubungan antara fitur-fitur seperti tekanan akademik, stres finansial, jam belajar, dan kemungkinan mengalami depresi, serta membangun model prediktif dari data tersebut.
2. Membangun dan membandingkan dua model klasifikasi (Logistic Regression dan Random Forest), lalu memilih model terbaik berdasarkan hasil evaluasi.

### Solution Statements

* Mengembangkan dua model prediksi menggunakan Logistic Regression dan Random Forest untuk mengidentifikasi apakah seorang mahasiswa mengalami depresi berdasarkan fitur yang tersedia.
* Melakukan preprocessing data, konversi fitur kategorikal ke numerik, dan pemisahan data ke dalam train-validation-test set. Model dievaluasi menggunakan accuracy, precision, recall, dan F1-score agar hasil evaluasi lebih akurat.

---

Data Understanding

### Dataset

Dataset yang digunakan berjudul **"Depression Student Dataset"** yang bersumber dari Kaggle (https://www.kaggle.com/datasets/ikynahidwin/depression-student-dataset/data). Dataset ini terdiri dari **502 baris dan 11 kolom**, yang mencerminkan hasil survei terhadap mahasiswa mengenai berbagai faktor yang berkaitan dengan gaya hidup, tekanan akademik, dan kondisi psikologis.

### Fitur-fitur

| Nama Fitur | Deskripsi |
|------------|-----------|
| `Gender` | Jenis kelamin (Male/Female) |
| `Age` | Usia mahasiswa |
| `Academic Pressure` | Tingkat tekanan akademik (skala 1–5) |
| `Study Satisfaction` | Kepuasan terhadap proses belajar (skala 1–5) |
| `Sleep Duration` | Kategori durasi tidur (Short/Medium/Long) |
| `Dietary Habits` | Pola makan (Healthy/Moderate/Unhealthy) |
| `Have you ever had suicidal thoughts?` | Pernah memiliki pikiran bunuh diri (Yes/No) |
| `Study Hours` | Jam belajar per hari |
| `Financial Stress` | Tingkat stres finansial (skala 1–5) |
| `Family History of Mental Illness` | Riwayat gangguan mental dalam keluarga (Yes/No) |
| `Depression` | Target variabel (Yes/No) – apakah mahasiswa mengalami depresi |

### 📌 Pemeriksaan Kondisi Awal Data

Untuk memahami kualitas data sebelum dilakukan analisis dan modeling, dilakukan beberapa pemeriksaan awal:

#### 1. Cek Dimensi dan Tipe Data
```python
df.shape
df.info()
```

Hasil: Dataset memiliki 502 baris dan 11 kolom. Semua fitur memiliki tipe data yang sesuai (object dan numerik).

#### 2. Cek Nilai Hilang (Missing Values)
```python
df.isnull().sum()
```
Hasil: Tidak ditemukan nilai hilang pada kolom mana pun. Artinya, data cukup bersih dari segi completeness.

#### 3. Cek Duplikasi
```python
df.duplicated().sum()
``` 
Hasil: Tidak ditemukan baris yang duplikat, menunjukkan integritas data relatif baik.

#### 4. Statistik Deskriptif untuk Fitur Numerik
```python
df.describe()
```
Insight:
Rentang usia mahasiswa berada antara nilai minimum hingga maksimum yang wajar.
Variabel seperti Academic Pressure, Study Satisfaction, dan Financial Stress berada dalam rentang skala 1–5.
Study Hours menunjukkan variabilitas yang lebih tinggi, perlu dicek kemungkinan outlier.

#### 5. Deteksi Outlier (Boxplot)
```
sns.boxplot(data=df[['Age', 'Study Hours', 'Academic Pressure', 'Financial Stress']])
```
Hasil: Terlihat ada beberapa nilai ekstrem khususnya pada Study Hours, yang bisa dipertimbangkan untuk ditangani pada tahap preprocessing.

## Data Preparation

langkah-langkah yang dilakukan dalam tahap persiapan data sebelum pelatihan model:

1. **Standarisasi Nama Kolom**
   Semua nama kolom diubah menjadi huruf kecil dan spasi diganti dengan garis bawah (\_), untuk memudahkan memudahkan eksplorasi dan pemodelan. 
   Kode:

   ```python
   df.columns = df.columns.str.lower().str.replace(' ', '_')
   ```

2. **Encoding Variabel Kategori menjadi Numerik (Label Encoding)**
   Tiga kolom kategorikal berikut diubah menjadi bentuk numerik (kode) menggunakan `.astype('category').cat.codes` 

   * `have_you_ever_had_suicidal_thoughts_?`
   * `family_history_of_mental_illness`
   * `depression` (target variabel)

3. **Pembagian Dataset ke Dalam Train, Validasi, dan Test**
   Dataset dibagi menjadi:

   * **Train + Validation (80%)**
   * **Test (20%)**

   Kemudian **Train + Validation** dibagi lagi menjadi:

   * **Train (56%)**
   * **Validation (24%)**

   Pembagian dilakukan secara **stratified** berdasarkan label target `depression` untuk menjaga distribusi kelas.

4. **Identifikasi Kolom Numerik dan Kategorikal**
   Kolom numerik dan kategorikal ditentukan secara eksplisit untuk membantu tahap transformasi selanjutnya:

   * **Numerik**: `age`, `academic_pressure`, `study_satisfaction`, `study_hours`, `have_you_ever_had_suicidal_thoughts_?`, `financial_stress`, `family_history_of_mental_illness`
   * **Kategorikal**: `gender`, `dietary_habits`, `sleep_duration`

5. **Encoding Variabel Kategori Tambahan (One-Hot Encoding)**
   Untuk fitur kategorikal lainnya seperti:

   * `gender`
   * `dietary_habits`
   * `sleep_duration`

   dilakukan **One-Hot Encoding** menggunakan `pd.get_dummies()` agar fitur ini dapat diubah ke bentuk numerik biner tanpa mempengaruhi distribusi ordinal.

6. **Penyelarasan Kolom Fitur antar Set Data**
   Setelah proses encoding, struktur kolom antara dataset pelatihan, validasi, dan pengujian bisa saja tidak konsisten. Untuk itu, dilakukan penyelarasan kolom menggunakan `.reindex()` agar semua set memiliki fitur yang sama:

   ```python
   X_val = X_val.reindex(columns=X_train.columns, fill_value=0)
   X_test = X_test.reindex(columns=X_train.columns, fill_value=0)
   ```


## Modeling

### Algoritma yang digunakan:

1. **Logistic Regression**
   - **Parameter penting:** `solver='liblinear'`, `max_iter=1000`, `random_state=42`
   - **Cara kerja:** Logistic Regression adalah model klasifikasi linier yang menggunakan fungsi sigmoid untuk memetakan kombinasi linier dari input fitur menjadi nilai probabilitas antara 0 dan 1. Output probabilitas kemudian dikonversi ke kelas (misalnya 0 = tidak depresi, 1 = depresi).
   - **Keunggulan:**
     - Mudah diinterpretasikan.
     - Efisien untuk data dengan relasi linier.
   - **Kekurangan:**
     - Kurang cocok untuk data kompleks atau hubungan non-linier antar fitur.

2. **Random Forest**
   - **Parameter penting:** `n_estimators=100`, `random_state=42`
   - **Cara kerja:** Random Forest adalah algoritma ensemble learning berbasis decision tree. Ia membentuk banyak pohon keputusan dari subset data dan fitur secara acak, lalu menggabungkan prediksi semua pohon untuk mendapatkan hasil akhir melalui voting (klasifikasi) atau rata-rata (regresi).
   - **Keunggulan:**
     - Mampu menangani data non-linier dan fitur interaktif.
     - Lebih robust terhadap outlier dan noise.
   - **Kekurangan:**
     - Kurang interpretatif dibandingkan model linier.
     - Bisa overfitting jika jumlah pohon atau kedalaman pohon terlalu besar.


---

## Evaluation

### Metrik yang digunakan:

* **Accuracy**: Proporsi prediksi benar dari seluruh prediksi.
* **Precision**: Dari seluruh prediksi "Depresi", berapa yang benar.
* **Recall**: Dari semua kasus "Depresi" sebenarnya, berapa yang berhasil diprediksi.
* **F1-score**: Harmonis antara precision dan recall.

hasil:

#### Logistic Regression

* **Akurasi Test:** 99.01%
* **Classification Report:**

  * Kelas 0: Precision = 1.00, Recall = 0.98, F1-Score = 0.99
  * Kelas 1: Precision = 0.98, Recall = 1.00, F1-Score = 0.99
* **Confusion Matrix:**

  ```
  [[49  1]
   [ 0 51]]
  ```

Model Logistic Regression berhasil mengklasifikasikan sebagian besar data uji dengan sangat baik. Hanya terjadi 1 kesalahan klasifikasi, yaitu 1 instance kelas 0 yang diprediksi sebagai kelas 1. Performanya sangat stabil pada kedua kelas dengan F1-score yang hampir sempurna (0.99).

#### Random Forest

* **Akurasi Test:** 91.09%
* **Classification Report:**

  * Kelas 0: Precision = 0.94, Recall = 0.88, F1-Score = 0.91
  * Kelas 1: Precision = 0.89, Recall = 0.94, F1-Score = 0.91
* **Confusion Matrix:**

  ```
  [[44  6]
   [ 3 48]]
  ```

Model Random Forest memiliki performa yang masih baik, namun tidak sebaik Logistic Regression. Terdapat total 9 kesalahan klasifikasi, dengan precision dan recall yang cukup tinggi di kedua kelas, tetapi lebih rendah daripada model Logistic Regression.

---

### Kesimpulan Evaluasi

Berdasarkan hasil evaluasi:

* Logistic Regression menunjukkan **performansi terbaik** secara keseluruhan, dengan akurasi dan F1-score yang sangat tinggi.
* Random Forest memberikan hasil yang cukup baik namun mengalami lebih banyak kesalahan klasifikasi.
* Karena **akurasi, interpretabilitas, dan efisiensi**, maka **Logistic Regression dipilih sebagai model terbaik** untuk klasifikasi status depresi pada mahasiswa dalam proyek ini.

