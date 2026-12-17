# Klasifikasi Kualitas Buah (good / bad)

Model machine learning untuk memprediksi kualitas buah dari 7 fitur: Size, Weight, Sweetness, Crunchiness, Juiciness, Ripeness, dan Acidity.

**Hasil utama:** SVM RBF dengan akurasi validasi **90,4%** (560 data yang tidak dipakai untuk melatih maupun memilih model), dibanding **50,3%** jika hanya menebak kelas mayoritas.

![Analisis error model SVM RBF](Images/analisis_error.png)

## Pertanyaan analisis

1. Seberapa akurat kualitas buah bisa diprediksi dari ketujuh fitur tersebut?
2. Model mana yang paling baik?
3. Di mana model paling sering salah, dan fitur mana yang paling diandalkan?

## Data

| File | Isi |
|---|---|
| `Data/train.csv` | 2.800 baris berlabel (1.407 good, 1.393 bad) |
| `Data/test.csv` | 1.200 baris tanpa label |
| `Data/sample_submission.csv` | contoh format pengumpulan |

Sampel baris yang diperiksa cocok dengan dataset publik [Apple Quality di Kaggle](https://www.kaggle.com/datasets/nelgiriyewithana/apple-quality). File di repository ini sudah terbagi menjadi train dan test.

Pemeriksaan data:
- Tidak ada missing value maupun duplikat fitur, dan tidak ada baris test yang identik dengan train.
- Uji KS (koreksi Bonferroni) dan adversarial validation (AUC 0,486) tidak menunjukkan pergeseran distribusi antara train dan test.
- `A_id` tidak berkorelasi dengan target (0,004) dan tidak dipakai sebagai fitur.

![Distribusi target dan fitur](Images/distribusi_fitur.png)

## Tahapan

1. Encoding label (bad = 0, good = 1).
2. Split 80/20 stratified (2.240 latih, 560 validasi, `random_state=42`).
3. EDA pada data latih: distribusi, perbandingan per kelas, korelasi, VIF, outlier.
4. Baseline: Dummy dan Logistic Regression (5-fold, diulang 3 kali).
5. Perbandingan 6 model, lalu tuning KNN, SVM RBF, dan XGBoost dengan nested cross-validation.
6. Analisis error, uji pada data validasi, latih ulang pada 2.800 data, prediksi data test.

Scaling (`StandardScaler`) berada di dalam `Pipeline`, sehingga hanya belajar dari data latih pada setiap fold.

## Temuan EDA

- Korelasi terkuat dengan kualitas: Juiciness (0,28), Ripeness (-0,27), Sweetness (0,26), Size (0,24). Semuanya tergolong lemah.
- Multikolinearitas rendah (VIF 1,16 - 1,50).

![Heatmap korelasi](Images/heatmap_korelasi.png)

## Perbandingan model

Cross-validation pada 2.240 data latih:

| Model | Akurasi | ROC AUC |
|---|---|---|
| KNN (k=15) | 89,1% | 0,958 |
| SVM RBF | 88,9% | 0,958 |
| Random Forest | 88,8% | 0,953 |
| XGBoost | 88,5% | 0,954 |
| Logistic Regression | 75,3% | 0,827 |
| Dummy | 50,3% | 0,500 |

Setelah tuning (nested cross-validation):

| Model | Akurasi |
|---|---|
| **SVM RBF (C=1, gamma=0,5)** | **91,5% ± 1,1** |
| KNN | 88,9% ± 2,3 |
| XGBoost | 88,2% ± 1,2 |

## Analisis error

Prediksi out-of-fold pada 2.240 data latih:

- 191 tebakan salah: 110 buah bad ditebak good, 81 buah good ditebak bad.
- Kesalahan terkumpul pada kasus yang paling ragu (24,1% salah), dibanding 0,7% pada kasus paling yakin.
- Permutation importance tertinggi: Ripeness, Size, Sweetness. Ini menunjukkan ketergantungan model, bukan hubungan sebab-akibat.

## Hasil akhir

- Akurasi validasi: **90,36%** (rentang 95%: 87,9% - 92,8%).
- Model akhir dilatih ulang pada 2.800 data dan memprediksi 1.200 data test (50,4% good).

## Keterbatasan

- Data test tidak berlabel, sehingga akurasi pada data test tidak diketahui.
- Nilai fitur sudah dalam bentuk terskala (ada Size dan Weight negatif), sehingga tidak bisa dibaca sebagai satuan asli.
- Angka XGBoost dapat sedikit berbeda antar versi library.

## Struktur folder

```
├── Data/                              data train, test, sample submission
├── Images/                            grafik untuk README
├── main.ipynb                         seluruh analisis
├── hasil_baseline.csv                 skor baseline
├── submission_fruit_quality_svm.csv   prediksi data test
├── model_svm_final.joblib             model akhir (scikit-learn 1.7.2)
└── requirements.txt
```

## Cara menjalankan

```bash
pip install -r requirements.txt
jupyter notebook main.ipynb
```

Jalankan semua sel dari atas ke bawah. Path data bersifat relatif terhadap lokasi notebook, jadi `main.ipynb` harus tetap sejajar dengan folder `Data/`.

## Tools

Python, pandas, scikit-learn, XGBoost, SciPy, Matplotlib, Seaborn.
