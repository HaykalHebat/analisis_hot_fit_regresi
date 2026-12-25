# Analisis Keberhasilan Implementasi SIMRS Medxa (Model HOT-Fit & Regresi Berganda)

Repositori ini berisi skrip Python untuk pengolahan dan pembuktian data statistik pada penelitian tesis **"Analisis Keberhasilan Implementasi SIMRS Medxa Menggunakan Model HOT-Fit dan Regresi Berganda di RS Mohammad Hoesin"** dengan jumlah sampel `N = 67` responden.

## Struktur File

| File | Deskripsi |
| :--- | :--- |
| `data_responden.xlsx` | Dataset hasil kuesioner 36 item (skala Likert 1–5) dan skor total variabel `TOTAL H`, `TOTAL O`, `TOTAL T`, `TOTAL N` (`N = 67`). |
| `uji_instrumen_dan_deskriptif.py` | Uji Validitas (Pearson Product Moment), Uji Reliabilitas (Cronbach's Alpha), dan Statistik Deskriptif. |
| `uji_asumsi_klasik_lengkap.py` | Uji Asumsi Klasik: Normalitas (Kolmogorov-Smirnov), Multikolinearitas (Tolerance & VIF), Heteroskedastisitas (Uji Glejser), dan Linieritas (*Deviation from Linearity*). |
| `uji_regresi_submodel.py` | Regresi Linier Sederhana Sub-Model Internal (`H -> O` dan `T -> O`) beserta visualisasi grafik. |
| `uji_regresi_berganda.py` | Regresi Linier Berganda (`H + T -> O` dan Model Utama `H + O + T -> N`), evaluasi error `RMSE` & `MAE` (*Train/Test Split* 80:20), serta visualisasi grafik. |

## Kebutuhan Library

Pastikan Python 3.10+ sudah terpasang, lalu instal dependensi berikut:

```bash
pip install pandas numpy scipy statsmodels scikit-learn matplotlib openpyxl
```

## Cara Menjalankan

Jalankan masing-masing skrip dari dalam folder repositori:

```bash
python uji_instrumen_dan_deskriptif.py
python uji_asumsi_klasik_lengkap.py
python uji_regresi_submodel.py
python uji_regresi_berganda.py
```

## Ringkasan Hasil Utama

- **Uji Instrumen & Asumsi Klasik:** Seluruh 36 item kuesioner dinyatakan valid (`r_hitung > 0,2404`) serta model utama memenuhi asumsi normalitas, bebas multikolinearitas, bebas heteroskedastisitas, dan linier.
- **Sub-Model 1 (`H -> O`):** Tidak berpengaruh signifikan (`R² = 0,015`, `p = 0,323`).
- **Sub-Model 2 (`T -> O`):** Berpengaruh positif dan signifikan (`R² = 0,064`, `p = 0,0395`).
- **Model Utama (`H + O + T -> N`):** Berpengaruh signifikan secara simultan (`F = 4,288`, `p = 0,008`, `R² = 0,170`), dengan **Technology** sebagai satu-satunya faktor signifikan secara parsial (`t = 2,608`, `p = 0,011`).
- **Evaluasi Prediksi (`Train 80% / Test 20%`):** Data Latih `RMSE = 3,624` (`MAE = 2,800`), Data Uji `RMSE = 4,218` (`MAE = 3,365`).
