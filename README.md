# EAS Sistem Pengolahan Sinyal (2026/2027): PINN untuk Sinyal Larik Sensor Gas

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D2.2_(CPU)-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![PySide6](https://img.shields.io/badge/GUI-PySide6_%2B_PyQtGraph-41CD52?style=flat-square&logo=qt&logoColor=white)
![GNUplot](https://img.shields.io/badge/Plots-GNUplot_Vector_PDF-013880?style=flat-square)
![LaTeX](https://img.shields.io/badge/Report-LaTeX_(21_Pages)-008080?style=flat-square&logo=latex&logoColor=white)

Proyek Evaluasi Akhir Semester (EAS) mata kuliah **Sistem Pengolahan Sinyal** Kelas C, Program Studi Teknologi Rekayasa Instrumentasi, Departemen Teknik Instrumentasi, Fakultas Vokasi, Institut Teknologi Sepuluh Nopember (ITS), Surabaya (2026).

Repositori ini mengintegrasikan implementasi mandiri algoritma pengolahan sinyal digital (Materi 1-3) di [`src/dsp_core.py`](src/dsp_core.py) dengan pemodelan **Physics-Informed Neural Network (PINN)** berbasis PyTorch pada tiga dataset publik larik sensor gas oksida logam semikonduktor (MOX) dari UCI Machine Learning Repository, lengkap dengan 12 figur vektor GNUplot, laporan LaTeX, slide presentasi 16:9, serta aplikasi Desktop GUI interaktif.

---

## Anggota Kelompok & Pembagian Dataset

| Nama | NRP | Dataset UCI | Cakupan Utama |
| :--- | :---: | :--- | :--- |
| **Muhammad Mihrojul Huda** | `2042251068` | **UCI 322** (Dynamic Gas Mixtures) | Bagian 1.1-1.5 (grid 100 Hz, PSD Welch, desimasi 100->10->1 Hz, Savitzky-Golay, respons tangga), **P1** (identifikasi sistem), **P2** (masalah balik) |
| **Alvino Hildan T** | `2042251006` | **UCI 308** (Flow Modulation) | Bagian 1.6 (spektrum DFT napas, Butterworth orde 3 fasa nol `Alf`/`Ahf`), **P3** (PINN waktu-kontinu berbasis `torch.autograd.grad`) |
| **Rasya Firza Rais** | `2042251056` | **UCI 270** (Drift 36 Bulan) | Bagian 3.3 (verifikasi metadata 10 batch, kurva drift SVM/hukum pangkat/PCA), Bonus **B.1** (EMA IIR), **B.2-B.3** (decoder fisika offset drift halus & ambiguitas) |

---

## Ringkasan Hasil Utama

Seluruh angka di bawah ini diambil langsung dari 5 berkas keluaran JSON aktual di folder [`results/`](results/) (reproduksibel penuh dengan `SEED = 2026`, serta `[2026, 2027, 2028]` pada grid P2, di bawah protokol anti-kebocoran data uji yang ketat):

| Tahap / Dataset | Metrik Kunci | Hasil Aktual (JSON) | Sumber |
| :--- | :--- | :--- | :--- |
| **Bagian 1 (`dsp_core.py`)** | Verifikasi galat mandiri vs SciPy | Bobot FIR `3,47e-17`; SavGol `2,15e-15`; Welch rel `3,90e-15`; Butterworth `filtfilt` pad `1,91e-08` (Gustafsson `1,17e-05`); Median `0,00` | [`part1_metrics.json`](results/part1_metrics.json) |
| **Bagian 1.3 & 1.6** | Desimasi FIR & rekonstruksi UCI 308 | Stopband FIR 2 tahap **`-86,38 dB`** (`-114,56 dB` di 40 Hz); rekonstruksi fitur `Alf` `r = 0,995`, `Ahf` `r = 0,961` | [`part1_metrics.json`](results/part1_metrics.json) |
| **Bagian 2 / P1 (UCI 322)** | Identifikasi ODE (free-run 1000 s) | Median `R²` uji **`0,857`** (terbaik `ch1: 0,951`; median latih `0,908`); `τ_c = 12 s`, `t_d = 4 s`, 15 kanal sehat (`ch2` dibuang) | [`part2_metrics.json`](results/part2_metrics.json) |
| **Bagian 3 / P2 (UCI 322)** | Masalah balik (45 run + `physics_only`) | Perbaikan `C₂H₄` **`-19,5%`** (`3,26 -> 2,62 ppm`) pada `frac = 0,1` (`λ = 0,01`), pangkas lag 2-3x; label penuh `CO 52,6 ppm` (`R² = 0,876`) & `C₂H₄ 1,41 ppm` (`R² = 0,933`) vs `physics_only` (`128,2 / 4,78 ppm`) | [`part3_results.json`](results/part3_results.json) |
| **Bagian 4 / P3 (UCI 308)** | PINN waktu-kontinu (`autograd`) | Kecocokan `eth-1` **`R² = 0,9997`**, `f_b = 0,0745 Hz`, validasi frekuensi `r = 0,796`, stabilitas lintas 3 kelas median **`CV τ_i = 9,8%`** (Spearman `ρ = 0,929-0,985`) | [`part4_results.json`](results/part4_results.json) |
| **Bagian 5 / UCI 270** | Filter IIR EMA & decoder fisika drift | EMA `α = 0,001` (`τ = 9,995 s`, `r = 0,933`); rata-rata RelRMSE Batch 3-10 turun **`-37,9%`** (`1,672 -> 1,039`; Batch 10 turun **`-62,0%`**); korelasi ambiguitas `r = -0,509` | [`part5_uci270_results.json`](results/part5_uci270_results.json) |

### Artefak Utama Siap Baca
- **Laporan Akhir PDF (21 halaman, LaTeX + 12 figur GNUplot):** [`report/main.pdf`](report/main.pdf)
- **Direktori Figur Vektor GNUplot (`fig01` s.d. `fig12`):** [`report/figures/`](report/figures/)
- **Slide Presentasi 16:9 (14 slide + *speaker notes*):** [`presentation/EAS_SPS_PINN.pptx`](presentation/EAS_SPS_PINN.pptx)
- **Dashboard Interaktif Desktop (PySide6 + PyQtGraph):** [`gui/app.py`](gui/app.py)

| Identifikasi Sistem ODE P1 (UCI 322) | PINN Waktu-Kontinu P3 (UCI 308) |
| :---: | :---: |
| ![Simulasi ODE P1 vs Terukur](presentation/assets/fig05_part2_sim_vs_meas.png) | ![Masukan Laten u(t) dan Kecocokan Sensor P3](presentation/assets/fig08_part4_u_and_fit.png) |

---

## Struktur Direktori

```text
eas-sps-kelompok1/
├── eas_data.py                # Pembaca 3 dataset UCI, interpolasi grid seragam, cache 1 Hz
├── eas_physics.py             # chamber_response (ZOH), MOXArray (equilibrium/simulate/residual), EMA
├── eas_pinn.py                # CLI utama: --part 2 (P1), --part 3 (P2), --part 4 (P3), --part 5 (UCI 270)
├── src/
│   ├── dsp_core.py            # Implementasi mandiri Materi 1-3 (NumPy murni) + verifikasi vs SciPy
│   ├── part1_dsp.py           # Eksekusi lengkap Bagian 1.1-1.6 & pembuat cache 1 Hz UCI 322
│   └── part5_uci270.py        # Pipeline UCI 270 (metadata, reproduksi Gambar 5, B.1-B.3)
├── results/
│   ├── part1_metrics.json     # Metrik Bagian 1 + tabel galat verifikasi vs SciPy
│   ├── part2_metrics.json     # Metrik P1 (Lampiran A) + 3 ablasi + parameter sensor beku
│   ├── part3_results.json     # Grid 45 run P2 (Lampiran A) + baseline physics_only
│   ├── part4_results.json     # Hasil P3 3 kelas (Lampiran A) + CV + uji sensitivitas tau_min
│   ├── part5_uci270_results.json  # Hasil lengkap UCI 270 (metadata, B.1-B.3, ambiguitas)
│   └── dat/                   # 32 berkas numerik .dat masukan langsung skrip GNUplot
├── plots/
│   ├── style.gp               # Gaya grafik bersama (palet warna ilmiah, grid, border)
│   ├── fig01_*.gp ... fig12_*.gp  # 12 skrip GNUplot vektor (tanpa Matplotlib)
│   └── render_all.ps1         # Runner PowerShell untuk merender seluruh 12 figur PDF
├── report/
│   ├── main.tex               # Sumber laporan LaTeX (sampul formal ITS, satu kolom)
│   ├── main.pdf               # Laporan akhir terkompilasi penuh (21 halaman)
│   ├── references.bib         # 8 referensi pustaka inti + 3 sitasi DOI dataset UCI
│   └── figures/               # 12 figur vektor .pdf hasil GNUplot + logo_its.png
├── gui/
│   └── app.py                 # Dashboard Desktop interaktif 5 tab (PySide6 + PyQtGraph, live ODE/DSP)
├── presentation/
│   ├── build_ppt.py           # Generator slide PowerPoint 16:9 dari JSON & aset 300 DPI GNUplot
│   ├── EAS_SPS_PINN.pptx      # Dek presentasi 14 slide (12 utama 10 menit + 2 cadangan Q&A)
│   └── assets/                # 12 gambar PNG 300 DPI hasil konversi figur PDF GNUplot
├── data/                      # (Diabaikan .gitignore) Letakkan ekstraksi 3 dataset UCI di sini
│   ├── uci322/                # ethylene_CO.txt, ethylene_methane.txt
│   ├── uci308/                # rawdata.csv.gz, features.csv
│   ├── uci270/                # batch1.dat ... batch10.dat
│   └── cache/                 # Cache 1 Hz ter-generate: uci322_ethylene_CO_1hz.npz
├── requirements.txt
├── SPEC.md
└── .gitignore
```

---

## Panduan Reproduksi Lengkap

### 1. Penempatan 3 Dataset UCI (Tidak Di-push ke GitHub)

Berkas data mentah (~1,28 GB), arsip `.zip`/`.gz`, dan `data/cache/` dikecualikan melalui `.gitignore`. Unduh ketiga dataset secara manual dari UCI Machine Learning Repository lalu ekstrak sesuai struktur berikut:

1. **UCI 322** ([DOI: 10.24432/C5WP4C](https://doi.org/10.24432/C5WP4C)): ekstrak `ethylene_CO.txt` dan `ethylene_methane.txt` ke `data/uci322/`.
2. **UCI 308** ([DOI: 10.24432/C5BG7G](https://doi.org/10.24432/C5BG7G)): ekstrak `rawdata.csv.gz` dan `features.csv` ke `data/uci308/`.
3. **UCI 270** ([DOI: 10.24432/C5MK6M](https://doi.org/10.24432/C5MK6M)): ekstrak `batch1.dat` s.d. `batch10.dat` ke `data/uci270/`.

*(Secara default kode membaca direktori `./data`; lokasi kustom dapat diatur melalui variabel lingkungan `EAS_DATA`.)*

### 2. Setup Lingkungan (Windows PowerShell)

Prasyarat: Python >= 3.10 (disarankan 3.11), PyTorch >= 2.2 (CPU cukup), GNUplot >= 5.4, dan distribusi LaTeX (`pdflatex` + `bibtex`, mis. TinyTeX / MiKTeX / TeX Live).

```powershell
git clone https://github.com/666raizel/eas-sps-kelompok1.git
Set-Location eas-sps-kelompok1
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Eksekusi Satu Perintah per Tahap

```powershell
# Tahap 0: Audit ketiga dataset UCI & verifikasi Tabel 1
.\.venv\Scripts\python.exe eas_data.py

# Bagian 1 (1.1-1.6): DSP mandiri, verifikasi galat vs SciPy, cache 1 Hz UCI 322 -> results/part1_metrics.json
.\.venv\Scripts\python.exe src\part1_dsp.py

# Bagian 2 (P1): Identifikasi sistem ODE terdiferensiasi + 3 ablasi -> results/part2_metrics.json
.\.venv\Scripts\python.exe eas_pinn.py --part 2

# Bagian 3 (P2): Masalah balik (45 run grid + baseline physics_only) -> results/part3_results.json
.\.venv\Scripts\python.exe eas_pinn.py --part 3

# Bagian 4 (P3): PINN waktu-kontinu UCI 308 (autograd, 3 kelas, uji tau_min) -> results/part4_results.json
.\.venv\Scripts\python.exe eas_pinn.py --part 4

# Bagian 5 (UCI 270): Metadata, Gambar 5, filter IIR EMA (B.1), decoder fisika drift (B.2-B.3)
.\.venv\Scripts\python.exe eas_pinn.py --part 5

# Visualisasi: Render seluruh 12 figur vektor PDF memakai GNUplot -> report/figures/
powershell -ExecutionPolicy Bypass -File plots\render_all.ps1

# Presentasi: Bangun ulang dek PowerPoint 16:9 dari JSON & aset 300 DPI GNUplot
.\.venv\Scripts\python.exe presentation\build_ppt.py

# Dashboard Interaktif: Jalankan aplikasi Desktop GUI 5 tab (PySide6 + PyQtGraph)
.\.venv\Scripts\python.exe gui\app.py
```

### 4. Kompilasi Laporan LaTeX (`report/main.tex` -> `report/main.pdf`)

```powershell
Push-Location report
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
Pop-Location
```

*(Alternatif: unggah seluruh isi direktori `report/` ke Overleaf lalu kompilasi dengan **pdfLaTeX**.)*

---

## Daftar Pustaka Dataset & Lisensi

1. **Fonollosa, J. (2015).** *Gas sensor array under dynamic gas mixtures.* UCI Machine Learning Repository. DOI: [`10.24432/C5WP4C`](https://doi.org/10.24432/C5WP4C).
2. **Ziyatdinov, A., Fonollosa, J., Fernandez, L., Gutierrez-Galvez, A., Marco, S., & Perera, A. (2015).** *Gas sensor array under flow modulation.* UCI Machine Learning Repository. DOI: [`10.24432/C5BG7G`](https://doi.org/10.24432/C5BG7G).
3. **Vergara, A., & Rodriguez-Lujan, I. (2013).** *Gas sensor array drift dataset at different concentrations.* UCI Machine Learning Repository. DOI: [`10.24432/C5MK6M`](https://doi.org/10.24432/C5MK6M).

Daftar pustaka lengkap (termasuk Raissi dkk. 2019, Karniadakis dkk. 2021, Savitzky & Golay 1964, dan Gustafsson 1996) tersedia di [`report/references.bib`](report/references.bib).

**Catatan Akademik:** Kode sumber, skrip GNUplot, laporan, dan dashboard pada repositori ini disusun untuk keperluan pendidikan dan keterbukaan ilmiah pada mata kuliah Sistem Pengolahan Sinyal ITS. Seluruh hak cipta dataset mentah tetap mengikuti ketentuan lisensi masing-masing pemilik di UCI Machine Learning Repository.
