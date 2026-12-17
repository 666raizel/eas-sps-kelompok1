# Spesifikasi Proyek EAS Sistem Pengolahan Sinyal (Ganjil 2026/2027)

**Judul**: *Physics-Informed Neural Network (PINN) untuk Sinyal Larik Sensor Gas dengan PyTorch*  
**Sumber Spesifikasi**: `EAS_SPS_Ganjil_2026-2027_PINN.pdf` (Departemen Teknik Instrumentasi, Fakultas Vokasi, ITS; Dosen: Ahmad Radhy, S.Si., M.Si.) + Ketentuan Tambahan Week 15.

---

## 1. Aturan Wajib & Integritas Reproduksibilitas

1. **Lingkungan Eksekusi**:
   - OS: Windows (PowerShell).
   - Python >= 3.10 melalui virtual environment `.venv` (terisolasi dari Python sistem/aplikasi lain).
   - PyTorch >= 2.2 (CPU cukup).
   - GNUplot (`C:\Program Files\gnuplot\bin\gnuplot.exe`, v6.0.4) untuk **semua** grafik laporan (`.gp` -> `report/figures/*.pdf` / `*.eps`). **Dilarang memakai Matplotlib untuk figur laporan.**
   - LaTeX (`pdflatex`/`xelatex`) untuk kompilasi laporan standar (`report/main.tex` + `report/references.bib`).
2. **Implementasi Mandiri Materi 1–3 (`src/dsp_core.py`)**:
   - Semua algoritma SPS inti WAJIB ditulis sendiri (berbasis NumPy dasar):
     - Filter FIR lolos-rendah metode jendela (*window method*).
     - Desimasi dua tahap anti-aliasing (`100 -> 10 -> 1 Hz`, dan `25 -> 5 Hz` untuk UCI 308).
     - Penghalusan dan turunan Savitzky–Golay (Savitzky & Golay 1964).
     - DFT & estimasi spektrum Welch PSD (dengan jendela, overlap, detrending).
     - Perancangan filter Butterworth orde 3 (LP & HP) + penyaringan fasa nol `filtfilt` (inisialisasi keadaan Gustafsson 1996).
     - Korelasi silang (*cross-correlation*) untuk penaksiran waktu tunda (*lag*).
   - `scipy.signal` **HANYA** boleh digunakan untuk verifikasi galat (galat maksimum / RMSE antara implementasi sendiri vs SciPy), dan hasil perbandingannya WAJIB dilaporkan di JSON dan laporan.
3. **Kompatibilitas Kit Starter (Tanda Tangan & Nama Wajib Dipertahankan)**:
   - `eas_data.py`: pembaca 3 dataset (`load_uci322`, `load_uci308`, `load_uci270`), interpolasi ke grid seragam (`interpolate_uniform`), dan pembangun cache 1 Hz (`cache_322`), menghormati variabel lingkungan `EAS_DATA` (default `./data`).
   - `eas_physics.py`: `chamber_response`, `MOXArray` (dengan metode `simulate` dan `residual`), serta `EMA` (filter IIR orde satu & turunan $\tau(\alpha)$).
   - `eas_pinn.py`: antarmuka CLI `--part 2`, `--part 3`, `--part 4`, serta fungsi `part3`.
4. **Anti-Kebocoran Data & Reproduksibilitas**:
   - `SEED = 2026` untuk eksperimen tunggal; `SEEDS = [2026, 2027, 2028]` untuk grid Bagian 3 (laporkan rerata $\pm$ simpangan baku).
   - **UCI 322**:
     - Tangani secara eksplisit **kanal 2 yang rusak** pada berkas `ethylene_CO.txt`.
     - Buang fase pemanasan awal $t < 1200\,\text{s}$ untuk pelatihan.
     - Rentang latih: $[1200, 24000)\,\text{s}$, dengan **20% terakhir** ($[19440, 24000)\,\text{s}$) sebagai data **validasi** (untuk pemilihan $\lambda$ / hyperparameter dan *early stopping*).
     - Rentang uji: $[24000, \text{akhir}]\,\text{s}$. **Label uji dilarang keras dipakai untuk pelatihan, pemilihan $\lambda$, maupun *early stopping*.**
   - Seluruh angka pada berkas JSON, berkas `.dat`/`.csv`, tabel, dan grafik WAJIB berasal murni dari eksekusi kode nyata (tanpa *hardcode* atau angka fiktif).
5. **Pengelolaan Repositori (`.gitignore`)**:
   - Data mentah (`data/uci322/`, `data/uci308/`, `data/uci270/`), arsip (`.zip`, `.gz`), cache biner (`data/cache/`, `*.npz`, `*.npy`, `*.pt`), dan `.venv/` WAJIB diabaikan oleh `.gitignore`.

---

## 2. Struktur Direktori Proyek

```text
eas-sps/
├── .gitignore
├── requirements.txt
├── SPEC.md
├── README.md
├── eas_data.py                 # Kit starter: pembaca 3 dataset, interpolasi seragam, cache_322
├── eas_physics.py              # Kit starter: chamber_response, MOXArray (simulate, residual), EMA
├── eas_pinn.py                 # Kit starter: CLI --part 2, --part 3, --part 4, fungsi part3
├── data/
│   ├── uci322/                 # ethylene_CO.txt, ethylene_methane.txt (sudah diekstrak, gitignored)
│   ├── uci308/                 # rawdata.csv.gz, features.csv (sudah diekstrak, gitignored)
│   ├── uci270/                 # batch1.dat .. batch10.dat (sudah diekstrak, gitignored)
│   └── cache/                  # cache 1 Hz UCI 322 (gitignored)
├── src/
│   ├── dsp_core.py             # Implementasi mandiri Materi 1-3 + fungsi verifikasi vs SciPy
│   ├── part1_analysis.py       # Skrip Bagian 1.1-1.6 -> results/part1_metrics.json + results/dat/
│   └── part5_drift.py          # Skrip UCI 270 (Sec 3.3 + Bonus B.1-B.3) -> results/part5_drift_results.json + results/dat/
├── results/
│   ├── part1_metrics.json      # Hasil Bagian 1 (verifikasi Tabel 1, galat DSP vs SciPy, spektrum, tau/lag, UCI 308)
│   ├── part2_metrics.json      # Hasil Bagian 2 (sesuai Lampiran A)
│   ├── part3_results.json      # Hasil Bagian 3 (sesuai Lampiran A)
│   ├── part4_results.json      # Hasil Bagian 4 (sesuai Lampiran A)
│   ├── part5_drift_results.json# Hasil Bonus UCI 270 (metadata, SVM drift, PCA, EMA, decoder fisika)
│   └── dat/                    # Data numerik (.dat/.csv) murni dari Python untuk dirender GNUplot
├── plots/
│   └── *.gp                    # Skrip GNUplot untuk seluruh figur laporan -> report/figures/
└── report/
    ├── main.tex                # Laporan LaTeX standar + deklarasi AI 1 paragraf
    ├── references.bib          # Sitasi wajib ([1]-[8] + DOI UCI 322, 308, 270)
    └── figures/                # Keluaran figur .pdf / .eps hasil GNUplot
```

---

## 3. Ringkasan Tiga Dataset UCI (Tabel 1 & Temuan Kualitas Data)

| Aspek | UCI 322 – Dynamic Gas Mixtures | UCI 308 – Flow Modulation | UCI 270 – Drift (Concentrations) |
|---|---|---|---|
| **DOI & Artikel** | `10.24432/C5WP4C`; Fonollosa et al. (2015) [3] | `10.24432/C5BG7G`; Ziyatdinov et al. (2015) [4] | `10.24432/C5MK6M`; Vergara et al. (2012) [5], Rodriguez-Lujan et al. (2014) [6] |
| **Sensor** | 16 MOX: TGS2602, 2600, 2610, 2620 (4 unit/tipe) | 16 MOX, 5 model Figaro TGS, 10 profil pemanas | 16 MOX (4 tipe $\times$ 4) |
| **Berkas Aktual** | `ethylene_CO.txt`, `ethylene_methane.txt` | `rawdata.csv.gz`, `features.csv` | `batch1.dat` .. `batch10.dat` (libsvm `class;conc`) |
| **Ukuran Acuan (Tabel 1)** | 4.208.261 (`ethylene_CO`) & 4.178.504 (`ethylene_methane`) baris | 58 pengukuran $\times$ 16 sensor $\times$ 7500 titik | 13.910 sampel $\times$ 128 fitur (8 fitur/sensor) |
| **Laju Cuplik** | 100 Hz, ~11,7 jam kontinu | 25 Hz, 300 s | Fitur ringkasan tunak & EMA |
| **Label** | Set point konsentrasi tiap 80–120 s (CO 0–600, CH4 0–300, C2H4 0–20 ppm) | 12 kelas campuran aseton/etanol (%vol) | 6 gas, konsentrasi (ppmv), 10 batch dalam 36 bulan |
| **Dipakai di** | Bagian 1 (1.1–1.5), Bagian 2 (P1), Bagian 3 (P2) | Bagian 1 (1.6), Bagian 4 (P3) | Seksi 3.3 & Bonus B.1–B.3 |

### Temuan Kualitas Data yang Wajib Diverifikasi & Ditangani
1. **UCI 322**:
   - **Kanal rusak**: Kanal 2 (berkas `ethylene_CO.txt`) bernilai $\le 0$ pada $\approx 19{,}8\%$ sampel dengan lonjakan hingga $\approx 2{,}8 \times 10^4$. Wajib dikeluarkan/ditangani secara eksplisit.
   - **Pemanasan awal**: Menit-menit awal memuat nilai negatif dan jenuh; data $t < 1200\,\text{s}$ tidak dipakai untuk pelatihan.
   - **Jitter cap waktu**: Terdapat $\approx 122.672$ selisih waktu bernilai $0\,\text{s}$ dan jumlah serupa bernilai $0{,}02\,\text{s}$ pada `ethylene_CO.txt`. Wajib diinterpolasi ke grid 100 Hz seragam sebelum filter dan DFT.
   - **Lebar pita sempit & interferensi**: $\approx 98{,}4\text{--}99{,}97\%$ daya sinyal di bawah $0{,}05\,\text{Hz}$, namun terdapat garis interferensi di sekitar $40\,\text{Hz}$ sehingga desimasi ke 1 Hz wajib didahului filter anti-aliasing.
   - **Satuan**: Pembacaan adalah konduktansi $S_i$; resistansi dalam $\text{k}\Omega$ dihitung sebagai $40000 / S_i$.
2. **UCI 308**:
   - Modulasi aliran ~5 kali/menit ($f_b \approx 0{,}075\,\text{Hz}$) beserta harmoniknya, paparan $\approx 3$ menit lalu udara ruangan (total 300 s pada 25 Hz = 7500 titik).
   - Penyaringan median untuk membuang *spike* + Butterworth orde 3 fasa nol (0,01 Hz LP; 0,07 Hz HP) untuk pemisahan komponen lambat/cepat dan rekonstruksi fitur `Alf`/`Ahf` 13 siklus dibandingkan dengan `features.csv`.
3. **UCI 270**:
   - Pemetaan kode kelas 1–6 cocok dengan tabel artikel Vergara et al. [5] jika: `1=etanol`, `2=etilena`, `3=amonia`, `4=asetaldehida`, `5=aseton`, `6=toluena` (tabel halaman UCI tertukar urutannya). Rentang konsentrasi di berkas berbeda dari halaman UCI (mis. toluena hingga 230 ppmv, beberapa gas hingga 2,5 ppmv). Wajib diverifikasi dan dilaporkan buktinya.

---

## 4. Model Fisika (Bagian 4 PDF)

1. **Chamber Pencampur (UCI 322, Pers. 2)**:
   $$\tau_c \frac{dc_{\text{ch}}}{dt} = c_{\text{in}}(t - t_d) - c_{\text{ch}}(t), \quad \tau_c = \frac{V}{Q} = \frac{60\,\text{ml}}{300\,\text{ml/min}} = 12\,\text{s}$$
   Diskretisasi ZOH eksak pada $T_s = 1\,\text{s}$:
   $$c[n] = a\,c[n-1] + (1 - a)\,c_{\text{in}}[n - n_d], \quad a = e^{-T_s/\tau_c}$$
2. **Sensor MOX Orde Satu dengan Kesetimbangan Hukum Pangkat (UCI 322, Pers. 3)**:
   Dengan $y_i = \ln G_i$:
   $$\tau_i(\pm)\frac{dy_i}{dt} = y_i^{\text{eq}}(c_X, c_E) - y_i, \quad y_i^{\text{eq}} = g_{0,i} + \beta_i \ln(1 + k_{X,i} c_X + k_{E,i} c_E)$$
   Konstanta waktu terpisah saat naik ($\tau_i^+$) dan turun ($\tau_i^-$). Integrasi Euler eksplisit $y[n+1] = y[n] + \frac{T_s}{\tau}(y^{\text{eq}}[n] - y[n])$ stabil bila $T_s < 2\tau$.
3. **Masukan Laten Bersama (UCI 308, Pers. 4)**:
   $$\tau_i \frac{dy_i}{dt} = K_i u(t) - y_i, \quad u(t) \ge 0, \quad H_i(j\omega) = \frac{Y_i}{U} = \frac{K_i}{1 + j\omega\tau_i}$$
   Kendala ambiguitas: $u = \text{softplus}(\cdot) \ge 0$, normalisasi skala $\max u = 1$ (atau $K_1 = 1$), dan batas bawah fisis $\tau_i \ge \tau_{\min}$.
4. **Fitur EMA sebagai Filter IIR & Drift Hukum Pangkat (UCI 270)**:
   $$e[k] = (1 - \alpha)e[k-1] + \alpha(r[k] - r[k-1]), \quad \tau(\alpha) = -\frac{T_s}{\ln(1 - \alpha)}$$
   Model kalibrasi tunak ber-drift: $\Delta R_s = a_s(b)\,c^{\beta_s} \iff \ln \Delta R_s = \alpha_s + \delta_s(b) + \beta_s \ln c$.

---

## 5. Rincian Tugas & Rencana Fase

- **Fase 0 — Audit, Lingkungan & `eas_data.py`**:
  - Audit isi `data/`, setup direktori, `.venv`, `requirements.txt`, `.gitignore`, cek GNUplot & LaTeX, tulis `SPEC.md`, implementasi `eas_data.py`, jalankan `python eas_data.py` untuk verifikasi Tabel 1 & temuan kualitas data.
- **Fase 1 — Bagian 1 (Prapemrosesan & Analisis Sinyal, 20%)**:
  - `src/dsp_core.py` + verifikasi galat vs SciPy.
  - 1.1 Interpolasi grid seragam 100 Hz (laporkan duplikat & terlewat).
  - 1.2 PSD Welch 100 Hz ($\ge 3$ kanal), frekuensi daya 99%, identifikasi garis interferensi ~40 Hz & dampak aliasing.
  - 1.3 FIR jendela anti-aliasing + desimasi dua tahap 100->10->1 Hz, respons magnitudo, bukti redaman di atas Nyquist baru, perbandingan galat maksimum vs `scipy.signal.decimate`, bangun cache 1 Hz via `eas_data.cache_322`.
  - 1.4 Turunan Savitzky–Golay vs beda hingga untuk 2 ukuran jendela.
  - 1.5 Deteksi perubahan set point, pencocokan orde satu bertunda pada transisi terisolasi ($\ge 75\,\text{s}$), tabel median $\tau^+, \tau^-$, tunda per sensor, tunda korelasi silang, bandingkan dengan $\tau_c = 12\,\text{s}$.
  - 1.6 UCI 308: taksir $f_b$ & harmonik via DFT, Butterworth orde 3 fasa nol (0,01 Hz LP; 0,07 Hz HP), rekonstruksi fitur `Alf`/`Ahf` 13 siklus untuk 1 sampel vs `features.csv`.
  - Keluaran: `results/part1_metrics.json` + `.dat` untuk figur GNUplot.
- **Fase 2 — Bagian 2 / P1 (Identifikasi Sistem Terdiferensiasi, 25%)**:
  - `eas_physics.py`: `chamber_response` & `MOXArray.simulate` (parameterisasi logaritmik $\tau = \tau_{\min} + e^\theta$).
  - Latih $\{g_0, k_X, k_E, \beta, \tau^+, \tau^-\}$ per sensor dengan *multiple shooting* (jendela acak $W$ s di $[1200, 24000)\,\text{s}$, 20% terakhir validasi).
  - Evaluasi $R^2$ latih & uji (*free run* reset tiap 1000 s di $[24000, \text{akhir}]\,\text{s}$), bandingkan $\tau$ dengan Bagian 1.5.
  - 3 Ablasi: (a) $\tau$ simetris vs asimetris, (b) dengan vs tanpa chamber, (c) dua nilai $W$.
  - Potongan uji 1000 s + analisis fisis sensor dengan $R^2$ uji rendah.
  - Keluaran: `results/part2_metrics.json` + `.dat`.
- **Fase 3 — Bagian 3 / P2 (Masalah Balik PINN, 30%)**:
  - `MOXArray.residual` (Pers. 5 dengan $\dot{y}_i$ Savitzky–Golay) dan `part3` di `eas_pinn.py`.
  - Sampling label dalam **blok 200 s berurutan** dari rentang latih (bukan titik acak).
  - Grid: fraksi label $\{1, 0.1, 0.03\} \times \lambda \in \{0, 10^{-3}, 10^{-2}, 10^{-1}, 1\} \times 3$ seed (`[2026, 2027, 2028]`).
  - 2 Baseline: (a) inversi fisika titik demi titik ($\min_{c \ge 0} \sum_i r_i^2$), (b) jaringan data-saja ($\lambda = 0$).
  - Metrik uji: RMSE (ppm), $R^2$, tunda efektif (korelasi silang) untuk CO & C2H4; nyatakan jelas apakah residual dievaluasi juga pada masukan uji tanpa label (*transductive* vs *inductive*).
  - Keluaran: `results/part3_results.json` + `.dat`.
- **Fase 4 — Bagian 4 / P3 (PINN Waktu-Kontinu UCI 308, 25%)**:
  - Anti-aliasing & desimasi ke 5 Hz + normalisasi per sensor.
  - `FourierNet` $t \mapsto [\hat{y}_1, \dots, \hat{y}_{16}, u]$, turunan eksak via `torch.autograd.grad` pada titik kolokasi acak setiap iterasi.
  - Penanganan ambiguitas ($u = \text{softplus}(\cdot)$, $\max u = 1$ atau $K_1 = 1$, $\tau_i \ge \tau_{\min}$ + analisis pengaruh $\tau_{\min}$).
  - Validasi frekuensi DFT komponen HP: $|Y_i(f_b)| / (K_i |U(f_b)|)$ vs $1/\sqrt{1 + (2\pi f_b \tau_i)^2}$, penjelasan kepekaan fasa untuk $2\pi f_b \tau \gg 1$.
  - Ulangi untuk $\ge 3$ sampel beda kelas, hitung koefisien variasi (CV) $\tau_i$ antar-sampel.
  - Keluaran: `results/part4_results.json` + `.dat`.
- **Fase 5 — UCI 270 (Seksi 3.3 + Bonus Drift B.1–B.3, +10)**:
  - Verifikasi metadata kode kelas 1–6 dan rentang konsentrasi vs Vergara et al. [5].
  - Reproduksi Gambar 5: kurva akurasi SVM 6 gas lintas batch (latih batch 1 vs batch 1–2), pergeseran hukum pangkat $\Delta R$ sensor 1 vs konsentrasi etanol antar-batch, proyeksi PCA $\log \Delta R$.
  - B.1: Turunan $\tau(\alpha)$ untuk $\alpha \in \{0.001, 0.01, 0.1\}$ dan identifikasi EMA terdekat ke nilai tunak.
  - B.2: Regresi $\ln c$ per gas dengan decoder fisika $\ln \Delta R_s = \alpha_s + \delta_s(b) + \beta_s \ln \hat{c}$, offset drift halus $\delta_s(b)$ (batch 1 acuan), latih dengan label batch 1–2 saja (batch 3–10 fitur saja).
  - B.3: Perbandingan RMSE relatif per batch vs regresi data-saja + analisis kegagalan ambiguitas drift vs konsentrasi.
  - Keluaran: `results/part5_drift_results.json` + `.dat`.
- **Fase 6 — Visualisasi GNUplot, Laporan LaTeX & README**:
  - Skrip `.gp` untuk semua figur wajib (Section 7 + UCI 270) -> `report/figures/*.pdf` (dan/atau `.eps`).
  - Laporan `report/main.tex` + `report/references.bib` (struktur standar, deklarasi AI 1 paragraf, semua tabel & figur wajib).
  - Kompilasi PDF (jika LaTeX terpasang) + `README.md` berisi satu perintah reproduksi per bagian.

---

## 6. Skema JSON Wajib (Lampiran A)

- `results/part1_metrics.json`: ringkasan verifikasi Tabel 1, galat maksimum/RMSE `dsp_core` vs SciPy, bandwidth 99% & garis interferensi, redaman anti-aliasing, median $\tau^+ / \tau^- / \text{lag}$ per sensor, dan rekonstruksi fitur UCI 308 vs `features.csv`.
- `results/part2_metrics.json`:
  ```json
  {
    "channels": [...],
    "r2_train": [...],
    "r2_test": [...],
    "tau_up": [...],
    "tau_down": [...],
    "beta": [...],
    "ablation": {"symmetric": {...}, "no_chamber": {...}, "W": {...}}
  }
  ```
- `results/part3_results.json`:
  ```json
  {
    "<frac>_<lambda>": {
      "rmse_ppm": [CO, C2H4],
      "r2": [CO, C2H4],
      "lag_s": [CO, C2H4],
      "seeds": [2026, 2027, 2028]
    },
    "physics_only": {...}
  }
  ```
- `results/part4_results.json`:
  ```json
  {
    "<sample_label>": {
      "tau": [...16],
      "K": [...16],
      "fb": 0.075,
      "ratio_measured": [...],
      "ratio_theory": [...]
    }
  }
  ```
