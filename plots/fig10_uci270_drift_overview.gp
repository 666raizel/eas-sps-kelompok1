# plots/fig10_uci270_drift_overview.gp — Part 5: 3-panel reproduction of PDF Fig. 5 (UCI 270 drift)
load 'plots/style.gp'

set terminal pdfcairo enhanced color font "Arial,8.5" size 7.5in,2.75in
set output 'report/figures/fig10_uci270_drift_overview.pdf'

set multiplot layout 1,3 margins 0.07,0.98,0.18,0.86 spacing 0.09,0.08

# --- Panel A: SVM 6-gas drift curve ---
set title "(a) Akurasi SVM 6-Gas Lintas Batch" font "Arial,9"
set xlabel "Batch uji"
set ylabel "Akurasi klasifikasi (%)"
set xrange [1.6:10.4]
set yrange [0:105]
set xtics 2,1,10
set ytics 20
set key top right font "Arial,7.2" spacing 1.1

plot 'results/dat/part5_svm_drift.dat' using 1:2 with linespoints ls 1 pt 7 ps 0.65 title "Latih B1 saja", \
     ''                                using 1:3 with linespoints ls 2 pt 5 ps 0.65 title "Latih B1–B2"

# --- Panel B: Ethanol Sensor 1 power-law shift (log-log) ---
set title "(b) Hukum Pangkat Etanol (Sensor 1)" font "Arial,9"
set xlabel "Konsentrasi Etanol (ppmv)"
set ylabel "{/Symbol D}R Sensor 1 (satuan baku)"
set xtics autofreq
set ytics autofreq
set logscale xy
set xrange [8:700]
set yrange [3000:500000]
set xtics (10, 50, 100, 300, 600)
set ytics (1e4, 1e5)
set format y "10^{%L}"
set key bottom right font "Arial,7.2" spacing 1.05

plot 'results/dat/part5_powerlaw_ethanol.dat' using ($1==1  && $3>0 ? $2 : 1/0):3 with points ls 1 pt 7 ps 0.35 title "Batch 1", \
     ''                                       using ($1==3  && $3>0 ? $2 : 1/0):3 with points ls 3 pt 9 ps 0.35 title "Batch 3", \
     ''                                       using ($1==6  && $3>0 ? $2 : 1/0):3 with points ls 4 pt 5 ps 0.35 title "Batch 6", \
     ''                                       using ($1==10 && $3>0 ? $2 : 1/0):3 with points ls 2 pt 4 ps 0.35 title "Batch 10"

unset logscale xy
set xtics autofreq
set ytics autofreq
set format y "%g"

# --- Panel C: Ethanol PCA of log(dR) ---
set title "(c) PCA log({/Symbol D}R) 16 Sensor — Etanol" font "Arial,9"
set xlabel "PC1 (96,0% variansi)"
set ylabel "PC2 (2,9% variansi)"
set xrange [-11:7]
set yrange [-3.5:3.5]
set ytics 1.5
set key bottom right font "Arial,7.2" spacing 1.05

plot 'results/dat/part5_pca_ethanol.dat' using ($1==1  ? $3 : 1/0):4 with points ls 1 pt 7 ps 0.35 title "Batch 1", \
     ''                                  using ($1==3  ? $3 : 1/0):4 with points ls 3 pt 9 ps 0.35 title "Batch 3", \
     ''                                  using ($1==6  ? $3 : 1/0):4 with points ls 4 pt 5 ps 0.35 title "Batch 6", \
     ''                                  using ($1==10 ? $3 : 1/0):4 with points ls 2 pt 4 ps 0.35 title "Batch 10"

unset multiplot
set output
