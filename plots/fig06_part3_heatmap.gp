load 'plots/style.gp'
set terminal pdfcairo enhanced color font "Arial,9.5" size 7.4in, 3.2in rounded
set output 'report/figures/fig06_part3_heatmap.pdf'

# Viridis-like perceptually uniform palette (dark=low RMSE good, bright=high RMSE bad)
set palette defined (0 "#1B3B6F", 0.25 "#2171B5", 0.50 "#41AB5D", 0.75 "#FEC44F", 1 "#D94801")
set border 15 lw 0.8
unset grid

set multiplot layout 1,2 margins 0.08, 0.92, 0.18, 0.86 spacing 0.16, 0.05

# Panel (a): CO RMSE heatmap (ppm)
set title "(a) RMSE Uji CO (ppm) — Rerata 3 Seed" font "Arial-Bold,9.5"
set xlabel "Bobot Fisika {/Symbol l}"
set ylabel "Fraksi Label (Blok 200 s)"
set xrange [-0.5:4.5]
set yrange [-0.5:2.5]
set xtics ("0" 0, "10^{-3}" 1, "10^{-2}" 2, "10^{-1}" 3, "1" 4)
set ytics ("1,0" 0, "0,1" 1, "0,03" 2)
set cblabel "RMSE CO (ppm)" font "Arial,8.5"
set cbrange [48:135]
unset key

plot 'results/dat/part3_heatmap_co.dat' using 1:2:5 with image notitle, \
     '' using 1:2:(sprintf("%.1f", $5)) with labels font "Arial-Bold,8.5" tc rgb "#FFFFFF" notitle

# Panel (b): C2H4 RMSE heatmap (ppm)
set title "(b) RMSE Uji C_2H_4 (ppm) — Rerata 3 Seed" font "Arial-Bold,9.5"
set xlabel "Bobot Fisika {/Symbol l}"
set ylabel "Fraksi Label (Blok 200 s)"
set xrange [-0.5:4.5]
set yrange [-0.5:2.5]
set xtics ("0" 0, "10^{-3}" 1, "10^{-2}" 2, "10^{-1}" 3, "1" 4)
set ytics ("1,0" 0, "0,1" 1, "0,03" 2)
set cblabel "RMSE C_2H_4 (ppm)" font "Arial,8.5"
set cbrange [1.2:3.8]
unset key

plot 'results/dat/part3_heatmap_c2h4.dat' using 1:2:5 with image notitle, \
     '' using 1:2:(sprintf("%.2f", $5)) with labels font "Arial-Bold,8.5" tc rgb "#FFFFFF" notitle

unset multiplot
set output
