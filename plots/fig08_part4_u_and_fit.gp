# plots/fig08_part4_u_and_fit.gp — Part 4: Latent breath input u(t) & sensor fit (eth-1)
load 'plots/style.gp'

set terminal pdfcairo enhanced color font "Arial,9" size 6.6in,4.7in
set output 'report/figures/fig08_part4_u_and_fit.pdf'

set multiplot layout 2,1 margins 0.11,0.97,0.10,0.94 spacing 0.08,0.11

# --- Panel A: Latent input u(t) ---
set title "(a) Masukan Laten u(t) Hasil Estimasi PINN Waktu-Kontinu (UCI 308: eth-1)" font "Arial,10"
unset xlabel
set ylabel "u(t) ternormalisasi"
set xrange [0:300]
set yrange [-0.04:1.24]
set xtics 50
set ytics 0.2
set object 1 rect from 40,-0.04 to 170,1.24 fc rgb "#EBF5FB" fs solid 0.65 noborder behind
set label 1 "Jendela paparan [40, 170] s (f_{b} = 0,0745 Hz)" at 105,1.13 center font "Arial,8" tc rgb "#005587"
set key top right font "Arial,8"

plot 'results/dat/part4_eth1_fit_and_u.dat' using 1:2 with lines ls 1 lw 1.5 title "u(t) estimasi PINN (max u = 1)"

unset object 1
unset label 1

# --- Panel B: 4 representative sensors (measured vs PINN prediction) ---
set title "(b) Kecocokan Sinyal Terukur vs Prediksi PINN (R^{2} rata-rata 16 sensor = 0,9997)" font "Arial,10"
set xlabel "Waktu (s)"
set ylabel "Respons sensor ternormalisasi y_{i}(t)"
set xrange [0:300]
set yrange [-0.05:1.30]
set xtics 50
set ytics 0.2
set key top right font "Arial,7.5" spacing 1.05 maxrows 4

plot 'results/dat/part4_eth1_fit_and_u.dat' using 1:3  with lines lc rgb "#8ECAE6" lw 2.6 title "S7 terukur ({/Symbol t}=3,75 s)", \
     ''                                     using 1:4  with lines lc rgb "#0072B2" lw 1.1 dt 2 title "S7 PINN", \
     ''                                     using 1:5  with lines lc rgb "#F4A261" lw 2.6 title "S4 terukur ({/Symbol t}=23,2 s)", \
     ''                                     using 1:6  with lines lc rgb "#D55E00" lw 1.1 dt 2 title "S4 PINN", \
     ''                                     using 1:7  with lines lc rgb "#95D5B2" lw 2.6 title "S1 terukur ({/Symbol t}=34,8 s)", \
     ''                                     using 1:8  with lines lc rgb "#009E73" lw 1.1 dt 2 title "S1 PINN", \
     ''                                     using 1:9  with lines lc rgb "#D8B4D8" lw 2.6 title "S9 terukur ({/Symbol t}=53,8 s)", \
     ''                                     using 1:10 with lines lc rgb "#8E44AD" lw 1.1 dt 2 title "S9 PINN"

unset multiplot
set output
