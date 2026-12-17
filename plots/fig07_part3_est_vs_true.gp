# plots/fig07_part3_est_vs_true.gp — Part 3: 1200 s test concentration estimate vs true
load 'plots/style.gp'

set terminal pdfcairo enhanced color font "Arial,9" size 6.6in,4.6in
set output 'report/figures/fig07_part3_est_vs_true.pdf'

set multiplot layout 2,1 margins 0.11,0.97,0.10,0.94 spacing 0.08,0.11

# --- Panel A: CO ---
set title "(a) Estimasi Konsentrasi CO pada Segmen Uji 1200 s (t = 31000–32200 s)" font "Arial,10"
unset xlabel
set ylabel "Konsentrasi CO (ppm)"
set xrange [0:1200]
set yrange [0:600]
set xtics 200
set key top left font "Arial,8" maxrows 4 width -1

plot 'results/dat/part3_test_1200s.dat' using 1:2  with lines lc rgb "#111111" lw 2.0 title "Target c_{ch} (sebenarnya)", \
     ''                                 using 1:4  with lines lc rgb "#D55E00" lw 1.3 dt 2 title "Data-saja (f=0.03, {/Symbol l}=0)", \
     ''                                 using 1:6  with lines lc rgb "#0072B2" lw 1.4 title "PINN (f=0.03, {/Symbol l}=0.01)", \
     ''                                 using 1:14 with lines lc rgb "#7A828C" lw 0.9 dt 3 title "Inversi fisika saja"

# --- Panel B: C2H4 ---
set title "(b) Estimasi Konsentrasi C_{2}H_{4} pada Segmen Uji 1200 s (t = 31000–32200 s)" font "Arial,10"
set xlabel "Waktu relatif dalam segmen uji (s)"
set ylabel "Konsentrasi C_{2}H_{4} (ppm)"
set xrange [0:1200]
set yrange [0:26]
set xtics 200
set key top left font "Arial,8" maxrows 4 width -1
set label 1 "puncak fisika > 60 ppm" at 598,24.2 left font "Arial,7.5" tc rgb "#555555"

plot 'results/dat/part3_test_1200s.dat' using 1:3  with lines lc rgb "#111111" lw 2.0 title "Target c_{ch} (sebenarnya)", \
     ''                                 using 1:5  with lines lc rgb "#D55E00" lw 1.3 dt 2 title "Data-saja (f=0.03, {/Symbol l}=0)", \
     ''                                 using 1:7  with lines lc rgb "#0072B2" lw 1.4 title "PINN (f=0.03, {/Symbol l}=0.01)", \
     ''                                 using 1:15 with lines lc rgb "#7A828C" lw 0.9 dt 3 title "Inversi fisika saja"

unset label 1
unset multiplot
set output
