load 'plots/style.gp'
set terminal pdfcairo enhanced color font "Arial,9.5" size 7.4in, 3.2in rounded
set output 'report/figures/fig01_psd_100hz.pdf'

set multiplot layout 1,2 margins 0.08, 0.97, 0.16, 0.88 spacing 0.10, 0.05

# Panel (a): Welch PSD 100 Hz (log-log)
set title "(a) PSD Welch Sinyal Mentah 100 Hz (UCI 322)" font "Arial-Bold,10"
set xlabel "Frekuensi (Hz)"
set ylabel "PSD (konduktansi^2 / Hz)"
set logscale xy
set format x "10^{%T}"
set format y "10^{%T}"
set xrange [0.005:55]
set yrange [0.5:2e8]
set key top right font "Arial,8.5"

# Reference lines: 0.5 Hz new Nyquist & 40 Hz interference line
set arrow 1 from 0.5, 0.5 to 0.5, 2e8 nohead ls 14
set label 1 "Nyquist 1 Hz\n(0,5 Hz)" at 0.56, 4e6 left font "Arial,8" tc rgb "#333333"
set arrow 2 from 40.0, 600 to 40.0, 35 head size screen 0.012, 20 lc rgb "#D55E00" lw 1.3
set label 2 "Interferensi\n40 Hz" at 36.0, 1800 right font "Arial,8" tc rgb "#D55E00"

plot 'results/dat/part1_psd_100hz.dat' using 1:3 with lines ls 1 lw 1.3 title "ch4 (f_{99%}=0,024 Hz)", \
     '' using 1:4 with lines ls 2 lw 1.2 title "ch5 (f_{99%}=0,037 Hz)", \
     '' using 1:5 with lines ls 3 lw 1.2 title "ch9 (lantai derau)"

unset logscale xy
unset arrow 1
unset arrow 2
unset label 1
unset label 2
set format x "%g"
set format y "%g"

# Panel (b): Sampling jitter histogram (first 2000 s)
set title "(b) Jitter Cap Waktu (2000 s Pertama)" font "Arial-Bold,10"
set xlabel "Selisih Cap Waktu {/Symbol D}t (s)"
set ylabel "Persentase Interval (%)"
set xrange [-0.006:0.026]
set yrange [0:105]
set xtics ("0,00" 0.00, "0,01" 0.01, "0,02" 0.02)
set boxwidth 0.0055
set style fill solid 0.78 border lc rgb "#004C77"
unset key

plot 'results/dat/part1_jitter_2000s.dat' using 1:3 with boxes lc rgb "#0072B2" notitle, \
     '' using 1:($3+4.5):(sprintf("%.0f", $2)) with labels font "Arial,8.5" tc rgb "#222222" notitle

unset multiplot
set output
