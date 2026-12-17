load 'plots/style.gp'
set terminal pdfcairo enhanced color font "Arial,9.5" size 7.4in, 3.2in rounded
set output 'report/figures/fig02_fir_antialias.pdf'

set multiplot layout 1,2 margins 0.08, 0.97, 0.16, 0.88 spacing 0.10, 0.05

# Stage 1: 100 -> 10 Hz
set title "(a) Tahap 1: FIR Kaiser 161-tap (100 -> 10 Hz)" font "Arial-Bold,10"
set xlabel "Frekuensi (Hz)"
set ylabel "Magnitudo (dB)"
set xrange [0:50]
set yrange [-130:8]
set key top right font "Arial,8.5"

set arrow 1 from 5.0, -130 to 5.0, 8 nohead ls 14
set label 1 "Nyquist baru\n5,0 Hz" at 6.0, -18 left font "Arial,8" tc rgb "#333333"
set arrow 2 from 0, -86.38 to 50, -86.38 nohead ls 12
set label 2 "Redaman terburuk\n>=5 Hz: -86,4 dB" at 26.0, -72 left font "Arial,8" tc rgb "#D55E00"
set arrow 3 from 40.0, -96 to 40.0, -114.6 head size screen 0.010, 20 lc rgb "#009E73" lw 1.3
set label 3 "40 Hz (-114,6 dB)" at 39.5, -93 right font "Arial,8" tc rgb "#009E73"

plot 'results/dat/part1_fir_stage1_resp.dat' using 1:2 with lines ls 1 lw 1.5 title "|H_1(f)| (f_c=3,0 Hz)"

unset arrow 1
unset arrow 2
unset arrow 3
unset label 1
unset label 2
unset label 3

# Stage 2: 10 -> 1 Hz
set title "(b) Tahap 2: FIR Kaiser 161-tap (10 -> 1 Hz)" font "Arial-Bold,10"
set xlabel "Frekuensi (Hz)"
set ylabel "Magnitudo (dB)"
set xrange [0:5.0]
set yrange [-130:8]
set key top right font "Arial,8.5"

set arrow 1 from 0.5, -130 to 0.5, 8 nohead ls 14
set label 1 "Nyquist baru\n0,5 Hz" at 0.62, -18 left font "Arial,8" tc rgb "#333333"
set arrow 2 from 0, -86.38 to 5.0, -86.38 nohead ls 12
set label 2 "Redaman terburuk\n>=0,5 Hz: -86,4 dB" at 2.5, -72 left font "Arial,8" tc rgb "#D55E00"

plot 'results/dat/part1_fir_stage2_resp.dat' using 1:2 with lines ls 3 lw 1.5 title "|H_2(f)| (f_c=0,30 Hz)"

unset multiplot
set output
