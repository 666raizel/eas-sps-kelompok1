load 'plots/style.gp'
set terminal pdfcairo enhanced color font "Arial,9.5" size 7.4in, 3.2in rounded
set output 'report/figures/fig04_uci308_spectrum.pdf'

set multiplot layout 1,2 margins 0.08, 0.97, 0.16, 0.88 spacing 0.10, 0.05

# Panel (a): Time-domain decomposition (eth-1, sensor S4)
set title "(a) Dekomposisi Butterworth Orde 3 (eth-1, S4)" font "Arial-Bold,9.5"
set xlabel "Waktu (s)"
set ylabel "{/Symbol D}R / R_0"
set xrange [0:300]
set yrange [-0.25:2.25]
set key top right font "Arial,8.2"

plot 'results/dat/part1_uci308_timeseries.dat' using 1:3 with lines ls 6 lw 1.4 title "S4 mentah (median)", \
     '' using 1:5 with lines ls 1 lw 1.6 title "LP 0,01 Hz (fasa nol)", \
     '' using 1:($6*5.0) with lines ls 2 lw 1.1 title "HP 0,07 Hz ({/Symbol \264}5)"

# Panel (b): Normalized Hann DFT Spectrum (40-170 s)
set title "(b) Spektrum DFT Hann 40-170 s (Rerata 16 Sensor)" font "Arial-Bold,9.5"
set xlabel "Frekuensi (Hz)"
set ylabel "Magnitudo Ternormalisasi |X(f)|"
set logscale y
set format y "10^{%T}"
set xrange [0:0.60]
set yrange [1e-4:1.5]
set key top right font "Arial,8.2"

# Fundamental fb = 0.0748 Hz and harmonics 2*fb, 3*fb
set arrow 1 from 0.07477, 1e-4 to 0.07477, 0.45 nohead ls 12
set arrow 2 from 0.14801, 1e-4 to 0.14801, 0.15 nohead ls 12
set arrow 3 from 0.22278, 1e-4 to 0.22278, 0.06 nohead ls 12
set label 1 "f_b=0,075 Hz" at 0.082, 0.40 left font "Arial,8" tc rgb "#D55E00"
set label 2 "2f_b" at 0.153, 0.12 left font "Arial,8" tc rgb "#D55E00"
set label 3 "3f_b" at 0.228, 0.045 left font "Arial,8" tc rgb "#D55E00"

plot 'results/dat/part1_uci308_spectrum_zp.dat' using 1:2 with lines ls 6 lw 1.0 title "DTFT zero-pad", \
     'results/dat/part1_uci308_spectrum.dat' using 1:2 with lines ls 1 lw 1.6 title "DFT asli ({/Symbol D}f=0,0077 Hz)"

unset multiplot
set output
