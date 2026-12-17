# plots/fig12_uci270_ambiguity.gp — Part 5: Drift-concentration shift ambiguity diagnostic
load 'plots/style.gp'

set terminal pdfcairo enhanced color font "Arial,9" size 6.9in,3.25in
set output 'report/figures/fig12_uci270_ambiguity.pdf'

set multiplot layout 1,2 margins 0.09,0.97,0.16,0.88 spacing 0.12,0.08

# --- Panel A: Signed shift delta(mean ln c) vs physics bias ---
set title "(a) Pergeseran Rata-rata ln(c) vs Bias Prediksi" font "Arial,9.5"
set xlabel "Pergeseran aktual {/Symbol D}(rata-rata ln c_{b}) terhadap B1–B2"
set ylabel "Bias prediksi decoder fisika (ln c)"
set xrange [-2.6:1.0]
set yrange [-1.4:1.65]
set ytics 0.5
set arrow 1 from -2.6,0 to 1.0,0 nohead ls 14 back
set arrow 2 from 0,-1.4 to 0,1.65 nohead ls 14 back
set label 1 "r = -0,509" at 0.30,1.42 font "Arial,8.5" tc rgb "#222222"
set label 2 "Tol B9" at -1.14,1.40 font "Arial,7.2" tc rgb "#B03A2E"
set label 3 "Ety B8" at -2.28,1.42 font "Arial,7.2" tc rgb "#B03A2E"
set label 4 "Eth B8" at -2.14,1.23 font "Arial,7.2" tc rgb "#0072B2"
set label 5 "Ety B9" at -2.14,1.08 font "Arial,7.2" tc rgb "#B03A2E"
set label 6 "Eth B9" at -2.14,0.89 font "Arial,7.2" tc rgb "#B03A2E"
set key bottom left font "Arial,7.5" spacing 1.1

plot 'results/dat/part5_ambiguity_diag.dat' using ($9<=0 ? $3 : 1/0):6 with points ls 1 pt 7 ps 0.72 title "Membaik (RelRMSE turun)", \
     ''                                     using ($9>0  ? $3 : 1/0):6 with points ls 2 pt 9 ps 0.78 title "Memburuk (RelRMSE naik)"

unset arrow 1
unset arrow 2
unset label 1
unset label 2
unset label 3
unset label 4
unset label 5
unset label 6

# --- Panel B: Magnitude of shift vs magnitude of physics bias ---
set title "(b) Magnitudo Pergeseran Konsentrasi vs |Bias|" font "Arial,9.5"
set xlabel "|{/Symbol D}(rata-rata ln c_{b})| terhadap B1–B2"
set ylabel "|Bias prediksi decoder fisika| (ln c)"
set xrange [-0.05:2.55]
set yrange [-0.05:1.55]
set ytics 0.3
set label 1 "r = +0,578" at 1.75,0.22 font "Arial,8.5" tc rgb "#222222"
set label 2 "Tol B9" at 1.26,1.38 font "Arial,7.2" tc rgb "#B03A2E"
set label 3 "Ety B8–B9" at 1.88,1.34 font "Arial,7.2" tc rgb "#B03A2E"
set label 4 "Acd B4" at 0.25,1.15 font "Arial,7.2" tc rgb "#B03A2E"
set key top left font "Arial,7.5" spacing 1.1

plot 'results/dat/part5_ambiguity_diag.dat' using ($9<=0 ? abs($3) : 1/0):(abs($6)) with points ls 1 pt 7 ps 0.72 title "Membaik (26 pasangan)", \
     ''                                     using ($9>0  ? abs($3) : 1/0):(abs($6)) with points ls 2 pt 9 ps 0.78 title "Memburuk (19 pasangan)"

unset label 1
unset label 2
unset label 3
unset label 4
unset multiplot
set output
