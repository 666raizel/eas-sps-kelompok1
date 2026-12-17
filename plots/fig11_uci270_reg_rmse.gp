# plots/fig11_uci270_reg_rmse.gp — Part 5: RelRMSE & ln(c) RMSE per batch (Data-only vs Physics Drift)
load 'plots/style.gp'

set terminal pdfcairo enhanced color font "Arial,9" size 6.9in,3.2in
set output 'report/figures/fig11_uci270_reg_rmse.pdf'

set style data histograms
set style histogram cluster gap 1.4
set style fill solid 0.85 border lc rgb "#333333"
set boxwidth 0.82

set multiplot layout 1,2 margins 0.09,0.97,0.17,0.88 spacing 0.11,0.08

# --- Panel A: Mean RelRMSE per batch ---
set title "(a) Rata-rata RelRMSE Lintas Gas (B3–B10)" font "Arial,9.5"
set xlabel "Batch uji (tanpa label)"
set ylabel "RelRMSE rata-rata"
set yrange [0:5.0]
set ytics 1.0
set key top left font "Arial,8"
set label 1 "Memburuk\n(0,69 -> 1,40)" at 6.0,2.25 center font "Arial,7.2" tc rgb "#B03A2E"
set label 2 "Membaik\n(1,50 -> 0,57)" at 7.0,2.95 center font "Arial,7.2" tc rgb "#0072B2"

plot 'results/dat/part5_drift_regression_rmse.dat' using 2:xtic(sprintf("B%d",$1)) lc rgb "#D55E00" title "Data-saja (rata-rata 1,67)", \
     ''                                            using 3                         lc rgb "#0072B2" title "Decoder fisika (rata-rata 1,04)"

unset label 1
unset label 2

# --- Panel B: Mean ln(c) RMSE per batch ---
set title "(b) Rata-rata RMSE ln(c) Lintas Gas (B3–B10)" font "Arial,9.5"
set xlabel "Batch uji (tanpa label)"
set ylabel "RMSE pada ln(c)"
set yrange [0:1.38]
set ytics 0.25
set key top left font "Arial,8"

plot 'results/dat/part5_drift_regression_rmse.dat' using 4:xtic(sprintf("B%d",$1)) lc rgb "#D55E00" title "Data-saja (rata-rata 0,78)", \
     ''                                            using 5                         lc rgb "#0072B2" title "Decoder fisika (rata-rata 0,70)"

unset multiplot
set output
