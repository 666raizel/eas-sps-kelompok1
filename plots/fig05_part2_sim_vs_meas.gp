load 'plots/style.gp'
set terminal pdfcairo enhanced color font "Arial,9.5" size 7.4in, 4.8in rounded
set output 'report/figures/fig05_part2_sim_vs_meas.pdf'

set multiplot layout 2,2 margins 0.08, 0.97, 0.11, 0.91 spacing 0.09, 0.14

# Top-left: ch1 (best CO sensor, R2_test=0.951)
set title "(a) ch1 (Dominan CO) — R^2_{uji} = 0,951" font "Arial-Bold,9.5"
set xlabel ""
set ylabel "ln(G)"
set xrange [0:1000]
set yrange [6.8:8.6]
set key top left font "Arial,8"
plot 'results/dat/part2_test_1000s.dat' using 1:6 with lines ls 8 lw 1.5 title "Terukur", \
     '' using 1:7 with lines ls 2 lw 1.5 dt 2 title "Simulasi P1"

# Top-right: ch7 (best C2H4 sensor, R2_test=0.923)
set title "(b) ch7 (Dominan C_2H_4) — R^2_{uji} = 0,923" font "Arial-Bold,9.5"
set xlabel ""
set ylabel "ln(G)"
set xrange [0:1000]
set yrange [7.2:9.5]
set key top left font "Arial,8"
plot 'results/dat/part2_test_1000s.dat' using 1:4 with lines ls 8 lw 1.5 title "Terukur", \
     '' using 1:5 with lines ls 1 lw 1.5 dt 2 title "Simulasi P1"

# Bottom-left: ch13 (baseline drift dominant, R2_test=-0.125, debiased=0.881)
set title "(c) ch13 (Drift Baseline) — R^2_{uji} = -0,125 (debias: 0,881)" font "Arial-Bold,9.5"
set xlabel "Waktu Relatif dari t = 31000 s (s)"
set ylabel "ln(G)"
set xrange [0:1000]
set yrange [6.4:7.35]
set key top left font "Arial,8"
plot 'results/dat/part2_test_1000s.dat' using 1:8 with lines ls 8 lw 1.5 title "Terukur", \
     '' using 1:9 with lines ls 3 lw 1.5 dt 2 title "Simulasi P1 (bias -0,13)"

# Bottom-right: ch9 (severe intra-train drift & tau inflation, R2_test=-0.717)
set title "(d) ch9 (Drift Intra-Latih dan Inflasi {/Symbol t}) — R^2_{uji} = -0,717" font "Arial-Bold,9.5"
set xlabel "Waktu Relatif dari t = 31000 s (s)"
set ylabel "ln(G)"
set xrange [0:1000]
set yrange [6.4:7.8]
set key top left font "Arial,8"
plot 'results/dat/part2_test_1000s.dat' using 1:10 with lines ls 8 lw 1.5 title "Terukur", \
     '' using 1:11 with lines ls 5 lw 1.6 dt 2 title "Simulasi P1 ({/Symbol t} = 370/459 s)"

unset multiplot
set output
