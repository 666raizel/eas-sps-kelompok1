load 'plots/style.gp'
set terminal pdfcairo enhanced color font "Arial,9.5" size 7.4in, 3.2in rounded
set output 'report/figures/fig03_step_response.pdf'

set multiplot layout 1,2 margins 0.08, 0.97, 0.16, 0.88 spacing 0.10, 0.05

# Panel (a): Rising transition (ch4)
set title "(a) Transisi Naik ch4 ({/Symbol t}^+=15,1 s, t_d=15,5 s, R^2=0,9996)" font "Arial-Bold,9.5"
set xlabel "Waktu Relatif dari Perubahan Set Point (s)"
set ylabel "Log-Konduktansi y = ln(G)"
set xrange [0:110]
set key bottom right font "Arial,8.5"
set arrow 1 from 15.5, graph 0 to 15.5, graph 1 nohead ls 14
set label 1 "t_d" at 17.5, graph 0.15 left font "Arial,8.5" tc rgb "#444444"

plot 'results/dat/part1_step_rise_example.dat' using 1:2 with lines ls 1 lw 2.0 title "Terukur (1 Hz)", \
     '' using 1:3 with lines ls 12 lw 1.8 title "Model Orde-1 + Tunda"

unset arrow 1
unset label 1

# Panel (b): Falling transition (ch4)
set title "(b) Transisi Turun ch4 ({/Symbol t}^-=45,8 s, t_d=18,5 s, R^2=0,9998)" font "Arial-Bold,9.5"
set xlabel "Waktu Relatif dari Perubahan Set Point (s)"
set ylabel "Log-Konduktansi y = ln(G)"
set xrange [0:110]
set key top right font "Arial,8.5"
set arrow 1 from 18.5, graph 0 to 18.5, graph 1 nohead ls 14
set label 1 "t_d" at 20.5, graph 0.15 left font "Arial,8.5" tc rgb "#444444"

plot 'results/dat/part1_step_fall_example.dat' using 1:2 with lines ls 1 lw 2.0 title "Terukur (1 Hz)", \
     '' using 1:3 with lines ls 12 lw 1.8 title "Model Orde-1 + Tunda"

unset multiplot
set output
