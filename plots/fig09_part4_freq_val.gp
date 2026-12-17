# plots/fig09_part4_freq_val.gp — Part 4: Frequency-domain magnitude validation & phase insensitivity
load 'plots/style.gp'

set terminal pdfcairo enhanced color font "Arial,9" size 6.9in,3.2in
set output 'report/figures/fig09_part4_freq_val.pdf'

set multiplot layout 1,2 margins 0.09,0.92,0.16,0.88 spacing 0.14,0.08

# --- Panel A: Magnitude ratio measured vs theory ---
set title "(a) Validasi Magnitudo pada f_{b} (0,075 Hz)" font "Arial,9.5"
set xlabel "Konstanta waktu {/Symbol t}_{i} estimasi PINN (s)"
set ylabel "|Y_{i}(f_{b})| / (K_{i} |U(f_{b})|)"
set logscale x
set xrange [2.5:70]
set xtics (3, 5, 10, 20, 40, 60)
set yrange [0:0.75]
set ytics 0.15
set key top right font "Arial,7.5" spacing 1.1
set label 1 "S7" at 4.5,0.62 font "Arial,7.5" tc rgb "#333333"
set label 2 "S6" at 16.0,0.52 font "Arial,7.5" tc rgb "#333333"

plot 'results/dat/part4_freq_theory_curve.dat' using 1:2 with lines ls 8 lw 1.8 title "Teori 1/{/Symbol \326}(1+(2{/Symbol p}f_{b}{/Symbol t})^{2})", \
     'results/dat/part4_freq_validation.dat'   using 2:3 with points ls 1 ps 0.70 title "eth-1 (r=0,80)", \
     ''                                        using 5:6 with points ls 2 ps 0.70 title "ace-1 (r=0,77)", \
     ''                                        using 8:9 with points ls 3 ps 0.70 title "ace-0.1-eth-1 (r=0,83)"

unset label 1
unset label 2

# --- Panel B: Phase saturation & phase sensitivity |dphi/dtau| ---
set title "(b) Kejenuhan Fasa dan Kepekaan |d{/Symbol f}/d{/Symbol t}|" font "Arial,9.5"
set xlabel "Konstanta waktu {/Symbol t} (s)"
set ylabel "Fasa {/Symbol f}({/Symbol t}) (derajat)" tc rgb "#0072B2"
set y2label "|d{/Symbol f}/d{/Symbol t}| (derajat/s)" tc rgb "#D55E00"
set logscale x
set xrange [0.5:70]
set xtics (0.5, 1, 2, 5, 10, 20, 50)
set yrange [-95:0]
set y2range [0:28]
set ytics 15 nomirror tc rgb "#0072B2"
set y2tics 7 nomirror tc rgb "#D55E00"
set border 11 back lc rgb "#333333" lw 1.0
set object 1 rect from 12,-95 to 55,0 fc rgb "#FEF5E7" fs solid 0.75 noborder behind
set label 1 "15/16 sensor\n({/Symbol f} = -81,6°..-87,7°)" at 26,-35 center font "Arial,7.5" tc rgb "#8A4B08"
set key bottom left font "Arial,7.5" spacing 1.1

plot 'results/dat/part4_freq_theory_curve.dat' using 1:3 axes x1y1 with lines ls 1 lw 1.8 title "Fasa {/Symbol f}({/Symbol t})", \
     ''                                        using 1:4 axes x1y2 with lines ls 2 lw 1.6 dt 2 title "|d{/Symbol f}/d{/Symbol t}| (sumbu kanan)"

unset object 1
unset label 1
unset multiplot
set output
