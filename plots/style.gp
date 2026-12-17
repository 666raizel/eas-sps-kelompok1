# plots/style.gp — Shared publication-grade GNUplot styling for EAS SPS 2026/2027
# Usage: load 'plots/style.gp' at the top of each .gp script.

set encoding utf8
set datafile separator whitespace
set datafile missing "nan"

# Clean scientific borders & subtle grid
set border 3 back lc rgb "#333333" lw 1.0
set tics nomirror out scale 0.6 textcolor rgb "#222222"
set grid back lt 1 lc rgb "#DCE3EC" lw 0.6 dt 3

# Okabe-Ito / Tol colorblind-safe high-contrast palette
# 1: Deep Blue, 2: Vermilion/Red, 3: Teal/Green, 4: Amber/Orange, 5: Purple, 6: Slate/Gray, 7: Cyan, 8: Dark Charcoal
set style line 1 lc rgb "#0072B2" lw 1.6 pt 7 ps 0.55
set style line 2 lc rgb "#D55E00" lw 1.6 pt 5 ps 0.55
set style line 3 lc rgb "#009E73" lw 1.6 pt 9 ps 0.55
set style line 4 lc rgb "#E69F00" lw 1.6 pt 11 ps 0.55
set style line 5 lc rgb "#CC79A7" lw 1.6 pt 13 ps 0.55
set style line 6 lc rgb "#56B4E9" lw 1.5 pt 4 ps 0.50
set style line 7 lc rgb "#4C566A" lw 1.3 pt 6 ps 0.50
set style line 8 lc rgb "#111111" lw 1.8 pt 7 ps 0.45

# Dashed reference line styles
set style line 11 lc rgb "#0072B2" lw 1.5 dt 2
set style line 12 lc rgb "#D55E00" lw 1.5 dt 2
set style line 13 lc rgb "#009E73" lw 1.5 dt 2
set style line 14 lc rgb "#444444" lw 1.1 dt 2
set style line 15 lc rgb "#888888" lw 1.0 dt 3

set key opaque box lc rgb "#CCCCCC" lw 0.6 samplen 2.2 spacing 1.15
