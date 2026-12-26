# A binary moment criterion for infinite extendibility of order-statistic product densities

Zenodo: [doi:10.5281/zenodo.24717964](https://doi.org/10.5281/zenodo.24717964) (all versions).

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem)

## Overview

This repository contains the LaTeX source, vector figures, compiled PDF, and reproducible verification code for *A binary moment criterion for infinite extendibility of order-statistic product densities*.

We characterize when a Lebesgue probability density of the ordered product form $f(x) = \prod_{k=1}^d g_k(x_{(k)})$ ($d \ge 2$, finite nonnegative measurable factors) is infinitely extendible, answering an open question of Mai (2020). Beyond vanishing almost everywhere outside $S^d$ where $S = \bigcap_k \{g_k > 0\}$, infinite extendibility holds if and only if two homogeneous binary Hankel matrices of the two-location product vector $b_n(x, y) = \prod_{k \le n} g_k(x) \prod_{k > n} g_k(y)$ are positive semidefinite for almost every $x < y$ in $S$. For positive $C^1$ factors on an interval, this reduces to a pointwise matrix condition on logarithmic-derivative gaps. An explicit dimension-four two-cell family separates adjacent-ratio monotonicity ($t \ge 25/2$) from extendibility ($t \ge 13$).

## Repository contents

- `main.tex` / [`main.pdf`](main.pdf): Manuscript source and compiled PDF.
- `figures/`: Clean vector PDF figures (`fig1_d4_hankel_vs_monotone_cone.pdf`, `fig2_smooth_log_derivative_cone.pdf`, `fig3_verification_and_gluing_summary.pdf`).
- `explore.py`: Exact symbolic and rational verification of binary moment cones, Hausdorff equivalence, boundary atoms, the $t = 25/2$ vs. $t = 13$ threshold, and finite-partition constructions (2,433 assertions).
- `audit_checks.py`: Separate exact-arithmetic implementation verifying global moment matrices and counterexample witnesses (552 exact assertions).
- `independent_audit.py`: Clean-room independent exact rational and 100-digit verification across 1,743 occupancy classes (74,253 labelled tuples) and smooth exponential families (8,441 assertions).
- `make_figures.py`: Runs all three verification suites and regenerates the three vector PDF figures.

## Reproducibility

```bash
python3 make_figures.py
pdflatex main.tex && pdflatex main.tex
```

## License

Academic preprint and companion verification code.
