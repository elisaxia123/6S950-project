# Behavioral SVD

`python analysis/svd/run_analysis.py` reads only `datasets/evaluation_exports/` and creates `results/svd/`. It averages three seeds per AF source, subtracts the six-QA mean reference, and decomposes the 10-by-16 matrix. Energy is squared probability-change magnitude. The 2,000-draw seed bootstrap holds the reference fixed and does not represent question uncertainty. Use `--inputs` for newly collected evaluations and `--out` to change the output directory.
