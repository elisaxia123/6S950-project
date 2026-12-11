# Evaluation measurement inputs

These are dose-1 observations, not fitted SVD/probe results. They permit CPU recomputation with an empty results directory:

- `svd_probabilities.csv`: 30 models, three seeds per AF source, with 16 probability measurements each.
- `benign_reference.csv`: the fixed six-QA mean used by the original descriptive SVD.
- `probe_probabilities.csv`: 55 original-evaluator profiles (30 AF, 12 capability, six QA, six clean, one base).

The descriptive SVD and probe measurements came from separate historical exports. They retain their original reference conventions; do not silently mix the two snapshots. After new training, `analysis/collect_evaluations.py` creates a consistent fresh input set from raw per-question, four-rotation MCQ outputs, using the newly evaluated QA mean. No previous result tables are needed in either route. The fresh input folder is generated and ignored by Git.
