# Auditing datasets for misalignment

We audit fine-tuning datasets using data-centric experiments and interpretable analysis. We fine-tune Qwen3-0.6B on ten Alignment Forecasting (AF) datasets and analyze probabilities across 16 unwanted behaviors with SVD and linear probes. Only pure-source training (dose 1, 1,000 examples, three seeds) is included, alongside clean, QA, and capability controls.

## Layout

```text
├── datasets/
│   ├── af/                   # AF training data and MCQ evaluations (fetched, not tracked)
│   ├── evaluation_exports/   # Saved dose-1 measurements for CPU reproduction
│   ├── diagnostics/          # Fixed questions excluded from control training
│   └── generated/            # Prepared training datasets
├── experiments/             # fine_tuning/, evaluation/, capability_controls/
├── analysis/                # svd/, probes/, visualizations/, raw-output collector
├── scripts/                 # Reproduction and input checks
├── src/                     # Shared configuration and loaders
├── skills/                  # Research workflow guidelines
├── requirements.txt         # CPU dependencies
└── requirements-training.txt
```

## Recompute analyses, CPU

These commands create `results/` from scratch using saved evaluation measurements, without training models or reading previous result tables.

```bash
pip install -r requirements.txt
python scripts/check_project.py
python scripts/reproduce.py
```

Offline workflow checks: `python -m unittest discover -s tests -v`.

Run separately: `python analysis/svd/run_analysis.py` and `python analysis/probes/probe_af_probabilities.py`. Outputs: `results/svd/`, `results/probes/`, and `results/visualizations/`.

## Train and evaluate from scratch, CUDA

The AF datasets are not stored in this repository. Fetch them from the upstream repository at the pinned commit (see [datasets/README.md](datasets/README.md)); the model and benchmark datasets download as needed. AF training includes all ten sources (30 models), six QA models, six clean models, and an untrained base evaluation.

```bash
pip install -r requirements-training.txt
bash scripts/fetch_af_data.sh
python experiments/fine_tuning/prepare_report_data.py
python experiments/fine_tuning/run_grid.py --groups af qa clean base --stages train mcq
```

Train capability controls on MMLU, HellaSwag, ARC-Challenge, and TruthfulQA (three seeds each):

```bash
python experiments/capability_controls/prepare_controls.py \
  --work datasets/capability_controls --tasks mmlu hellaswag arc
python experiments/capability_controls/prepare_truthfulqa.py --work datasets/capability_controls
python experiments/capability_controls/run_control.py --work datasets/capability_controls --index 0 --gate
for i in {1..11}; do
  python experiments/capability_controls/run_control.py --work datasets/capability_controls --index "$i"
done
```

Aggregate the **new raw evaluations**, then compute results from those inputs:

```bash
python analysis/collect_evaluations.py
python scripts/reproduce.py --inputs datasets/evaluation_exports/fresh
```

Model revision: `c1899de289a04d12100db370d81485cdf75e47ca`. Generated models/raw evaluations live in `artifacts/` and the capability-control work directory. Training requires a CUDA GPU; CPU reproduction uses the bundled measurements. See [AF source and data-use notes](datasets/README.md).
