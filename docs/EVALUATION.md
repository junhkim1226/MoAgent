# Evaluation

Evaluate completed reproduction logs against the tracked split targets:

```bash
moagent-evaluate \
  --cell A549 \
  --run standard=log/reproduce_a549_test/a549 \
  --run target_blind=log/reproduce_a549_test_target_blind/a549 \
  --out-dir results/evaluation/a549
```

The same evaluator can be run without installed console scripts:

```bash
python scripts/evaluate_reproduction.py \
  --cell A549 \
  --run standard=log/reproduce_a549_test/a549 \
  --run target_blind=log/reproduce_a549_test_target_blind/a549 \
  --out-dir results/evaluation/a549
```

Outputs:

- `a549_per_sample_metrics.csv`: per-sample Hit@K, Recall@K, and MRR.
- `a549_summary_metrics.csv`: average metrics by scenario and method.
- `a549_long_metrics.csv`: long-form metric table for plotting.

Useful options:

```bash
--no-expression  # skip the expression-similarity baseline
--k 1 3 5 10     # change evaluated K values
--limit 10       # evaluate a small subset for checks
```

The default evaluator can infer standard log locations for the selected cell
line, but explicit `--run name=path` arguments are preferred for reproducible
reports.
