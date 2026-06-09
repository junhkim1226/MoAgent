# Data Contract

This document defines the reproducible data boundary for MoAgent.

## Search Pool Policy

MoAgent's default release configuration is runtime-oriented and does not require
benchmark split files. The default config is:

```text
configs/data/lincs_runtime.yaml
```

It uses `search_pool.mode: filtered` and builds the search pool from
`instinfo_beta.txt` using cell line, perturbation type, failure status,
time/dose/unit filters, and canonical SMILES availability.

Benchmark splits are used only when `search_pool.mode: benchmark`, for example:

```bash
CONFIG=configs/data/lincs_benchmark.yaml SEARCH_POOL=benchmark scripts/process_data.sh
```

In benchmark mode, `data/split/{CELL}_train.tsv` and `{CELL}_test.tsv` must each
contain a `sample_id` column. Train/test membership is determined only by these
files. The pipeline raises an error if a split contains duplicate sample IDs or
if a sample appears in both train and test for the same cell line.

## Filter Policy

The default runtime config is `configs/data/lincs_runtime.yaml`:

```yaml
search_pool:
  mode: filtered
filters:
  pert_times: [24]
  pert_time_units: [h]
  pert_dose: [10]
  pert_dose_units: [uM]
  require_no_failure: true
```

Use `SEARCH_POOL=all` or `SEARCH_POOL=full` to remove perturbation-time and
perturbation-dose restrictions. The pipeline always filters runtime pools to:

- the requested cell line
- compound perturbations (`trt_cp`) for compound train/test metadata
- rows with empty `failure_mode` when `require_no_failure: true`
- compounds with canonical SMILES

`PERT_TIME`, `PERT_DOSE`, `PERT_TIME_UNIT`, and `PERT_DOSE_UNIT` can be supplied
as space- or comma-separated lists through `scripts/process_data.sh`.

## Required Raw Inputs

```text
data/clue.io/instinfo_beta.txt
data/clue.io/compoundinfo_beta.txt
data/clue.io/geneinfo_beta.txt
```

For runtime expression lookup:

```text
data/clue.io/level4_beta_trt_cp_n1805898x12328.gctx
data/clue.io/level4_beta_trt_xpr_n420583x12328.gctx
data/clue.io/level4_beta_trt_sh_n453175x12328.gctx
```

These files are intentionally not tracked in git.

## Generated Outputs

The data pipeline writes versioned outputs to:

```text
data/processed/lincs_level4_runtime/
  manifest.json
  checksums.sha256
  compoundinfo_beta_canonical.txt
  a549_cp_instinfo_search.txt
  a549_cp_instinfo_train.txt
  a549_cp_instinfo_test.txt
  a549_search_sample_id.txt
  a549_train_sample_id.txt
  a549_test_sample_id.txt
  a549_xpr_instinfo.txt
  a549_sh_instinfo.txt
  ...
```

By default, the same runtime metadata files are copied to:

```text
data/clue.io/processed/
```

This copy is used by the default values in `scripts/run_moagent.sh` and the
MoAgent CLI. Disable it with `--no-runtime-copy` or
`NO_RUNTIME_COPY=1 scripts/process_data.sh`.

## Commands

Prepare the configured A549 runtime search pool:

```bash
moagent-data prepare --config configs/data/lincs_runtime.yaml
```

Prepare one cell line:

```bash
moagent-data prepare --config configs/data/lincs_runtime.yaml --cell A549
```

Prepare runtime metadata with multiple time/dose filters:

```bash
moagent-data prepare \
  --config configs/data/lincs_runtime.yaml \
  --pert-time 6 \
  --pert-time 24 \
  --pert-dose 1 \
  --pert-dose 10
```

Prepare benchmark metadata:

```bash
moagent-data prepare --config configs/data/lincs_benchmark.yaml --search-pool benchmark
```

Validate expected inputs and generated outputs:

```bash
moagent-data validate --config configs/data/lincs_runtime.yaml
```

Print the manifest:

```bash
moagent-data manifest --config configs/data/lincs_runtime.yaml
```

## Manifest

`manifest.json` records:

- config path and hash
- base directory
- input file paths, sizes, and SHA256 checksums
- output file paths, sizes, and SHA256 checksums
- per-cell row counts
- filter settings
- git commit when available
