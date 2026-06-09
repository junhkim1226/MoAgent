# Data Contract

This document defines the reproducible data boundary for MoAgent.

## Split Policy

MoAgent's default release configuration uses the A549 split:

```text
data/split/A549_train.tsv
data/split/A549_test.tsv
```

Additional split files can live in the same directory and can be processed by
passing `--cell` or `CELLS=...` explicitly. Each file must contain a `sample_id`
column. Train/test membership is determined only by these files. The pipeline
raises an error if a split contains duplicate sample IDs or if a sample appears
in both train and test for the same cell line.

## Filter Policy

The default config is `configs/data/lincs_level4.yaml`:

```yaml
filters:
  pert_times: null
  pert_dose: null
  require_no_failure: true
```

`null` means no perturbation-time or perturbation-dose restriction. The pipeline
still filters to:

- the requested cell line
- compound perturbations (`trt_cp`) for compound train/test metadata
- rows with empty `failure_mode` when `require_no_failure: true`
- samples listed in the split files
- compounds with canonical SMILES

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
data/processed/lincs_level4_v1/
  manifest.json
  checksums.sha256
  compoundinfo_beta_canonical.txt
  a549_cp_instinfo_train.txt
  a549_cp_instinfo_test.txt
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

Prepare the configured A549 split:

```bash
moagent-data prepare --config configs/data/lincs_level4.yaml
```

Prepare one cell line:

```bash
moagent-data prepare --config configs/data/lincs_level4.yaml --cell A549
```

Validate expected inputs and generated outputs:

```bash
moagent-data validate --config configs/data/lincs_level4.yaml
```

Print the manifest:

```bash
moagent-data manifest --config configs/data/lincs_level4.yaml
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
