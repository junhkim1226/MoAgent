# Running MoAgent

MoAgent can be run through repository-local shell wrappers, console scripts, or
the local GUI. The wrappers keep paths and common defaults consistent.

## Scenario Wrappers

Prefer these wrappers for normal use:

```bash
scripts/run_lincs_query.sh        # LINCS sample_id; SMILES resolved from CLUE metadata
scripts/run_external_signature.sh # SMILES + LINCS-like signed expression table
scripts/run_external_deseq.sh     # SMILES + DESeq2-style bulk RNA-seq table
scripts/run_smiles_dti.sh         # SMILES-only structure/DTI-oriented check
```

They all call the shared `scripts/run_moagent.sh` runner after setting
scenario-appropriate defaults.

## Script Reference

- `scripts/run_lincs_query.sh`

  Default path for running MoAgent from a LINCS/CLUE `sample_id`. The wrapper
  resolves the compound SMILES from CLUE metadata and uses the corresponding
  LINCS L1000 Level 4 signature as the query response.

  Use this for: standard LINCS sample runs, manuscript-style examples, first
  smoke checks.

  Common overrides:

  ```bash
  CELL_ID=A549 scripts/run_lincs_query.sh
  SAMPLE_ID=REP.A022_A549_24H_X2_B25:G01 scripts/run_lincs_query.sh
  RUN_MODE=full OPENAI_API_KEY=... scripts/run_lincs_query.sh
  ```

- `scripts/run_external_signature.sh`

  Path for running MoAgent on an external compound SMILES paired with a
  LINCS-like signed expression table. The default example uses afatinib SMILES
  and `examples/external_query/afatinib_a549_expression.csv`.

  Use this for: user-provided z-score/log-fold-change style signatures that can
  be treated as a signed perturbation vector.

  Common overrides:

  ```bash
  QUERY_ID=my_query \
  SMILES='...' \
  EXPRESSION_FILE=results/signature.csv \
  scripts/run_external_signature.sh
  ```

- `scripts/run_external_deseq.sh`

  Path for running MoAgent on an external compound SMILES paired with a
  DESeq2-style bulk RNA-seq differential-expression table. The default example
  uses the afatinib pseudo-DESeq table and sets `EXPRESSION_FORMAT=deseq` with
  GSEA-style connectivity search.

  Use this for: RNA-seq differential-expression outputs with columns such as
  `gene`, `log2FoldChange`, `stat`, `pvalue`, and `padj`.

  Common overrides:

  ```bash
  QUERY_ID=my_rnaseq_query \
  SMILES='...' \
  EXPRESSION_FILE=results/deseq2_table.csv \
  scripts/run_external_deseq.sh
  ```

- `scripts/run_external_deseq_full.sh`

  Bounded wrapper for running a DESeq2-style external query through the full
  MoAgent workflow. It defaults to `RUN_MODE=full`, one replan, and one
  expansion iteration so that the first full run stays controlled.

  Use this for: a guided full run after the DESeq parser/search path has already
  passed a dry-run or smoke check.

  Common overrides:

  ```bash
  DRY_RUN=1 scripts/run_external_deseq_full.sh
  OPENAI_API_KEY=... scripts/run_external_deseq_full.sh
  ```

- `scripts/run_smiles_dti.sh`

  Structure/DTI-oriented path for an external compound when only SMILES is
  available. The default example uses afatinib SMILES and disables expression,
  pathway, TF, XPR, and expansion evidence by default.

  Use this for: compound-centric DTI checks when transcriptomic query evidence
  is not available. For transcriptomics-driven target deconvolution, prefer
  `run_external_signature.sh` or `run_external_deseq.sh`.

  Common overrides:

  ```bash
  QUERY_ID=my_compound SMILES='...' scripts/run_smiles_dti.sh
  DTI_PROVIDER=bindingdb scripts/run_smiles_dti.sh
  ```

- `scripts/run_moagent.sh`

  Shared low-level runner called by all scenario wrappers. It can be used
  directly, but normal runs should start from one of the scenario wrappers
  above.

  Use this for: debugging wrapper behavior, adding a new scenario wrapper, or
  passing advanced environment-variable combinations directly.

All run scripts support dry-run command inspection:

```bash
DRY_RUN=1 scripts/run_lincs_query.sh
DRY_RUN=1 scripts/run_external_signature.sh
DRY_RUN=1 scripts/run_external_deseq.sh
DRY_RUN=1 scripts/run_smiles_dti.sh
```

## Shared Runner

Run a lightweight evidence pass without LLM inference:

```bash
scripts/run_lincs_query.sh
```

Preview the exact command:

```bash
DRY_RUN=1 scripts/run_lincs_query.sh
```

Run the full workflow:

```bash
RUN_MODE=full OPENAI_API_KEY=... scripts/run_lincs_query.sh
```

The shared runner defaults to:

```text
CELL_ID=A549
RUN_MODE=precompute
LLM_PROVIDER=openai
MODEL=gpt-4o-mini
SEARCH_POOL=filtered
```

## Search Pools

`SEARCH_POOL` controls which processed metadata files the wrapper uses:

- `filtered`: default runtime pool from configured time/dose filters.
- `all`: all usable compound perturbations for the selected cell line.
- `benchmark`: manuscript split metadata generated from `data/split/*.tsv`.

Aliases accepted by the wrapper:

```bash
SEARCH_POOL=full scripts/run_lincs_query.sh
SEARCH_POOL=reproduce scripts/run_lincs_query.sh
```

Both map to supported search-pool names internally.

## Evidence Toggles

Disable optional streams from the wrapper:

```bash
NO_KG=1 scripts/run_lincs_query.sh
NO_DTI=1 scripts/run_lincs_query.sh
NO_STRUCTURE=1 scripts/run_lincs_query.sh
NO_EXPRESSION=1 scripts/run_lincs_query.sh
NO_PATHWAY=1 scripts/run_lincs_query.sh
NO_TF=1 scripts/run_lincs_query.sh
NO_XPR=1 scripts/run_lincs_query.sh
NO_EXPANSION=1 scripts/run_lincs_query.sh
```

Select one DTI provider:

```bash
DTI_PROVIDER=bindingdb scripts/run_lincs_query.sh
DTI_PROVIDER=deepdta scripts/run_lincs_query.sh
DTI_PROVIDER=boltz BOLTZ_MAX_TARGETS=1 scripts/run_lincs_query.sh
```

Boltz is experimental and can be heavy. See
[DTI_PROVIDERS.md](DTI_PROVIDERS.md) before enabling it.

## Local GUI

Start the local workbench:

```bash
scripts/start_gui.sh
```

Open the printed URL, usually:

```text
http://127.0.0.1:8765
```

![MoAgent Workbench showing ranked targets, final report preview, and job history](assets/moagent-gui-demo.png)

If your Python environment is outside the checkout:

```bash
MOAGENT_VENV=/path/to/moagent/.venv scripts/start_gui.sh
```

If you are developing from a separate worktree and want to reuse an existing
data directory:

```bash
BASE_DIR=/path/to/MoAgent scripts/start_gui.sh
```

The GUI exposes data preparation, external-query inputs, DTI provider selection,
dry runs, live logs, and generated artifacts. Use dry-run buttons before
launching larger jobs on shared compute.

## Direct CLI

The wrapper eventually calls `python -m moagent.moagent`. Direct use is useful
for debugging:

```bash
moagent \
  --cell_id A549 \
  --sample_id REP.A022_A549_24H_X2_B25:G01 \
  --base_dir "$PWD" \
  --train_sample_id_path data/clue.io/processed/a549_search_sample_id.txt \
  --gctx_dir data/clue.io \
  --precompute-only \
  --logging
```

Use `moagent --help` for the full argument list.

## Logs

By default, logs are written under:

```text
log/<RUN_NAME>/
```

Set a stable run name or explicit log directory when comparing runs:

```bash
RUN_NAME=a549_no_kg NO_KG=1 scripts/run_lincs_query.sh
LOG_DIR=log/custom/a549 scripts/run_lincs_query.sh
```
