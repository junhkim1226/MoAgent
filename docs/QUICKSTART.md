# Quick Start

This path installs MoAgent, prepares runtime metadata, and runs a lightweight
evidence-gathering check.

## 1. Install

Use Python 3.11:

```bash
git clone <PUBLIC_REPO_URL>
cd MoAgent

conda create -n moagent python=3.11 -y
conda activate moagent
python -m pip install -e .
```

If `conda` is unavailable, use a local virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Copy the local environment file:

```bash
cp .env.example .env
```

Fill in only the services you plan to use. Full LLM runs require a provider key
such as `OPENAI_API_KEY`.

## 2. Place CLUE/LINCS Inputs

Download the required LINCS2020 metadata and Level 4 matrices from the CLUE data
dashboard or an approved institutional mirror, then place them under
`data/clue.io/`:

```text
data/clue.io/
  instinfo_beta.txt
  compoundinfo_beta.txt
  geneinfo_beta.txt
  level4_beta_trt_cp_n1805898x12328.gctx
  level4_beta_trt_xpr_n420583x12328.gctx
  level4_beta_trt_sh_n453175x12328.gctx
```

These files are large and are not tracked in git. See [DATA.md](DATA.md) for
sizes, provenance notes, and symlink guidance.

## 3. Prepare Runtime Metadata

The default runtime pool is A549, compound perturbations, 24 h, 10 uM, no
failure mode, with canonical SMILES:

```bash
scripts/process_data.sh
```

Validate the expected files:

```bash
COMMAND=validate scripts/process_data.sh
```

Widen the search pool only when you intend to do a larger run:

```bash
PERT_TIME="6 24" PERT_DOSE="1 10" scripts/process_data.sh
SEARCH_POOL=all scripts/process_data.sh
```

## 4. Run A Lightweight Check

The default LINCS wrapper runs `RUN_MODE=precompute`, which gathers evidence
without LLM inference:

```bash
scripts/run_lincs_query.sh
```

Use the scenario wrapper that matches the query type:

```bash
scripts/run_lincs_query.sh        # LINCS sample_id
scripts/run_external_signature.sh # SMILES + signed expression table
scripts/run_external_deseq.sh     # SMILES + DESeq2-style table
scripts/run_smiles_dti.sh         # SMILES-only structure/DTI check
```

Useful dry-run and small-run variants:

```bash
DRY_RUN=1 scripts/run_lincs_query.sh
NO_KG=1 NO_DTI=1 scripts/run_lincs_query.sh
CELL_ID=MCF7 SAMPLE_ID=REP.B018_MCF7_24H_X1_B23:H16 scripts/run_lincs_query.sh
```

## 5. Run A Full Example

Full mode requires an LLM provider key:

```bash
RUN_MODE=full OPENAI_API_KEY=... scripts/run_lincs_query.sh
```

For more run modes, GUI usage, and toggles, see [RUNNING.md](RUNNING.md).
