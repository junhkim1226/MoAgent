# MoAgent

This repository accompanies the manuscript:

**Target deconvolution from perturbational transcriptomics via hypothesis-driven
multi-agent reasoning**

Jun Hyeong Kim, Jisu Seo, Seokhyun Moon, Joongwon Lee, Taein Kim, Sang-Gyu Kim,
and Woo Youn Kim.

## Overview

MoAgent is a hypothesis-driven multi-agent framework for mechanism-of-action
(MoA) elucidation and target deconvolution from perturbational transcriptomics.
Given a LINCS L1000 chemical perturbation profile, MoAgent coordinates
specialized agents to gather evidence, generate mechanistic hypotheses, verify
candidate targets, revise unsupported claims, and return a ranked target list
with evidence-linked reasoning traces.

The manuscript evaluates MoAgent on 270 kinase-inhibitor perturbation profiles
across A549, MCF7, and PC3. The benchmark includes two information settings:

- **Standard setting:** direct target annotations from retrieved reference
  compounds are available to the workflow.
- **Target-blind setting:** explicit drug-target links are withheld to emulate
  de novo target deconvolution.


## Repository Contents

```text
src/moagent/          Python package and command-line entry points
configs/data/         Data preparation configuration
data/split/           Tracked train/test benchmark splits
data/kg/              Tracked pathway and TF reference networks
data/chembl/          Tracked ChEMBL target mapping cache
data/uniprot/         Tracked UniProt mapping cache
docs/                 Data, installation, Neo4j, and optional component notes
scripts/              Reproducible helper scripts
tests/fixtures/       Tiny fixture for smoke tests
external/             Ignored external code, weights, services, and assets
```

This repository tracks lightweight metadata, benchmark splits, and reference
tables needed to define the manuscript experiments. Large CLUE/LINCS matrices,
generated metadata, model weights, logs, local services, and API credentials are
not committed.

## Installation

Use Python 3.11.

```bash
git clone <repo-url>
cd MoAgent
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Optional `uv` workflow:

```bash
uv venv --python 3.11 --seed .venv
source .venv/bin/activate
uv pip install -e .
```

Create a local environment file:

```bash
cp .env.example .env
```

Fill in only the services you use:

```bash
OPENAI_API_KEY=
GOOGLE_API_KEY=
BIZROUTER_API_KEY=
BIZROUTER_BASE_URL=https://bizrouter.ai/api/v1
NEO4J_URL=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=
```

Do not commit `.env` or real credentials.

## Data Setup

The benchmark split files are tracked under `data/split/`. The large CLUE/LINCS
inputs must be downloaded separately and placed under `data/clue.io/`:

```text
data/clue.io/
  instinfo_beta.txt
  compoundinfo_beta.txt
  geneinfo_beta.txt
  level4_beta_trt_cp_n1805898x12328.gctx
  level4_beta_trt_xpr_n420583x12328.gctx
  level4_beta_trt_sh_n453175x12328.gctx
```

Prepare the runtime metadata:

```bash
scripts/process_data.sh
```

Validate the expected files:

```bash
COMMAND=validate scripts/process_data.sh
```

Detailed file descriptions, provenance notes, and preprocessing contracts are
documented in [docs/DATA.md](docs/DATA.md) and
[docs/DATA_CONTRACT.md](docs/DATA_CONTRACT.md).

## Knowledge Graph

MoAgent can use Neo4j evidence derived from SIGNOR-style causal interactions.
The manuscript workflow used a local Neo4j database. See
[docs/NEO4J.md](docs/NEO4J.md) for preparing the SIGNOR CSV, creating the
database, and importing the graph.

## Quick Smoke Test

Run a lightweight evidence-gathering pass without LLM inference:

```bash
scripts/run_moagent.sh
```

Run one full MoAgent example:

```bash
RUN_MODE=full OPENAI_API_KEY=... scripts/run_moagent.sh
```

Useful switches:

```bash
NO_KG=1 scripts/run_moagent.sh        # disable Neo4j evidence
NO_DTI=1 scripts/run_moagent.sh       # disable external DTI inference
NO_STRUCTURE=1 scripts/run_moagent.sh # disable structural similarity
CELL_ID=MCF7 SAMPLE_ID=... scripts/run_moagent.sh
```

## Reproducing Manuscript Runs

The manuscript benchmark uses the tracked test splits:

```text
data/split/A549_test.tsv
data/split/MCF7_test.tsv
data/split/PC3_test.tsv
```

Generate chunked scripts for the standard setting:

```bash
python scripts/generate_reproduction_scripts.py \
  --cell A549 \
  --split test \
  --chunks 16 \
  --out-dir jobscript
```

Generate chunked scripts for the target-blind setting:

```bash
python scripts/generate_reproduction_scripts.py \
  --cell A549 \
  --split test \
  --chunks 16 \
  --out-dir jobscript \
  --prefix a549_test_target_blind \
  --log-name reproduce_a549_test_target_blind \
  --exclude-target-genes
```

Run one generated chunk:

```bash
bash jobscript/a549_test_reproduce_0.sh
```

For Slurm, generate scripts with scheduler headers and submit them from the
repository root:

```bash
python scripts/generate_reproduction_scripts.py \
  --cell A549 \
  --split test \
  --chunks 16 \
  --scheduler slurm \
  --partition 16core \
  --out-dir jobscript

sbatch jobscript/a549_test_reproduce_0.sh
```

Repeat the generation step for `A549`, `MCF7`, and `PC3`. Full reproduction
requires many LLM calls and should be launched only when the required API budget
and compute allocation are available.

The generator defaults match the manuscript MoAgent setting:
`RUN_MODE=full`, `LLM_PROVIDER=openai`, `MODEL=gpt-4.1`, `MAX_REPLANS=3`,
`MAX_EXPANSION_ITERATIONS=2`, BindingDB oracle evidence on, KG evidence on, DTI
evidence on, and structure evidence off. Use `--run-mode precompute`,
`--disable-kg`, `--disable-dti`, `--no-bindingdb-oracle`, or
`--disable-expansion` only for ablations or smoke checks.

## Evaluation

Evaluate completed reproduction logs against the tracked split targets:

```bash
moagent-evaluate \
  --cell A549 \
  --run standard=log/reproduce_a549_test/a549 \
  --run target_blind=log/reproduce_a549_test_target_blind/a549 \
  --out-dir results/evaluation/a549
```

The same evaluator can be run without installing console scripts:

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

Use `--no-expression` to skip the expression-similarity baseline, `--k` to
change the evaluated K values, and `--limit` for small checks.

## Optional Components

- Neo4j knowledge graph: [docs/NEO4J.md](docs/NEO4J.md)
- DeepDTAGen DTI inference: [docs/INSTALL.md](docs/INSTALL.md)
- Boltz structural prediction notes: [docs/BOLTZ.md](docs/BOLTZ.md)
- Docking notes: [docs/DOCKING.md](docs/DOCKING.md)
- Pocket analysis notes: [docs/POCKET.md](docs/POCKET.md)

## Development Checks

These checks avoid model training and large data processing:

```bash
python -m compileall src
moagent --help
mkdir -p tmp
rm -rf tmp/lincs_tiny_smoke
cp -a tests/fixtures/lincs_tiny tmp/lincs_tiny_smoke
moagent-data prepare \
  --config tmp/lincs_tiny_smoke/config.yaml \
  --base_dir tmp/lincs_tiny_smoke
moagent-data validate \
  --config tmp/lincs_tiny_smoke/config.yaml \
  --base_dir tmp/lincs_tiny_smoke
```

## Citation

If you use this code, please cite the manuscript:

```bibtex
@misc{kim2026moagent,
  title = {Target deconvolution from perturbational transcriptomics via hypothesis-driven multi-agent reasoning},
  author = {Kim, Jun Hyeong and Seo, Jisu and Moon, Seokhyun and Lee, Joongwon and Kim, Taein and Kim, Sang-Gyu and Kim, Woo Youn},
  year = {2026},
  note = {Manuscript submitted}
}
```

Please also cite the underlying data resources listed in
[docs/DATA.md](docs/DATA.md).

## License

MoAgent is released under the MIT License. See [LICENSE](LICENSE).
