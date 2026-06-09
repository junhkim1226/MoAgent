# Installation

MoAgent is a Python package under `src/moagent`. The main workflow targets
Python 3.11.

## Main Environment

Use `conda` if it is available:

```bash
conda create -n moagent python=3.11 -y
conda activate moagent
python -m pip install --upgrade pip
python -m pip install -e .
```

If you prefer a repository-local virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

With `uv`:

```bash
uv venv --python 3.11 --seed .venv
source .venv/bin/activate
uv pip install -e .
```

Confirm the command-line entry points are available:

```bash
moagent --help
moagent-data --help
moagent-dti --help
moagent-evaluate --help
```

## Environment Variables

Copy the example file:

```bash
cp .env.example .env
```

Common variables:

```bash
# LLM providers
OPENAI_API_KEY=
GOOGLE_API_KEY=
BIZROUTER_API_KEY=
BIZROUTER_BASE_URL=https://bizrouter.ai/api/v1

# Optional Neo4j knowledge graph
NEO4J_URL=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=
NEO4J_HOME=
NEO4J_IMPORT_DIR=

# Optional external DTI model environment
DEEPDTAGEN_PYTHON=
```

`.env` is ignored by git. Keep real credentials in `.env` or in your shell
environment, and never commit them.

## Data Preparation

The package can be installed before large data files are present. To run
MoAgent on LINCS data, place the required CLUE/LINCS files under
`data/clue.io/`, then run:

```bash
scripts/process_data.sh
```

See [DATA.md](DATA.md) and [DATA_CONTRACT.md](DATA_CONTRACT.md) for the
expected files, preprocessing modes, manifests, and checksum behavior.

## Optional Components

Optional components are intentionally documented outside the core installation
path:

- DeepDTAGen and Boltz DTI providers: [DTI_PROVIDERS.md](DTI_PROVIDERS.md)
- Neo4j knowledge graph: [NEO4J.md](NEO4J.md)
- Boltz toolkit details: [BOLTZ.md](BOLTZ.md)

Boltz and full reproduction runs can be heavy. Install and run them on an
appropriate compute node rather than a shared login node.

## Fixture-Only Check

This check uses the tiny tracked fixture and does not require CLUE/LINCS
matrices:

```bash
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

## Lightweight Smoke Checks

These checks avoid model training and large-scale preprocessing:

```bash
python -m compileall src
moagent --help
moagent-data --help
moagent-dti --help
```
