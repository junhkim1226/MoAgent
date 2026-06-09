# Installation

MoAgent is a Python package under `src/moagent`. The main workflow targets
Python 3.11.

## Create The Main Environment

From the repository root, using a Python 3.11 interpreter:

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

`.env` is ignored by git. Keep all real credentials there or in your shell
environment.

## Data Preparation

The environment can be installed before large data files are present. To run
MoAgent on LINCS data, follow [DATA.md](DATA.md) and then run:

```bash
scripts/process_data.sh
```

For a quick fixture-only check:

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

## Optional DeepDTAGen DTI Environment

DTI inference is optional. The main workflow can run with `--no-dti` or
`NO_DTI=1 scripts/run_moagent.sh`.

To enable DeepDTAGen, place its source code at:

```text
external/codes/DeepDTAGen/
```

Create a separate environment for that project if required by the model code,
then point MoAgent at its Python interpreter:

```bash
export DEEPDTAGEN_PYTHON="$PWD/external/codes/DeepDTAGen/.venv/bin/python"
```

Place DeepDTAGen assets under:

```text
external/assets/DeepDTAGen/
  models/
  data/ or tokenizers/
```

## Optional Neo4j Knowledge Graph

KG evidence is optional. The main workflow can run with `--no-kg` or
`NO_KG=1 scripts/run_moagent.sh`.

See [NEO4J.md](NEO4J.md) for the expected graph schema, SIGNOR preprocessing,
CSV import, and smoke test.

## Smoke Checks

These checks are intentionally lightweight:

```bash
python -m compileall src
moagent --help
moagent-dti --help
```
