# DTI Providers

MoAgent uses one DTI provider per run. Select it with `DTI_PROVIDER` in the
wrapper or `--dti-provider` in the CLI:

```bash
DTI_PROVIDER=bindingdb scripts/run_lincs_query.sh
DTI_PROVIDER=deepdta scripts/run_lincs_query.sh
DTI_PROVIDER=boltz BOLTZ_MAX_TARGETS=1 scripts/run_lincs_query.sh
```

Provider choices:

- `bindingdb`: BindingDB API oracle converted to pIC50-like scores.
- `deepdta`: local DeepDTAGen model inference.
- `boltz`: experimental structure-based protein-ligand prediction.

For provider comparison, run the same query multiple times with different
`DTI_PROVIDER` values and separate `RUN_NAME` or `LOG_DIR` values.

## BindingDB

BindingDB is the lightest DTI provider from a local setup perspective because it
does not require a local neural-network environment. It may perform external API
queries and caches results under the repository-local cache paths used by the
toolkit.

Manuscript reproduction scripts use the BindingDB oracle by default through the
legacy `USE_BINDINGDB_ORACLE=1` setting. Keep that default when reproducing the
reported setting unless you are running an ablation.

## DeepDTAGen

DeepDTAGen is optional. The main workflow can run with `--no-dti` or:

```bash
NO_DTI=1 scripts/run_lincs_query.sh
```

MoAgent runs DeepDTAGen in a separate Python 3.8 environment because its PyTorch
and PyTorch Geometric stack is older than the main MoAgent environment.

DeepDTAGen source code is included as a git submodule. Model weights,
tokenizers, and Python environments are not tracked in this repository. The
`external/assets/` and `external/weights/` directories are ignored by git except
for `.gitkeep` placeholders.

When cloning MoAgent from scratch, fetch submodules as well:

```bash
git clone --recurse-submodules <PUBLIC_REPO_URL>
cd MoAgent
```

If the repo was already cloned without submodules:

```bash
git submodule update --init --recursive
```

The DeepDTAGen source directory must be present at:

```text
external/codes/DeepDTAGen/
```

It must include:

```text
external/codes/DeepDTAGen/
  DEMO/required_files_for_demo/demo_utils.py
  DEMO/required_files_for_demo/model_aff.py
  environment.yml
```

Create the DeepDTAGen environment:

```bash
scripts/install_deepdtagen.sh
```

The installer copies MoAgent's tracked template
`external/tomls/DeepDTAGen/pyproject.toml` into the DeepDTAGen submodule and
runs `uv sync` to create `external/codes/DeepDTAGen/.venv`. The copied
`pyproject.toml`, generated `uv.lock`, and `.venv/` are local install files
inside the submodule and are ignored there. The install can be large because it
installs a Python 3.8, PyTorch 1.12, and PyTorch Geometric stack. Run it on an
appropriate node.

If `uv` is unavailable, the installer can fall back to the upstream conda
environment file:

```bash
DEEPDTAGEN_INSTALL_BACKEND=conda scripts/install_deepdtagen.sh
```

If you already have a compatible environment, skip the installer and point
MoAgent at its Python interpreter:

```bash
export DEEPDTAGEN_PYTHON="$PWD/external/codes/DeepDTAGen/.venv/bin/python"
# or:
# export DEEPDTAGEN_PYTHON=/path/to/miniforge3/envs/DeepDTAGen/bin/python
```

Place model weights and tokenizers under:

```text
external/assets/DeepDTAGen/
  models/deepdtagen_model_bindingdb.pth
  models/deepdtagen_model_davis.pth
  models/deepdtagen_model_kiba.pth
  data/bindingdb_tokenizer.pkl
  data/kiba_tokenizer.pkl
```

The tokenizer files may also be placed in
`external/assets/DeepDTAGen/tokenizers/`.

Stage upstream assets:

```bash
scripts/download_deepdtagen_assets.sh
```

If `uvx` is available, the script can run `gdown` without adding it to the
environment. Otherwise, install `gdown` in the active MoAgent environment:

```bash
uv pip install gdown
scripts/download_deepdtagen_assets.sh
```

If Google Drive is not accessible on the compute environment, download the
pretrained archive manually from the link in
`external/codes/DeepDTAGen/data/Data_files.txt` and run:

```bash
DEEPDTAGEN_PRETRAINED_ARCHIVE=/path/to/archive scripts/download_deepdtagen_assets.sh
```

Check the installation with a single-pair smoke test:

```bash
scripts/smoke_deepdta.sh
```

Expected output includes one prediction for `EGFR`, with
`successful_predictions` equal to `1`.

## Boltz

Boltz is experimental in MoAgent. It is heavier than BindingDB or DeepDTAGen
because the first run may download model weights and run structure prediction.
Use it only when you intentionally want structure-based affinity evidence, and
bound the number of targets:

```bash
DTI_PROVIDER=boltz BOLTZ_MAX_TARGETS=1 scripts/run_lincs_query.sh
```

Install Boltz in a separate environment:

```bash
uv venv external/boltz/.venv --python 3.11
source external/boltz/.venv/bin/activate
uv pip install -U pip
uv pip install "boltz[cuda]"
```

For CPU-only checks:

```bash
uv pip install boltz
```

Confirm the CLI is available:

```bash
boltz --help
```

Run a small DHFR-methotrexate smoke test on an appropriate compute node:

```bash
BOLTZ_DEVICE=cuda scripts/smoke_boltz.sh
```

Use `BOLTZ_DEVICE=cpu` for a CPU-only smoke test.

To call Boltz from the main MoAgent workflow:

```bash
export PATH="$PWD/external/boltz/.venv/bin:$PATH"
DTI_PROVIDER=boltz BOLTZ_DEVICE=cuda BOLTZ_MAX_TARGETS=1 scripts/run_lincs_query.sh
```

Common controls:

```bash
BOLTZ_DEVICE=cpu
BOLTZ_CACHE_DIR=cache/boltz
BOLTZ_TIMEOUT=1800
BOLTZ_RECYCLING_STEPS=3
BOLTZ_DIFFUSION_SAMPLES=1
BOLTZ_SAMPLING_STEPS=50
BOLTZ_MAX_TARGETS=1
BOLTZ_USE_MSA_SERVER=0
BOLTZ_NO_POTENTIALS=0
```

For lower-level toolkit usage and troubleshooting, see [BOLTZ.md](BOLTZ.md).
