#!/usr/bin/env bash
set -euo pipefail

# Install the optional DeepDTAGen worker environment.
#
# This script initializes the DeepDTAGen git submodule, copies MoAgent's
# pyproject.toml template into that submodule, and creates an isolated Python
# 3.8 venv at external/codes/DeepDTAGen/.venv. The install can be large because
# it includes PyTorch/PyG wheels, so run it on an appropriate node.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEEPDTAGEN_DIR="${DEEPDTAGEN_DIR:-${REPO_ROOT}/external/codes/DeepDTAGen}"
ENV_PREFIX="${DEEPDTAGEN_ENV_PREFIX:-${DEEPDTAGEN_DIR}/.venv}"
ENV_FILE="${DEEPDTAGEN_ENV_FILE:-${DEEPDTAGEN_DIR}/environment.yml}"
PYPROJECT_TEMPLATE="${DEEPDTAGEN_PYPROJECT_TEMPLATE:-${REPO_ROOT}/external/tomls/DeepDTAGen/pyproject.toml}"
INSTALL_BACKEND="${DEEPDTAGEN_INSTALL_BACKEND:-uv}"
PYTHON_BIN="${ENV_PREFIX}/bin/python"
UPDATE_ENV_FILE="${UPDATE_ENV_FILE:-1}"

echo "DeepDTAGen install"
echo "  Repo root: ${REPO_ROOT}"
echo "  Source dir: ${DEEPDTAGEN_DIR}"
echo "  Env prefix: ${ENV_PREFIX}"
echo "  Backend: ${INSTALL_BACKEND}"

if [[ ! -d "${DEEPDTAGEN_DIR}/.git" && ! -f "${DEEPDTAGEN_DIR}/.git" ]]; then
  echo "Initializing DeepDTAGen submodule..."
  git -C "${REPO_ROOT}" submodule update --init --recursive external/codes/DeepDTAGen
fi

if [[ ! -f "${PYPROJECT_TEMPLATE}" ]]; then
  echo "Missing MoAgent DeepDTAGen pyproject template: ${PYPROJECT_TEMPLATE}" >&2
  exit 1
fi

echo "Staging MoAgent pyproject.toml into the DeepDTAGen submodule..."
cp "${PYPROJECT_TEMPLATE}" "${DEEPDTAGEN_DIR}/pyproject.toml"
submodule_git_dir="$(git -C "${DEEPDTAGEN_DIR}" rev-parse --git-dir)"
mkdir -p "${submodule_git_dir}/info"
for ignored_path in "/pyproject.toml" "/uv.lock" "/.venv/"; do
  if ! grep -qxF "${ignored_path}" "${submodule_git_dir}/info/exclude" 2>/dev/null; then
    printf '%s\n' "${ignored_path}" >> "${submodule_git_dir}/info/exclude"
  fi
done

if [[ "${INSTALL_BACKEND}" == "conda" && ! -f "${ENV_FILE}" ]]; then
  echo "Missing DeepDTAGen environment file: ${ENV_FILE}" >&2
  exit 1
fi

if [[ -x "${PYTHON_BIN}" ]]; then
  echo "Existing DeepDTAGen environment found: ${PYTHON_BIN}"
else
  case "${INSTALL_BACKEND}" in
    uv)
      if ! command -v uv >/dev/null 2>&1; then
        cat >&2 <<EOF
uv was not found. Install uv or rerun with DEEPDTAGEN_INSTALL_BACKEND=conda.

  python -m pip install uv
  scripts/install_deepdtagen.sh
EOF
        exit 1
      fi

      echo "Creating DeepDTAGen venv with uv at ${ENV_PREFIX}..."
      (
        cd "${DEEPDTAGEN_DIR}"
        UV_PROJECT_ENVIRONMENT="${ENV_PREFIX}" uv sync --no-install-project
      )
      ;;
    conda)
      if ! command -v conda >/dev/null 2>&1; then
        cat >&2 <<EOF
conda was not found. DeepDTAGen requires a Python 3.8 environment with
PyTorch 1.12 and PyTorch Geometric wheels.

Install conda/mamba or set DEEPDTAGEN_PYTHON to an existing compatible Python:
  export DEEPDTAGEN_PYTHON=/path/to/env/bin/python
EOF
        exit 1
      fi

      echo "Creating conda environment at ${ENV_PREFIX}..."
      conda env create -p "${ENV_PREFIX}" -f "${ENV_FILE}"

      echo "Installing DeepDTAGen runtime packages not covered by environment.yml..."
      "${PYTHON_BIN}" -m pip install \
        aiohttp \
        networkx \
        torch-geometric==2.2.0 \
        torch-cluster==1.6.0+pt112cu102 \
        torch-scatter==2.1.0+pt112cu102 \
        torch-sparse==0.6.16+pt112cu102 \
        torch-spline-conv==1.2.1+pt112cu102 \
        -f https://data.pyg.org/whl/torch-1.12.0+cu102.html
      ;;
    *)
      echo "DEEPDTAGEN_INSTALL_BACKEND must be 'uv' or 'conda' (got: ${INSTALL_BACKEND})" >&2
      exit 1
      ;;
  esac
fi

echo "Checking DeepDTAGen Python imports..."
"${PYTHON_BIN}" - <<'PY'
import importlib.util

required = ["torch", "torch_geometric", "rdkit", "aiohttp", "networkx", "numpy"]
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit(f"Missing packages: {', '.join(missing)}")
for name in required:
    print(f"{name}: ok")
PY

if [[ "${UPDATE_ENV_FILE}" == "1" ]]; then
  env_path="${REPO_ROOT}/.env"
  touch "${env_path}"
  if grep -q '^DEEPDTAGEN_PYTHON=' "${env_path}"; then
    tmp_path="${env_path}.tmp"
    sed "s|^DEEPDTAGEN_PYTHON=.*|DEEPDTAGEN_PYTHON=${PYTHON_BIN}|" "${env_path}" > "${tmp_path}"
    mv "${tmp_path}" "${env_path}"
  else
    printf '\nDEEPDTAGEN_PYTHON=%s\n' "${PYTHON_BIN}" >> "${env_path}"
  fi
  echo "Updated ${env_path} with DEEPDTAGEN_PYTHON."
fi

echo
echo "DeepDTAGen environment ready:"
echo "  export DEEPDTAGEN_PYTHON=${PYTHON_BIN}"
echo
echo "Next:"
echo "  scripts/download_deepdtagen_assets.sh"
echo "  scripts/smoke_deepdta.sh"
