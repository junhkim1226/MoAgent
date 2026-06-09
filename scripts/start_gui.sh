#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8765}"

has_runtime_data() {
  local candidate="$1"
  [[ -d "${candidate}" ]] || return 1
  [[ -f "${candidate}/data/clue.io/geneinfo_beta.txt" ]] || return 1
  [[ -f "${candidate}/data/drug_target.json" ]] || return 1
  [[ -f "${candidate}/data/kg/collectri_grn.csv" ]] || return 1
  [[ -f "${candidate}/data/chembl/chembl_target.tsv" ]] || return 1
}

detect_base_dir() {
  local candidate
  for candidate in \
    "${REPO_ROOT}" \
    "${REPO_ROOT%-gui}" \
    "${REPO_ROOT}/../MoAgent" \
    "${REPO_ROOT}/../MoA_Prediction"
  do
    if has_runtime_data "${candidate}"; then
      cd "${candidate}" && pwd
      return 0
    fi
  done
  printf '%s\n' "${REPO_ROOT}"
}

while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --host)
      HOST="$2"
      shift 2
      ;;
    --port)
      PORT="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if [[ -z "${BASE_DIR:-}" ]]; then
  BASE_DIR="$(detect_base_dir)"
fi

if [[ -n "${MOAGENT_VENV:-}" && -f "${MOAGENT_VENV}/bin/activate" ]]; then
  :
elif [[ -f "${REPO_ROOT}/.venv/bin/activate" ]]; then
  MOAGENT_VENV="${REPO_ROOT}/.venv"
elif [[ -f "${REPO_ROOT}/tmp/public-release-venv/bin/activate" ]]; then
  MOAGENT_VENV="${REPO_ROOT}/tmp/public-release-venv"
elif [[ -f "${REPO_ROOT}/../MoAgent/tmp/public-release-venv/bin/activate" ]]; then
  MOAGENT_VENV="$(cd "${REPO_ROOT}/../MoAgent/tmp/public-release-venv" && pwd)"
else
  MOAGENT_VENV=""
fi

if [[ -n "${MOAGENT_VENV}" ]]; then
  # shellcheck disable=SC1090
  source "${MOAGENT_VENV}/bin/activate"
else
  echo "Warning: no MoAgent virtualenv found. Using current Python: $(command -v python)" >&2
fi

export MOAGENT_BASE_DIR="${REPO_ROOT}"
export BASE_DIR
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
if [[ -n "${MOAGENT_VENV}" ]]; then
  export MOAGENT_VENV
fi

echo "MoAgent GUI"
echo "  Repo: ${REPO_ROOT}"
echo "  Data base dir: ${BASE_DIR:-${REPO_ROOT}}"
echo "  Python: $(command -v python)"
echo "  Venv: ${MOAGENT_VENV:-<current environment>}"
echo "  URL: http://${HOST}:${PORT}"

python -m moagent.gui_server --host "${HOST}" --port "${PORT}"
