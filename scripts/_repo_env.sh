#!/usr/bin/env bash
# Shared runtime setup for MoAgent scripts.

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "This file is meant to be sourced by scripts in this directory." >&2
  exit 1
fi

MOAGENT_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MOAGENT_REPO_ROOT="$(cd "${MOAGENT_SCRIPT_DIR}/.." && pwd)"

DEFAULT_MOAGENT_VENV="${MOAGENT_REPO_ROOT}/.venv"
MOAGENT_VENV="${MOAGENT_VENV:-${VIRTUAL_ENV:-${DEFAULT_MOAGENT_VENV}}}"
BASE_DIR="${BASE_DIR:-${MOAGENT_REPO_ROOT}}"

moagent_load_dotenv() {
  local env_file="$1"
  local line key value

  while IFS= read -r line || [[ -n "${line}" ]]; do
    line="${line%$'\r'}"
    [[ -z "${line}" || "${line}" =~ ^[[:space:]]*# ]] && continue
    [[ "${line}" =~ ^[[:space:]]*([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue

    key="${BASH_REMATCH[1]}"
    value="${BASH_REMATCH[2]}"
    value="${value#"${value%%[![:space:]]*}"}"
    value="${value%"${value##*[![:space:]]}"}"
    if [[ "${value}" == \"*\" && "${value}" == *\" ]]; then
      value="${value:1:${#value}-2}"
    elif [[ "${value}" == \'*\' && "${value}" == *\' ]]; then
      value="${value:1:${#value}-2}"
    fi

    if [[ -z "${!key+x}" ]]; then
      export "${key}=${value}"
    fi
  done < "${env_file}"
}

if [[ "${LOAD_DOTENV:-1}" == "1" && -f "${MOAGENT_REPO_ROOT}/.env" ]]; then
  moagent_load_dotenv "${MOAGENT_REPO_ROOT}/.env"
fi

if [[ ! -f "${MOAGENT_VENV}/bin/activate" ]]; then
  cat >&2 <<EOF
Missing MoAgent Python environment: ${MOAGENT_VENV}

Create the default environment or point MOAGENT_VENV to another virtualenv:
  python3.11 -m venv .venv
  source .venv/bin/activate
  python -m pip install -e .
EOF
  exit 1
fi

# shellcheck disable=SC1091
source "${MOAGENT_VENV}/bin/activate"

export MOAGENT_BASE_DIR="${BASE_DIR}"
export PYTHONPATH="${MOAGENT_REPO_ROOT}/src:${PYTHONPATH:-}"

moagent_print_runtime() {
  echo "Repo root: ${MOAGENT_REPO_ROOT}"
  echo "Data base dir: ${BASE_DIR}"
  echo "Python venv: ${MOAGENT_VENV}"
  echo "Python: $(command -v python)"
}

moagent_print_command() {
  printf 'Command:'
  printf ' %q' "$@"
  printf '\n'
}
