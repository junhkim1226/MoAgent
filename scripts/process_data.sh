#!/usr/bin/env bash
set -euo pipefail

# Build the repo-local processed LINCS metadata used by MoAgent.
#
# Defaults:
#   - Data root: this MoAgent checkout
#   - Config: configs/data/lincs_level4.yaml
#   - Writes both data/processed/lincs_level4_v1 and runtime-compatible
#     data/clue.io/processed files for the runtime CLI.
#
# Useful examples:
#   scripts/process_data.sh
#   DRY_RUN=1 scripts/process_data.sh
#   CELL=A549 scripts/process_data.sh
#   CELLS="A549 MCF7 PC3" scripts/process_data.sh
#   COMMAND=validate scripts/process_data.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/_repo_env.sh"

CONFIG="${CONFIG:-${MOAGENT_REPO_ROOT}/configs/data/lincs_level4.yaml}"
COMMAND="${COMMAND:-prepare}"
DRY_RUN="${DRY_RUN:-0}"
NO_RUNTIME_COPY="${NO_RUNTIME_COPY:-0}"
VALIDATE_AFTER="${VALIDATE_AFTER:-1}"
PRINT_MANIFEST="${PRINT_MANIFEST:-0}"
CELLS="${CELLS:-${CELL:-}}"

cell_args=()
if [[ -n "${CELLS}" ]]; then
  read -r -a requested_cells <<< "${CELLS}"
  for cell in "${requested_cells[@]}"; do
    cell_args+=(--cell "${cell}")
  done
fi

run_pipeline() {
  local subcommand="$1"
  shift
  local cmd=(
    python -m moagent.data_pipeline.cli
    "${subcommand}"
    --config "${CONFIG}"
    --base_dir "${BASE_DIR}"
    "${cell_args[@]}"
    "$@"
  )
  moagent_print_command "${cmd[@]}"
  "${cmd[@]}"
}

moagent_print_runtime
echo "Config: ${CONFIG}"
echo "Command mode: ${COMMAND}"

case "${COMMAND}" in
  prepare)
    prepare_args=()
    if [[ "${NO_RUNTIME_COPY}" == "1" ]]; then
      prepare_args+=(--no-runtime-copy)
    fi
    if [[ "${DRY_RUN}" == "1" ]]; then
      prepare_args+=(--dry-run)
    fi

    run_pipeline prepare "${prepare_args[@]}"

    if [[ "${DRY_RUN}" == "1" ]]; then
      exit 0
    fi
    if [[ "${VALIDATE_AFTER}" == "1" ]]; then
      run_pipeline validate
    fi
    if [[ "${PRINT_MANIFEST}" == "1" ]]; then
      run_pipeline manifest
    fi
    ;;
  validate)
    run_pipeline validate
    ;;
  manifest)
    run_pipeline manifest
    ;;
  *)
    echo "COMMAND must be one of: prepare, validate, manifest (got: ${COMMAND})" >&2
    exit 1
    ;;
esac
