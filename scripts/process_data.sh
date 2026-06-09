#!/usr/bin/env bash
set -euo pipefail

# Build the repo-local processed LINCS metadata used by MoAgent.
#
# Defaults:
#   - Data root: this MoAgent checkout
#   - Config: configs/data/lincs_runtime.yaml
#   - Writes both data/processed/lincs_level4_runtime and runtime-compatible
#     data/clue.io/processed files for the runtime CLI.
#
# Useful examples:
#   scripts/process_data.sh
#   DRY_RUN=1 scripts/process_data.sh
#   CELL=A549 scripts/process_data.sh
#   CELLS="A549 MCF7 PC3" scripts/process_data.sh
#   PERT_TIME="6 24" PERT_DOSE="1 10" scripts/process_data.sh
#   SEARCH_POOL=benchmark CONFIG=configs/data/lincs_benchmark.yaml scripts/process_data.sh
#   COMMAND=validate scripts/process_data.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/_repo_env.sh"

CONFIG="${CONFIG:-${MOAGENT_REPO_ROOT}/configs/data/lincs_runtime.yaml}"
COMMAND="${COMMAND:-prepare}"
DRY_RUN="${DRY_RUN:-0}"
NO_RUNTIME_COPY="${NO_RUNTIME_COPY:-0}"
VALIDATE_AFTER="${VALIDATE_AFTER:-1}"
PRINT_MANIFEST="${PRINT_MANIFEST:-0}"
CELLS="${CELLS:-${CELL:-}}"
SEARCH_POOL="${SEARCH_POOL:-}"
PERT_TIME="${PERT_TIME:-${PERT_TIMES:-}}"
PERT_DOSE="${PERT_DOSE:-${PERT_DOSES:-}}"
PERT_TIME_UNIT="${PERT_TIME_UNIT:-${PERT_TIME_UNITS:-}}"
PERT_DOSE_UNIT="${PERT_DOSE_UNIT:-${PERT_DOSE_UNITS:-}}"
REQUIRE_NO_FAILURE="${REQUIRE_NO_FAILURE:-}"

cell_args=()
if [[ -n "${CELLS}" ]]; then
  read -r -a requested_cells <<< "${CELLS}"
  for cell in "${requested_cells[@]}"; do
    cell_args+=(--cell "${cell}")
  done
fi

pipeline_override_args=()
append_values_arg() {
  local flag="$1"
  local raw_values="$2"
  local normalized
  local values

  [[ -n "${raw_values}" ]] || return 0
  normalized="${raw_values//,/ }"
  read -r -a values <<< "${normalized}"
  for value in "${values[@]}"; do
    [[ -n "${value}" ]] || continue
    pipeline_override_args+=("${flag}" "${value}")
  done
}

if [[ -n "${SEARCH_POOL}" ]]; then
  pipeline_override_args+=(--search-pool "${SEARCH_POOL}")
fi
append_values_arg --pert-time "${PERT_TIME}"
append_values_arg --pert-dose "${PERT_DOSE}"
append_values_arg --pert-time-unit "${PERT_TIME_UNIT}"
append_values_arg --pert-dose-unit "${PERT_DOSE_UNIT}"
case "${REQUIRE_NO_FAILURE}" in
  1|true|TRUE|yes|YES)
    pipeline_override_args+=(--require-no-failure)
    ;;
  0|false|FALSE|no|NO)
    pipeline_override_args+=(--allow-failures)
    ;;
esac

run_pipeline() {
  local subcommand="$1"
  shift
  local cmd=(
    python -m moagent.data_pipeline.cli
    "${subcommand}"
    --config "${CONFIG}"
    --base_dir "${BASE_DIR}"
    "${cell_args[@]}"
    "${pipeline_override_args[@]}"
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
