#!/usr/bin/env bash
set -euo pipefail

# Lightweight smoke test for DESeq2-style external expression input.
#
# Default mode validates parsing and DEG extraction without scanning the large
# LINCS GCTX matrices. Set FULL_EVIDENCE=1 to also run GSEA expression search,
# pathway, and TF evidence against the configured local LINCS data.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

export CELL_ID="${CELL_ID:-A549}"
export QUERY_ID="${QUERY_ID:-afatinib_pseudo_deseq}"
export SMILES="${SMILES:-CN(C)CC=CC(=O)Nc1cc2c(Nc3ccc(F)c(Cl)c3)ncnc2cc1OC1CCOC1}"
export EXPRESSION_FILE="${EXPRESSION_FILE:-examples/external_query/afatinib_a549_pseudo_deseq.csv}"
export EXPRESSION_FORMAT="${EXPRESSION_FORMAT:-deseq}"
export EXPRESSION_SEARCH_METHOD="${EXPRESSION_SEARCH_METHOD:-gsea}"
export DESEQ_ALPHA="${DESEQ_ALPHA:-0.05}"
export DESEQ_LFC_THRESHOLD="${DESEQ_LFC_THRESHOLD:-1.0}"
export RUN_MODE="${RUN_MODE:-precompute}"
export RUN_NAME="${RUN_NAME:-external_deseq_smoke}"
export NO_STRUCTURE="${NO_STRUCTURE:-1}"
export NO_KG="${NO_KG:-1}"
export NO_DTI="${NO_DTI:-1}"
export NO_XPR="${NO_XPR:-1}"
export NO_EXPANSION="${NO_EXPANSION:-1}"

if [[ -z "${SEARCH_POOL:-}" ]]; then
  CELL_LOWER="$(printf '%s' "${CELL_ID}" | tr '[:upper:]' '[:lower:]')"
  if [[ -f "${REPO_ROOT}/data/clue.io/processed/${CELL_LOWER}_search_sample_id.txt" ]]; then
    export SEARCH_POOL="filtered"
  elif [[ -f "${REPO_ROOT}/data/clue.io/processed/${CELL_LOWER}_train_sample_id.txt" ]]; then
    export SEARCH_POOL="benchmark"
  fi
fi

if [[ "${FULL_EVIDENCE:-0}" == "1" ]]; then
  export NO_EXPRESSION="${NO_EXPRESSION:-0}"
  export NO_PATHWAY="${NO_PATHWAY:-0}"
  export NO_TF="${NO_TF:-0}"
else
  export NO_EXPRESSION="${NO_EXPRESSION:-1}"
  export NO_PATHWAY="${NO_PATHWAY:-1}"
  export NO_TF="${NO_TF:-1}"
fi

"${SCRIPT_DIR}/run_external_deseq.sh"
