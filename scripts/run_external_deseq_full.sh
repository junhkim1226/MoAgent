#!/usr/bin/env bash
set -euo pipefail

# One-shot end-to-end MoAgent run for an external DESeq2-style query.
#
# Defaults use the tracked toy DESeq table plus an example afatinib SMILES so
# structure and DTI evidence can run too. For real use, override at least:
#
#   QUERY_ID=my_query \
#   SMILES='...' \
#   EXPRESSION_FILE=results/deseq2_table.csv \
#   scripts/run_external_deseq_full.sh
#
# Preview the exact command without running:
#
#   DRY_RUN=1 scripts/run_external_deseq_full.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

export CELL_ID="${CELL_ID:-A549}"
export QUERY_ID="${QUERY_ID:-afatinib_pseudo_deseq_full}"
export SMILES="${SMILES:-CN(C)CC=CC(=O)Nc1cc2c(Nc3ccc(F)c(Cl)c3)ncnc2cc1OC1CCOC1}"
export EXPRESSION_FILE="${EXPRESSION_FILE:-examples/external_query/afatinib_a549_pseudo_deseq.csv}"
export EXPRESSION_FORMAT="${EXPRESSION_FORMAT:-deseq}"
export EXPRESSION_SEARCH_METHOD="${EXPRESSION_SEARCH_METHOD:-auto}"
export EXPRESSION_SEARCH_DIRECTION="${EXPRESSION_SEARCH_DIRECTION:-same}"
export DESEQ_ALPHA="${DESEQ_ALPHA:-0.05}"
export DESEQ_LFC_THRESHOLD="${DESEQ_LFC_THRESHOLD:-1.0}"

export RUN_MODE="${RUN_MODE:-full}"
export RUN_NAME="${RUN_NAME:-external_deseq_full_$(date +%Y%m%d_%H%M%S)}"
export LLM_PROVIDER="${LLM_PROVIDER:-openai}"
export MODEL="${MODEL:-gpt-4o-mini}"
export DRUG_TYPE="${DRUG_TYPE:-Protein Kinase Inhibitor}"

# Keep the full workflow bounded for a first real run. Override these for the
# manuscript/default iterative setting.
export MAX_REPLANS="${MAX_REPLANS:-1}"
export MAX_EXPANSION_ITERATIONS="${MAX_EXPANSION_ITERATIONS:-1}"

# Enable every evidence stream by default. Missing optional resources are handled
# by MoAgent where possible; set any of these to 1 to disable that stream.
export NO_STRUCTURE="${NO_STRUCTURE:-0}"
export NO_EXPRESSION="${NO_EXPRESSION:-0}"
export NO_PATHWAY="${NO_PATHWAY:-0}"
export NO_TF="${NO_TF:-0}"
export NO_KG="${NO_KG:-0}"
export NO_DTI="${NO_DTI:-0}"
export NO_XPR="${NO_XPR:-0}"
export NO_EXPANSION="${NO_EXPANSION:-0}"

# One DTI provider per run. Use DTI_PROVIDER=bindingdb for a lightweight API
# oracle, DTI_PROVIDER=deepdta for local DeepDTAGen, or DTI_PROVIDER=boltz for
# structure-based affinity evidence.
export DTI_PROVIDER="${DTI_PROVIDER:-deepdta}"
export BOLTZ_MAX_TARGETS="${BOLTZ_MAX_TARGETS:-3}"

if [[ -z "${SEARCH_POOL:-}" ]]; then
  CELL_LOWER="$(printf '%s' "${CELL_ID}" | tr '[:upper:]' '[:lower:]')"
  if [[ -f "${REPO_ROOT}/data/clue.io/processed/${CELL_LOWER}_search_sample_id.txt" ]]; then
    export SEARCH_POOL="filtered"
  elif [[ -f "${REPO_ROOT}/data/clue.io/processed/${CELL_LOWER}_train_sample_id.txt" ]]; then
    export SEARCH_POOL="benchmark"
  fi
fi

"${SCRIPT_DIR}/run_external_deseq.sh"
