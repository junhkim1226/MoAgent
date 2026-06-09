#!/usr/bin/env bash
set -euo pipefail

# Run a structure/DTI-oriented external query from SMILES only.
#
# This mode is useful for checking compound-centric evidence. For
# transcriptomics-driven target deconvolution, prefer run_external_signature.sh
# or run_external_deseq.sh.
#
# Defaults use afatinib. For real use, override at least:
#   QUERY_ID=my_compound SMILES='...' scripts/run_smiles_dti.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export CELL_ID="${CELL_ID:-A549}"
export QUERY_ID="${QUERY_ID:-smiles_dti_query}"
export SMILES="${SMILES:-CN(C)CC=CC(=O)Nc1cc2c(Nc3ccc(F)c(Cl)c3)ncnc2cc1OC1CCOC1}"
export RUN_MODE="${RUN_MODE:-precompute}"
export RUN_NAME="${RUN_NAME:-smiles_dti_${QUERY_ID}}"
export NO_STRUCTURE="${NO_STRUCTURE:-0}"
export NO_EXPRESSION="${NO_EXPRESSION:-1}"
export NO_PATHWAY="${NO_PATHWAY:-1}"
export NO_TF="${NO_TF:-1}"
export NO_XPR="${NO_XPR:-1}"
export NO_EXPANSION="${NO_EXPANSION:-1}"

"${SCRIPT_DIR}/run_moagent.sh"
