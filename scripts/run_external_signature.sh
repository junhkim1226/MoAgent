#!/usr/bin/env bash
set -euo pipefail

# Run MoAgent on an external LINCS-like signed expression signature.
#
# Required for real use:
#   QUERY_ID=my_query SMILES='...' EXPRESSION_FILE=signature.csv \
#     scripts/run_external_signature.sh
#
# Defaults use the tracked afatinib example.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export CELL_ID="${CELL_ID:-A549}"
export QUERY_ID="${QUERY_ID:-afatinib_example}"
export SMILES="${SMILES:-CN(C)CC=CC(=O)Nc1cc2c(Nc3ccc(F)c(Cl)c3)ncnc2cc1OC1CCOC1}"
export EXPRESSION_FILE="${EXPRESSION_FILE:-examples/external_query/afatinib_a549_expression.csv}"
export EXPRESSION_FORMAT="${EXPRESSION_FORMAT:-zscore}"
export EXPRESSION_SEARCH_METHOD="${EXPRESSION_SEARCH_METHOD:-auto}"
export RUN_MODE="${RUN_MODE:-precompute}"
export RUN_NAME="${RUN_NAME:-external_signature_${QUERY_ID}}"

"${SCRIPT_DIR}/run_moagent.sh"
