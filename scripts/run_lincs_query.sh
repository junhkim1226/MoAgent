#!/usr/bin/env bash
set -euo pipefail

# Run MoAgent on a LINCS/CLUE sample_id.
#
# The sample metadata resolves both the Level 4 expression signature and the
# canonical compound SMILES. Use scripts/run_external_signature.sh or
# scripts/run_external_deseq.sh for user-provided expression files.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

unset QUERY_ID
unset SMILES
unset EXPRESSION_FILE
unset EXPRESSION_GENE_COLUMN
unset EXPRESSION_VALUE_COLUMN
unset DESEQ_SCORE_COLUMN

CELL_ID="${CELL_ID:-A549}"
CELL_LOWER="$(printf '%s' "${CELL_ID}" | tr '[:upper:]' '[:lower:]')"
export RUN_NAME="${RUN_NAME:-lincs_${CELL_LOWER}}"

"${SCRIPT_DIR}/run_moagent.sh"
