#!/usr/bin/env bash
set -euo pipefail

# Run MoAgent on an external DESeq2-style bulk RNA-seq differential-expression
# table paired with a compound SMILES.
#
# Required for real use:
#   QUERY_ID=my_rnaseq_query SMILES='...' EXPRESSION_FILE=results/deseq2.csv \
#     scripts/run_external_deseq.sh
#
# Defaults use the tracked pseudo-DESeq afatinib example.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export CELL_ID="${CELL_ID:-A549}"
export QUERY_ID="${QUERY_ID:-afatinib_pseudo_deseq}"
export SMILES="${SMILES:-CN(C)CC=CC(=O)Nc1cc2c(Nc3ccc(F)c(Cl)c3)ncnc2cc1OC1CCOC1}"
export EXPRESSION_FILE="${EXPRESSION_FILE:-examples/external_query/afatinib_a549_pseudo_deseq.csv}"
export EXPRESSION_FORMAT="${EXPRESSION_FORMAT:-deseq}"
export EXPRESSION_SEARCH_METHOD="${EXPRESSION_SEARCH_METHOD:-gsea}"
export DESEQ_ALPHA="${DESEQ_ALPHA:-0.05}"
export DESEQ_LFC_THRESHOLD="${DESEQ_LFC_THRESHOLD:-1.0}"
export RUN_MODE="${RUN_MODE:-precompute}"
export RUN_NAME="${RUN_NAME:-external_deseq_${QUERY_ID}}"

"${SCRIPT_DIR}/run_moagent.sh"
