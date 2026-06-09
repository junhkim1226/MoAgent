#!/usr/bin/env bash
set -euo pipefail

# Build an external-query expression CSV from one real LINCS GCTX sample, then
# run a lightweight MoAgent smoke test against that generated file.
#
# Examples:
#   MOAGENT_VENV=tmp/public-release-venv scripts/smoke_external_query_from_gctx.sh
#   SAMPLE_ID=ERAM001_A549_24H_X2_B21:N18 scripts/smoke_external_query_from_gctx.sh
#   FULL_EVIDENCE=1 scripts/smoke_external_query_from_gctx.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/_repo_env.sh"

CELL_ID="${CELL_ID:-A549}"
CELL_LOWER="$(printf '%s' "${CELL_ID}" | tr '[:upper:]' '[:lower:]')"
SPLIT="${SPLIT:-test}"
GCTX_DIR="${GCTX_DIR:-data/clue.io}"
OUT_DIR="${OUT_DIR:-${BASE_DIR}/tmp/external_query_from_gctx}"
RUN_SMOKE="${RUN_SMOKE:-1}"
FULL_EVIDENCE="${FULL_EVIDENCE:-0}"

resolve_base_path() {
  local path_value="$1"
  if [[ "${path_value}" = /* ]]; then
    printf '%s\n' "${path_value}"
  else
    printf '%s\n' "${BASE_DIR}/${path_value}"
  fi
}

SAMPLE_ID_PATH="${SAMPLE_ID_PATH:-data/clue.io/processed/${CELL_LOWER}_${SPLIT}_sample_id.txt}"
INSTINFO_PATH="${INSTINFO_PATH:-data/clue.io/processed/${CELL_LOWER}_cp_instinfo_${SPLIT}.txt}"
GENEINFO_PATH="${GENEINFO_PATH:-data/clue.io/geneinfo_beta.txt}"
GCTX_PATH="${GCTX_PATH:-${GCTX_DIR}/level4_beta_trt_cp_n1805898x12328.gctx}"

sample_id_path_abs="$(resolve_base_path "${SAMPLE_ID_PATH}")"
instinfo_path_abs="$(resolve_base_path "${INSTINFO_PATH}")"
geneinfo_path_abs="$(resolve_base_path "${GENEINFO_PATH}")"
gctx_path_abs="$(resolve_base_path "${GCTX_PATH}")"

missing=()
for required_path in \
  "${sample_id_path_abs}" \
  "${instinfo_path_abs}" \
  "${geneinfo_path_abs}" \
  "${gctx_path_abs}"
do
  if [[ ! -e "${required_path}" ]]; then
    missing+=("${required_path}")
  fi
done

if [[ "${#missing[@]}" -gt 0 ]]; then
  echo "Missing required files for GCTX external-query smoke test:" >&2
  printf '  %s\n' "${missing[@]}" >&2
  exit 1
fi

if [[ -z "${SAMPLE_ID:-}" ]]; then
  SAMPLE_ID="$(awk 'NR > 1 && NF { print; exit }' "${sample_id_path_abs}")"
fi
if [[ -z "${SAMPLE_ID}" ]]; then
  echo "Could not choose a sample ID from ${sample_id_path_abs}" >&2
  exit 1
fi

sample_slug="$(printf '%s' "${SAMPLE_ID}" | tr -c 'A-Za-z0-9_.-' '_')"
mkdir -p "${OUT_DIR}"

EXPRESSION_FILE="${EXPRESSION_FILE:-${OUT_DIR}/${sample_slug}_expression.csv}"
METADATA_FILE="${METADATA_FILE:-${OUT_DIR}/${sample_slug}_metadata.json}"
SMILES_FILE="${OUT_DIR}/${sample_slug}_smiles.txt"
QUERY_ID="${QUERY_ID:-gctx_${sample_slug}}"

python - "${SAMPLE_ID}" "${gctx_path_abs}" "${geneinfo_path_abs}" \
  "${instinfo_path_abs}" "${EXPRESSION_FILE}" "${METADATA_FILE}" \
  "${SMILES_FILE}" <<'PY'
import json
import sys
from pathlib import Path

import pandas as pd
from cmapPy.pandasGEXpress.parse import parse

sample_id, gctx_path, geneinfo_path, instinfo_path, expression_file, metadata_file, smiles_file = sys.argv[1:]

gctx = parse(gctx_path, cid=[sample_id])
vector = gctx.data_df.iloc[:, 0]
vector.index = vector.index.astype(str)

gene_info = pd.read_csv(
    geneinfo_path,
    sep="\t",
    usecols=["gene_id", "gene_symbol"],
)
gene_info["gene_id"] = gene_info["gene_id"].astype(str)
symbol_map = gene_info.set_index("gene_id")["gene_symbol"].to_dict()

expression = pd.DataFrame(
    {
        "gene_symbol": [symbol_map.get(gene_id, gene_id) for gene_id in vector.index],
        "z_score": pd.to_numeric(vector.values, errors="coerce"),
    }
).dropna(subset=["z_score"])
Path(expression_file).parent.mkdir(parents=True, exist_ok=True)
expression.to_csv(expression_file, index=False)

metadata = {
    "source": "LINCS level4_beta_trt_cp GCTX",
    "sample_id": sample_id,
    "gctx_path": gctx_path,
    "expression_file": expression_file,
    "n_genes": int(len(expression)),
}
smiles = ""
inst = pd.read_csv(instinfo_path, sep="\t")
row = inst.loc[inst["sample_id"] == sample_id]
if not row.empty:
    row = row.iloc[0]
    for key in [
        "pert_id",
        "cmap_name",
        "pert_type",
        "cell_iname",
        "pert_dose",
        "pert_dose_unit",
        "pert_time",
        "pert_time_unit",
        "smiles",
    ]:
        value = row.get(key)
        if pd.notna(value):
            metadata[key] = str(value)
    smiles = str(row.get("smiles") or "")

Path(metadata_file).write_text(json.dumps(metadata, indent=2) + "\n")
Path(smiles_file).write_text(smiles + "\n")

print(f"Wrote expression CSV: {expression_file}")
print(f"Wrote metadata JSON: {metadata_file}")
print(f"Genes: {len(expression)}")
if smiles:
    print("SMILES: found in processed instinfo")
else:
    print("SMILES: not found")
PY

EXTRACTED_SMILES="$(tr -d '\n' < "${SMILES_FILE}")"
SMILES="${SMILES:-${EXTRACTED_SMILES}}"
if [[ -z "${SMILES}" ]]; then
  echo "Could not resolve SMILES for ${SAMPLE_ID}. Set SMILES explicitly for this external-query smoke test." >&2
  exit 1
fi

echo
echo "External query fixture"
echo "  Sample ID: ${SAMPLE_ID}"
echo "  Query ID: ${QUERY_ID}"
echo "  Expression file: ${EXPRESSION_FILE}"
echo "  Metadata file: ${METADATA_FILE}"
echo "  SMILES provided: $([[ -n "${SMILES}" ]] && echo yes || echo no)"

if [[ "${RUN_SMOKE}" != "1" ]]; then
  echo "RUN_SMOKE=${RUN_SMOKE}; skipping MoAgent smoke run."
  exit 0
fi

export QUERY_ID
export SMILES
export EXPRESSION_FILE
export CELL_ID
export GCTX_DIR
export RUN_MODE="${RUN_MODE:-precompute}"
export RUN_NAME="${RUN_NAME:-external_gctx_smoke_${CELL_LOWER}}"
export LOG_DIR="${LOG_DIR:-${OUT_DIR}/log}"

if [[ "${FULL_EVIDENCE}" == "1" ]]; then
  export NO_STRUCTURE="${NO_STRUCTURE:-0}"
  export NO_EXPRESSION="${NO_EXPRESSION:-0}"
  export NO_PATHWAY="${NO_PATHWAY:-0}"
  export NO_TF="${NO_TF:-0}"
else
  export NO_STRUCTURE="${NO_STRUCTURE:-1}"
  export NO_EXPRESSION="${NO_EXPRESSION:-1}"
  export NO_PATHWAY="${NO_PATHWAY:-1}"
  export NO_TF="${NO_TF:-1}"
fi

export NO_KG="${NO_KG:-1}"
export NO_DTI="${NO_DTI:-1}"
export NO_XPR="${NO_XPR:-1}"
export NO_EXPANSION="${NO_EXPANSION:-1}"

echo
echo "Running MoAgent external-query smoke test..."
"${SCRIPT_DIR}/run_external_signature.sh"
