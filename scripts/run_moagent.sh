#!/usr/bin/env bash
set -euo pipefail

# Shared low-level MoAgent runner.
#
# Prefer scenario wrappers for normal use:
#   scripts/run_lincs_query.sh
#   scripts/run_external_signature.sh
#   scripts/run_external_deseq.sh
#   scripts/run_smiles_dti.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/_repo_env.sh"

CELL_ID="${CELL_ID:-A549}"
CELL_LOWER="$(printf '%s' "${CELL_ID}" | tr '[:upper:]' '[:lower:]')"
SAMPLE_ID="${SAMPLE_ID:-}"
QUERY_ID="${QUERY_ID:-}"
SMILES="${SMILES:-}"
EXPRESSION_FILE="${EXPRESSION_FILE:-}"
EXPRESSION_GENE_COLUMN="${EXPRESSION_GENE_COLUMN:-}"
EXPRESSION_VALUE_COLUMN="${EXPRESSION_VALUE_COLUMN:-}"
EXPRESSION_FORMAT="${EXPRESSION_FORMAT:-auto}"
EXPRESSION_SEARCH_METHOD="${EXPRESSION_SEARCH_METHOD:-auto}"
EXPRESSION_SEARCH_DIRECTION="${EXPRESSION_SEARCH_DIRECTION:-same}"
EXPRESSION_GSEA_TOP_K="${EXPRESSION_GSEA_TOP_K:-100}"
DESEQ_ALPHA="${DESEQ_ALPHA:-0.05}"
DESEQ_LFC_THRESHOLD="${DESEQ_LFC_THRESHOLD:-1.0}"
DESEQ_SCORE_COLUMN="${DESEQ_SCORE_COLUMN:-}"

RUN_MODE="${RUN_MODE:-precompute}"
DRY_RUN="${DRY_RUN:-0}"
LLM_PROVIDER="${LLM_PROVIDER:-openai}"
MODEL="${MODEL:-gpt-4o-mini}"
TEMPERATURE="${TEMPERATURE:-0.0}"
DRUG_TYPE="${DRUG_TYPE:-Protein Kinase Inhibitor}"
EXCLUDE_GENES="${EXCLUDE_GENES:-}"
MAX_REPLANS="${MAX_REPLANS:-}"
MAX_EXPANSION_ITERATIONS="${MAX_EXPANSION_ITERATIONS:-}"
REFINEMENT="${REFINEMENT:-}"
USE_BINDINGDB_ORACLE="${USE_BINDINGDB_ORACLE:-0}"
DTI_PROVIDER="${DTI_PROVIDER:-}"
SEARCH_POOL="${SEARCH_POOL:-filtered}"
BOLTZ_DEVICE="${BOLTZ_DEVICE:-cpu}"
BOLTZ_CACHE_DIR="${BOLTZ_CACHE_DIR:-}"
BOLTZ_TIMEOUT="${BOLTZ_TIMEOUT:-1800}"
BOLTZ_RECYCLING_STEPS="${BOLTZ_RECYCLING_STEPS:-3}"
BOLTZ_DIFFUSION_SAMPLES="${BOLTZ_DIFFUSION_SAMPLES:-1}"
BOLTZ_SAMPLING_STEPS="${BOLTZ_SAMPLING_STEPS:-50}"
BOLTZ_MAX_TARGETS="${BOLTZ_MAX_TARGETS:-3}"
BOLTZ_USE_MSA_SERVER="${BOLTZ_USE_MSA_SERVER:-0}"
BOLTZ_NO_POTENTIALS="${BOLTZ_NO_POTENTIALS:-0}"

case "${SEARCH_POOL}" in
  full)
    SEARCH_POOL="all"
    ;;
  split|reproduce|reproduction)
    SEARCH_POOL="benchmark"
    ;;
esac

if [[ -z "${TRAIN_SAMPLE_ID_PATH+x}" ]]; then
  if [[ "${SEARCH_POOL}" == "benchmark" ]]; then
    TRAIN_SAMPLE_ID_PATH="data/clue.io/processed/${CELL_LOWER}_train_sample_id.txt"
  else
    TRAIN_SAMPLE_ID_PATH="data/clue.io/processed/${CELL_LOWER}_search_sample_id.txt"
  fi
fi
if [[ -z "${TEST_SAMPLE_ID_PATH+x}" ]]; then
  if [[ "${SEARCH_POOL}" == "benchmark" ]]; then
    TEST_SAMPLE_ID_PATH="data/clue.io/processed/${CELL_LOWER}_test_sample_id.txt"
  else
    TEST_SAMPLE_ID_PATH=""
  fi
fi
GCTX_DIR="${GCTX_DIR:-data/clue.io}"
RUN_NAME="${RUN_NAME:-${RUN_MODE}_${CELL_LOWER}}"
LOG_DIR="${LOG_DIR:-${BASE_DIR}/log/${RUN_NAME}}"
LOGGING="${LOGGING:-1}"

if [[ -n "${NO_STRUCTURE:-}" ]]; then
  NO_STRUCTURE="${NO_STRUCTURE}"
elif [[ -n "${SMILES}" ]]; then
  NO_STRUCTURE="0"
else
  NO_STRUCTURE="1"
fi
NO_EXPANSION="${NO_EXPANSION:-0}"
NO_EXPRESSION="${NO_EXPRESSION:-0}"
NO_PATHWAY="${NO_PATHWAY:-0}"
NO_TF="${NO_TF:-0}"
NO_KG="${NO_KG:-0}"
NO_DTI="${NO_DTI:-0}"
NO_XPR="${NO_XPR:-0}"

NEO4J_URL="${NEO4J_URL:-bolt://localhost:7687}"
NEO4J_USER="${NEO4J_USER:-neo4j}"

resolve_base_path() {
  local path_value="$1"
  if [[ "${path_value}" = /* ]]; then
    printf '%s\n' "${path_value}"
  else
    printf '%s\n' "${BASE_DIR}/${path_value}"
  fi
}

missing=()
require_path() {
  local path_value="$1"
  local abs_path
  abs_path="$(resolve_base_path "${path_value}")"
  if [[ ! -e "${abs_path}" ]]; then
    missing+=("${abs_path}")
  fi
}

require_path "${TRAIN_SAMPLE_ID_PATH}"
if [[ -n "${TEST_SAMPLE_ID_PATH}" ]]; then
  require_path "${TEST_SAMPLE_ID_PATH}"
fi
require_path "data/clue.io/geneinfo_beta.txt"
require_path "data/drug_target.json"
require_path "data/kg/collectri_grn.csv"
require_path "data/kg/progeny_network.csv"
require_path "data/kg/hallmark_network.csv"
require_path "data/chembl/chembl_target.tsv"
require_path "data/uniprot/gene_symbol_to_uniprot_name.tsv"

gctx_abs="$(resolve_base_path "${GCTX_DIR}")"
for gctx_name in \
  level4_beta_trt_cp_n1805898x12328.gctx \
  level4_beta_trt_xpr_n420583x12328.gctx \
  level4_beta_trt_sh_n453175x12328.gctx
do
  if [[ ! -e "${gctx_abs}/${gctx_name}" ]]; then
    missing+=("${gctx_abs}/${gctx_name}")
  fi
done

if [[ "${#missing[@]}" -gt 0 ]]; then
  echo "Missing required repo-local data files:" >&2
  printf '  %s\n' "${missing[@]}" >&2
  echo >&2
  echo "For processed metadata, run:" >&2
  echo "  CELL=${CELL_ID} SEARCH_POOL=${SEARCH_POOL} scripts/process_data.sh" >&2
  if [[ "${DRY_RUN}" != "1" ]]; then
    exit 1
  fi
  echo "DRY_RUN=1, continuing to print the command only." >&2
fi

if [[ -z "${QUERY_ID}" && -z "${SAMPLE_ID}" ]]; then
  sample_pool_abs="$(resolve_base_path "${TRAIN_SAMPLE_ID_PATH}")"
  if [[ -f "${sample_pool_abs}" ]]; then
    SAMPLE_ID="$(awk -F '\t' 'NR > 1 && $1 != "" { print $1; exit }' "${sample_pool_abs}")"
  fi
  SAMPLE_ID="${SAMPLE_ID:-REP.A022_A549_24H_X2_B25:G01}"
fi

if [[ "${RUN_MODE}" == "full" ]]; then
  case "${LLM_PROVIDER}" in
    openai)
      if [[ -z "${OPENAI_API_KEY:-}" ]]; then
        echo "RUN_MODE=full with LLM_PROVIDER=openai requires OPENAI_API_KEY." >&2
        exit 1
      fi
      ;;
    google)
      if [[ -z "${GOOGLE_API_KEY:-}" ]]; then
        echo "RUN_MODE=full with LLM_PROVIDER=google requires GOOGLE_API_KEY." >&2
        exit 1
      fi
      ;;
    bizrouter)
      if [[ -z "${BIZROUTER_API_KEY:-}" ]]; then
        echo "RUN_MODE=full with LLM_PROVIDER=bizrouter requires BIZROUTER_API_KEY." >&2
        exit 1
      fi
      ;;
    *)
      echo "LLM_PROVIDER must be one of: openai, google, bizrouter (got: ${LLM_PROVIDER})" >&2
      exit 1
      ;;
  esac
elif [[ "${RUN_MODE}" != "precompute" ]]; then
  echo "RUN_MODE must be 'precompute' or 'full' (got: ${RUN_MODE})" >&2
  exit 1
fi

mkdir -p "${LOG_DIR}"

read -r -a exclude_gene_args <<< "${EXCLUDE_GENES}"

cmd=(
  python -m moagent.moagent
  --cell_id "${CELL_ID}"
  --base_dir "${BASE_DIR}"
  --train_sample_id_path "${TRAIN_SAMPLE_ID_PATH}"
  --gctx_dir "${GCTX_DIR}"
  --llm_provider "${LLM_PROVIDER}"
  --model "${MODEL}"
  --temperature "${TEMPERATURE}"
  --drug_type "${DRUG_TYPE}"
  --neo4j_url "${NEO4J_URL}"
  --neo4j_user "${NEO4J_USER}"
  --log_dir "${LOG_DIR}"
)

if [[ -n "${TEST_SAMPLE_ID_PATH}" ]]; then
  cmd+=(--test_sample_id_path "${TEST_SAMPLE_ID_PATH}")
fi

if [[ -n "${QUERY_ID}" ]]; then
  cmd+=(--query-id "${QUERY_ID}")
else
  cmd+=(--sample_id "${SAMPLE_ID}")
fi
if [[ -n "${SMILES}" ]]; then
  cmd+=(--smiles "${SMILES}")
fi
if [[ -n "${EXPRESSION_FILE}" ]]; then
  cmd+=(--expression-file "${EXPRESSION_FILE}")
fi
if [[ -n "${EXPRESSION_GENE_COLUMN}" ]]; then
  cmd+=(--expression-gene-column "${EXPRESSION_GENE_COLUMN}")
fi
if [[ -n "${EXPRESSION_VALUE_COLUMN}" ]]; then
  cmd+=(--expression-value-column "${EXPRESSION_VALUE_COLUMN}")
fi
if [[ -n "${EXPRESSION_FILE}" ]]; then
  cmd+=(
    --expression-format "${EXPRESSION_FORMAT}"
    --expression-search-method "${EXPRESSION_SEARCH_METHOD}"
    --expression-search-direction "${EXPRESSION_SEARCH_DIRECTION}"
    --expression-gsea-top-k "${EXPRESSION_GSEA_TOP_K}"
    --deseq-alpha "${DESEQ_ALPHA}"
    --deseq-lfc-threshold "${DESEQ_LFC_THRESHOLD}"
  )
fi
if [[ -n "${DESEQ_SCORE_COLUMN}" ]]; then
  cmd+=(--deseq-score-column "${DESEQ_SCORE_COLUMN}")
fi

if [[ "${LOGGING}" == "1" ]]; then
  cmd+=(--logging)
fi
if [[ "${RUN_MODE}" == "precompute" ]]; then
  cmd+=(--precompute-only)
fi
if [[ "${NO_STRUCTURE}" == "1" ]]; then
  cmd+=(--no-structure)
fi
if [[ "${NO_EXPANSION}" == "1" ]]; then
  cmd+=(--no-expansion)
fi
if [[ "${NO_EXPRESSION}" == "1" ]]; then
  cmd+=(--no-expression)
fi
if [[ "${NO_PATHWAY}" == "1" ]]; then
  cmd+=(--no-pathway)
fi
if [[ "${NO_TF}" == "1" ]]; then
  cmd+=(--no-tf)
fi
if [[ "${NO_KG}" == "1" ]]; then
  cmd+=(--no-kg)
fi
if [[ "${NO_DTI}" == "1" ]]; then
  cmd+=(--no-dti)
fi
if [[ "${NO_XPR}" == "1" ]]; then
  cmd+=(--no-xpr)
fi
if [[ "${USE_BINDINGDB_ORACLE}" == "1" ]]; then
  cmd+=(--use-bindingdb-oracle)
fi
if [[ -n "${DTI_PROVIDER}" ]]; then
  cmd+=(--dti-provider "${DTI_PROVIDER}")
fi
if [[ "${DTI_PROVIDER}" == "boltz" ]]; then
  cmd+=(
    --boltz-device "${BOLTZ_DEVICE}"
    --boltz-timeout "${BOLTZ_TIMEOUT}"
    --boltz-recycling-steps "${BOLTZ_RECYCLING_STEPS}"
    --boltz-diffusion-samples "${BOLTZ_DIFFUSION_SAMPLES}"
    --boltz-sampling-steps "${BOLTZ_SAMPLING_STEPS}"
    --boltz-max-targets "${BOLTZ_MAX_TARGETS}"
  )
  if [[ -n "${BOLTZ_CACHE_DIR}" ]]; then
    cmd+=(--boltz-cache-dir "${BOLTZ_CACHE_DIR}")
  fi
  if [[ "${BOLTZ_USE_MSA_SERVER}" == "1" ]]; then
    cmd+=(--boltz-use-msa-server)
  fi
  if [[ "${BOLTZ_NO_POTENTIALS}" == "1" ]]; then
    cmd+=(--boltz-no-potentials)
  fi
fi
if [[ -n "${REFINEMENT}" ]]; then
  cmd+=(--refinement "${REFINEMENT}")
fi
if [[ -n "${MAX_REPLANS}" ]]; then
  cmd+=(--max_replans "${MAX_REPLANS}")
fi
if [[ -n "${MAX_EXPANSION_ITERATIONS}" ]]; then
  cmd+=(--max-expansion-iterations "${MAX_EXPANSION_ITERATIONS}")
fi
if [[ "${#exclude_gene_args[@]}" -gt 0 ]]; then
  cmd+=(--exclude-genes "${exclude_gene_args[@]}")
fi
if [[ -n "${DEEPDTAGEN_PYTHON:-}" ]]; then
  cmd+=(--dti_python "${DEEPDTAGEN_PYTHON}")
fi
if [[ -n "${DTI_ASSETS_DIR:-}" ]]; then
  cmd+=(--dti_assets_dir "${DTI_ASSETS_DIR}")
fi
if [[ -n "${EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  extra_args=( ${EXTRA_ARGS} )
  cmd+=("${extra_args[@]}")
fi

moagent_print_runtime
echo "Run mode: ${RUN_MODE}"
echo "Search pool: ${SEARCH_POOL}"
echo "DTI provider: ${DTI_PROVIDER:-$([[ "${USE_BINDINGDB_ORACLE}" == "1" ]] && echo bindingdb || echo deepdta)}"
if [[ -n "${QUERY_ID}" ]]; then
  echo "Query ID: ${QUERY_ID}"
  echo "Expression file: ${EXPRESSION_FILE:-<none>}"
  if [[ -n "${EXPRESSION_FILE}" ]]; then
    echo "Expression format/search: ${EXPRESSION_FORMAT}/${EXPRESSION_SEARCH_METHOD}"
  fi
  echo "SMILES provided: $([[ -n "${SMILES}" ]] && echo yes || echo no)"
else
  echo "Sample ID: ${SAMPLE_ID}"
fi
echo "Cell ID: ${CELL_ID}"
echo "Log dir: ${LOG_DIR}"
moagent_print_command "${cmd[@]}"

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "DRY_RUN=1, not executing."
  exit 0
fi

"${cmd[@]}"
