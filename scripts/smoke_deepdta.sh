#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

# Lightweight DeepDTAGen smoke test.
#
# This checks only one compound-target pair and avoids running the full MoAgent
# workflow. It expects DeepDTAGen source code and assets under external/.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/_repo_env.sh"

DEEPDTAGEN_DIR="${DEEPDTAGEN_DIR:-${BASE_DIR}/external/codes/DeepDTAGen}"
DTI_ASSETS_DIR="${DTI_ASSETS_DIR:-${BASE_DIR}/external/assets/DeepDTAGen}"
DEEPDTAGEN_PYTHON="${DEEPDTAGEN_PYTHON:-${DEEPDTAGEN_DIR}/.venv/bin/python}"
DTI_MODEL="${DTI_MODEL:-bindingdb}"
DTI_DEVICE="${DTI_DEVICE:-cpu}"
TARGET="${TARGET:-EGFR}"
COMPOUND_NAME="${COMPOUND_NAME:-afatinib_smoke}"
SMILES="${SMILES:-CN(C)CC=CC(=O)Nc1cc2c(Nc3ccc(F)c(Cl)c3)ncnc2cc1OC1CCOC1}"
OUT_DIR="${OUT_DIR:-${BASE_DIR}/tmp/deepdta_smoke}"

missing=()
for required_path in \
  "${DEEPDTAGEN_PYTHON}" \
  "${DEEPDTAGEN_DIR}/DEMO/required_files_for_demo/demo_utils.py" \
  "${DEEPDTAGEN_DIR}/DEMO/required_files_for_demo/model_aff.py" \
  "${DTI_ASSETS_DIR}/models/deepdtagen_model_${DTI_MODEL}.pth"
do
  if [[ ! -e "${required_path}" ]]; then
    missing+=("${required_path}")
  fi
done

if [[ ! -e "${DTI_ASSETS_DIR}/tokenizers/${DTI_MODEL}_tokenizer.pkl" && ! -e "${DTI_ASSETS_DIR}/data/${DTI_MODEL}_tokenizer.pkl" ]]; then
  missing+=("${DTI_ASSETS_DIR}/{tokenizers,data}/${DTI_MODEL}_tokenizer.pkl")
fi

if [[ "${#missing[@]}" -gt 0 ]]; then
  echo "Missing DeepDTAGen files:" >&2
  printf '  %s\n' "${missing[@]}" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"

echo "DeepDTAGen smoke test"
echo "  DeepDTAGen source: ${DEEPDTAGEN_DIR}"
echo "  DeepDTAGen python: ${DEEPDTAGEN_PYTHON}"
echo "  Assets dir: ${DTI_ASSETS_DIR}"
echo "  Model: ${DTI_MODEL}"
echo "  Device: ${DTI_DEVICE}"
echo "  Pair: ${COMPOUND_NAME} x ${TARGET}"

python - "${BASE_DIR}" "${DEEPDTAGEN_PYTHON}" "${DTI_ASSETS_DIR}" "${DTI_MODEL}" "${DTI_DEVICE}" "${SMILES}" "${TARGET}" "${COMPOUND_NAME}" "${OUT_DIR}" <<'PY'
import json
import sys
from pathlib import Path

from moagent.dti_toolkit import DTIExternalRunner

base_dir, python_path, assets_dir, model_name, device, smiles, target, compound_name, out_dir = sys.argv[1:]
base = Path(base_dir)

runner = DTIExternalRunner(
    base_dir=str(base),
    python_path=python_path,
    script_path=str(base / "src/moagent/dti_toolkit.py"),
    model_name=model_name,
    device=device,
    assets_dir=assets_dir,
    cache_dir=out_dir,
    verbose=False,
    timeout=300,
)
predictions, payload = runner.predict(
    smiles=smiles,
    targets=[target],
    compound_name=compound_name,
    output_dir=out_dir,
    output_tag=f"{compound_name}_{target}".lower(),
)

summary = payload.get("summary", {}) if payload else {}
errors = payload.get("errors", {}) if payload else {}
print("predictions =", json.dumps(predictions or {}, sort_keys=True))
print("summary =", json.dumps(summary, sort_keys=True))
print("errors =", json.dumps(errors, sort_keys=True))

if not predictions or target not in predictions:
    raise SystemExit("DeepDTAGen smoke test failed: no prediction returned")
PY
