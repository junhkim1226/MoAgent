#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

BOLTZ_ENV="${BOLTZ_ENV:-external/boltz/.venv}"
BOLTZ_DEVICE="${BOLTZ_DEVICE:-cuda}"
BOLTZ_DEVICES="${BOLTZ_DEVICES:-1}"
BOLTZ_CACHE_DIR="${BOLTZ_CACHE_DIR:-cache/boltz}"
BOLTZ_OUT_DIR="${BOLTZ_OUT_DIR:-tmp/boltz_dhfr_smoke}"
BOLTZ_RECYCLING_STEPS="${BOLTZ_RECYCLING_STEPS:-1}"
BOLTZ_DIFFUSION_SAMPLES="${BOLTZ_DIFFUSION_SAMPLES:-1}"
BOLTZ_SAMPLING_STEPS="${BOLTZ_SAMPLING_STEPS:-20}"

if [[ -x "${BOLTZ_ENV}/bin/activate" ]]; then
  # shellcheck disable=SC1090
  source "${BOLTZ_ENV}/bin/activate"
fi

if ! command -v boltz >/dev/null 2>&1; then
  cat >&2 <<MSG
boltz was not found on PATH.

Install the optional Boltz environment first:

  uv venv external/boltz/.venv --python 3.11
  source external/boltz/.venv/bin/activate
  uv pip install -U pip
  uv pip install "boltz[cuda]"

For CPU-only checks, use 'uv pip install boltz' instead.
MSG
  exit 1
fi

mkdir -p "${BOLTZ_OUT_DIR}" "${BOLTZ_CACHE_DIR}"

cat > "${BOLTZ_OUT_DIR}/input.yaml" <<'YAML'
version: 1
sequences:
  - protein:
      id: A
      sequence: MVGSLNCIVAVSQNMGIGKNGDLPWPPLRNEFRYFQRMTTTSSVEGKQNLVIMGKKTWFSIPEKNRPLKDRINIVLSRELKEPPQGAHFLSRSLDDALKLTEQPELANKVDMVWIVGGSSVYKEAMNHPGHLKLFVTRIMQDFESDTFFPEIDLEKYKLLPEYPGVLSDVQEEKGIKYKFEVYEKND
  - ligand:
      id: L
      smiles: "CN(CC1=CN=C2C(=N1)C(=NC(=N2)N)N)C3=CC=C(C=C3)C(=O)N[C@@H](CCC(=O)O)C(=O)O"
properties:
  - affinity:
      binder: L
YAML

cmd=(
  boltz predict "${BOLTZ_OUT_DIR}/input.yaml"
  --out_dir "${BOLTZ_OUT_DIR}"
  --cache "${BOLTZ_CACHE_DIR}"
  --recycling_steps "${BOLTZ_RECYCLING_STEPS}"
  --diffusion_samples "${BOLTZ_DIFFUSION_SAMPLES}"
  --sampling_steps "${BOLTZ_SAMPLING_STEPS}"
)

if [[ "${BOLTZ_DEVICE}" == "cpu" ]]; then
  cmd+=(--accelerator cpu)
else
  cmd+=(--accelerator gpu --devices "${BOLTZ_DEVICES}")
fi

echo "Running: ${cmd[*]}"
"${cmd[@]}"

echo
echo "Boltz smoke output: ${BOLTZ_OUT_DIR}"
