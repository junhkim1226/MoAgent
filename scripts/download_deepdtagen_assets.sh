#!/usr/bin/env bash
set -euo pipefail

# Download or stage optional DeepDTAGen pretrained weights/tokenizers/data.
#
# The pretrained model archive is hosted by the upstream DeepDTAGen project on
# Google Drive. This script can use `gdown`, `python -m gdown`, or `uvx gdown`.
# A local archive/directory can also be supplied through
# DEEPDTAGEN_PRETRAINED_ARCHIVE.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEEPDTAGEN_DIR="${DEEPDTAGEN_DIR:-${REPO_ROOT}/external/codes/DeepDTAGen}"
ASSETS_DIR="${DTI_ASSETS_DIR:-${REPO_ROOT}/external/assets/DeepDTAGen}"
DOWNLOAD_DIR="${DOWNLOAD_DIR:-${REPO_ROOT}/tmp/deepdtagen_downloads}"
EXTRACT_DIR="${EXTRACT_DIR:-${DOWNLOAD_DIR}/pretrained_models_extracted}"
PRETRAINED_FILE_ID="${DEEPDTAGEN_PRETRAINED_FILE_ID:-1p7cnV2CVgI2gD34EsnzwdfDlTEOPKd7y}"
PRETRAINED_URL="${DEEPDTAGEN_PRETRAINED_URL:-https://drive.google.com/file/d/${PRETRAINED_FILE_ID}/view?usp=drive_link}"
ARCHIVE_PATH="${DEEPDTAGEN_PRETRAINED_ARCHIVE:-}"
REQUIRED_MODELS=(
  deepdtagen_model_bindingdb.pth
  deepdtagen_model_davis.pth
  deepdtagen_model_kiba.pth
)
REQUIRED_TOKENIZERS=(
  bindingdb_tokenizer.pkl
  kiba_tokenizer.pkl
)

echo "DeepDTAGen assets"
echo "  Repo root: ${REPO_ROOT}"
echo "  Source dir: ${DEEPDTAGEN_DIR}"
echo "  Assets dir: ${ASSETS_DIR}"

if [[ ! -d "${DEEPDTAGEN_DIR}" ]]; then
  echo "Initializing DeepDTAGen submodule..."
  git -C "${REPO_ROOT}" submodule update --init --recursive external/codes/DeepDTAGen
fi

prepare_assets_dir() {
  mkdir -p "$(dirname "${ASSETS_DIR}")"

  if [[ -L "${ASSETS_DIR}" ]]; then
    local link_target
    link_target="$(readlink -f "${ASSETS_DIR}" 2>/dev/null || readlink "${ASSETS_DIR}")"
    echo "Replacing DeepDTAGen asset symlink with a local directory..."
    echo "  Previous target: ${link_target}"
    rm "${ASSETS_DIR}"
    mkdir -p "${ASSETS_DIR}"
    if [[ -d "${link_target}" ]]; then
      cp -a "${link_target}/." "${ASSETS_DIR}/"
    fi
  fi

  mkdir -p "${ASSETS_DIR}/models" "${ASSETS_DIR}/data"
}

prepare_assets_dir
mkdir -p "${DOWNLOAD_DIR}" "${EXTRACT_DIR}"

copy_deepdtagen_data() {
  local source_data_dir="${DEEPDTAGEN_DIR}/data"
  local source_path
  local relative_path
  local target_path
  if [[ ! -d "${source_data_dir}" ]]; then
    echo "DeepDTAGen data directory not found: ${source_data_dir}" >&2
    return
  fi

  echo "Copying DeepDTAGen data files into external assets..."
  while IFS= read -r source_path; do
    relative_path="${source_path#${source_data_dir}/}"
    target_path="${ASSETS_DIR}/data/${relative_path}"
    mkdir -p "$(dirname "${target_path}")"
    rm -f "${target_path}"
    cp -L "${source_path}" "${target_path}"
  done < <(find "${source_data_dir}" -type f | sort)
}

download_with_gdown() {
  local output_path="$1"
  if command -v gdown >/dev/null 2>&1; then
    gdown --fuzzy "${PRETRAINED_URL}" -O "${output_path}"
  elif python -m gdown --version >/dev/null 2>&1; then
    python -m gdown --fuzzy "${PRETRAINED_URL}" -O "${output_path}"
  elif command -v uvx >/dev/null 2>&1; then
    uvx --from gdown gdown --fuzzy "${PRETRAINED_URL}" -O "${output_path}"
  else
    cat >&2 <<EOF
gdown is required to download the upstream Google Drive archive.

Install it in your active MoAgent environment:
  uv pip install gdown

or:
  python -m pip install gdown

Or download the archive manually from:
  ${PRETRAINED_URL}

Then rerun with:
  DEEPDTAGEN_PRETRAINED_ARCHIVE=/path/to/archive scripts/download_deepdtagen_assets.sh
EOF
    exit 1
  fi
}

missing_required_models() {
  local missing=()
  local model_name
  for model_name in "${REQUIRED_MODELS[@]}"; do
    if [[ ! -s "${ASSETS_DIR}/models/${model_name}" ]]; then
      missing+=("${model_name}")
    fi
  done

  if [[ "${#missing[@]}" -gt 0 ]]; then
    printf '%s\n' "${missing[@]}"
  fi
}

extract_archive() {
  local archive="$1"
  local out_dir="$2"
  rm -rf "${out_dir}"
  mkdir -p "${out_dir}"

  if [[ -d "${archive}" ]]; then
    cp -a "${archive}/." "${out_dir}/"
    return
  fi

  if unzip -tq "${archive}" >/dev/null 2>&1; then
    unzip -q "${archive}" -d "${out_dir}"
  elif tar -tf "${archive}" >/dev/null 2>&1; then
    tar -xf "${archive}" -C "${out_dir}"
  elif command -v unar >/dev/null 2>&1; then
    unar -quiet -o "${out_dir}" "${archive}"
  elif command -v 7z >/dev/null 2>&1; then
    7z x "-o${out_dir}" "${archive}" >/dev/null
  elif command -v unrar >/dev/null 2>&1; then
    unrar x -idq "${archive}" "${out_dir}/"
  else
    cat >&2 <<EOF
Could not extract archive: ${archive}

Install one extractor for the archive type, for example:
  unzip, tar, unar, 7z, or unrar
EOF
    exit 1
  fi
}

copy_deepdtagen_data

mapfile -t missing_models < <(missing_required_models)
staged_model_archive=0

if [[ -n "${ARCHIVE_PATH}" || "${#missing_models[@]}" -gt 0 ]]; then
  if [[ -z "${ARCHIVE_PATH}" ]]; then
    ARCHIVE_PATH="${DOWNLOAD_DIR}/deepdtagen_pretrained_models"
    if [[ ! -s "${ARCHIVE_PATH}" ]]; then
      echo "Downloading DeepDTAGen pretrained models from Google Drive..."
      download_with_gdown "${ARCHIVE_PATH}"
    else
      echo "Using existing download: ${ARCHIVE_PATH}"
    fi
  fi

  echo "Extracting/staging assets from: ${ARCHIVE_PATH}"
  extract_archive "${ARCHIVE_PATH}" "${EXTRACT_DIR}"
  staged_model_archive=1
else
  echo "Required model weights already exist; skipping model download."
fi

echo "Copying model weights..."
model_count=0
if [[ "${staged_model_archive}" == "1" ]]; then
  while IFS= read -r model_path; do
    if [[ ! -s "${model_path}" ]]; then
      echo "Skipping empty model file: ${model_path}" >&2
      continue
    fi
    model_file="$(basename "${model_path}")"
    for required_model in "${REQUIRED_MODELS[@]}"; do
      if [[ "${model_file}" == "${required_model}" ]]; then
        rm -f "${ASSETS_DIR}/models/${model_file}"
        cp -L "${model_path}" "${ASSETS_DIR}/models/${model_file}"
        model_count=$((model_count + 1))
      fi
    done
  done < <(find "${EXTRACT_DIR}" -type f -name 'deepdtagen_model_*.pth' | sort)
else
  echo "  No model archive staged in this run; keeping existing model weights."
fi

echo "Copying tokenizers..."
tokenizer_count=0
while IFS= read -r tokenizer_path; do
  tokenizer_file="$(basename "${tokenizer_path}")"
  rm -f "${ASSETS_DIR}/data/${tokenizer_file}"
  cp -L "${tokenizer_path}" "${ASSETS_DIR}/data/${tokenizer_file}"
  tokenizer_count=$((tokenizer_count + 1))
done < <(
  {
    find "${EXTRACT_DIR}" -type f -name '*_tokenizer.pkl'
    find "${DEEPDTAGEN_DIR}/data" -type f -name '*_tokenizer.pkl' 2>/dev/null
  } | sort -u
)

echo "  Models copied: ${model_count}"
echo "  Tokenizers copied: ${tokenizer_count}"

missing=()
for model_name in "${REQUIRED_MODELS[@]}"; do
  required_path="${ASSETS_DIR}/models/${model_name}"
  if [[ ! -s "${required_path}" ]]; then
    missing+=("${required_path}")
  fi
done
for tokenizer_name in "${REQUIRED_TOKENIZERS[@]}"; do
  required_path="${ASSETS_DIR}/data/${tokenizer_name}"
  if [[ ! -s "${required_path}" ]]; then
    missing+=("${required_path}")
  fi
done

if [[ "${#missing[@]}" -gt 0 ]]; then
  echo "Missing required DeepDTAGen assets after staging:" >&2
  printf '  %s\n' "${missing[@]}" >&2
  exit 1
fi

echo
echo "DeepDTAGen assets ready under ${ASSETS_DIR}"
echo "Run: scripts/smoke_deepdta.sh"
