#!/usr/bin/env bash
# scripts/run_kmeans.sh
# Train KNN classifier on EuroSAT dataset

set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${PROJECT_ROOT}/data"
RAW_DIR="${DATA_ROOT}/raw/EuroSAT_RGB"

# Ensure PYTHONPATH
export PYTHONPATH="${PROJECT_ROOT}"

# Make sure you have your venv setup, this installs the requirements if they are missing
if [[ "${INSTALL_DEPS:-0}" == "1" ]]; then
  pip install -r "${PROJECT_ROOT}/requirements.txt"
fi

# Downloads the dataset if its missing
if [[ ! -d "$RAW_DIR" || -z "$(ls -A "$RAW_DIR" 2>/dev/null || true)" ]]; then
  echo "[download] EuroSAT not found, fetching..."
  EUROSAT_URL="https://madm.dfki.de/files/sentinel/EuroSAT.zip"
  mkdir -p "${DATA_ROOT}"
  TMP_ZIP="${DATA_ROOT}/EuroSAT.zip"
  if command -v wget >/dev/null 2>&1; then
    wget -O "$TMP_ZIP" "$EUROSAT_URL"
  else
    curl -L -o "$TMP_ZIP" "$EUROSAT_URL"
  fi
  unzip -q "$TMP_ZIP" -d "${DATA_ROOT}"
  rm -f "$TMP_ZIP"
  if [[ -d "${DATA_ROOT}/2750" ]]; then
    mv "${DATA_ROOT}/2750" "$RAW_DIR"
  elif [[ -d "${DATA_ROOT}/EuroSAT_RGB" ]]; then
    mv "${DATA_ROOT}/EuroSAT_RGB" "$RAW_DIR"
  fi
fi

# Trains the K-means classifier
echo ""
echo "=========================================="
echo "Training K-means Clustering"
echo "=========================================="
${PYTHON_BIN} -m src.train_kmeans \
  --data_dir "${RAW_DIR}" \
  --output_dir "${PROJECT_ROOT}/outputs/run_kmeans" \
  --config "${PROJECT_ROOT}/configs/model_kmeans.yaml" \
  --image_size 64 \
  --split "0.7,0.15,0.15" \
  --seed 42

echo ""
echo "[done] K-means clustering complete. Results in outputs/run_kmeans"
