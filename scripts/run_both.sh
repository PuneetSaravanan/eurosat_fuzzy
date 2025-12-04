#!/usr/bin/env bash
# scripts/run_both.sh
# Train baseline (manual 10→3) and fuzzy, then produce a side-by-side comparison.

set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${PROJECT_ROOT}/data"
RAW_DIR="${DATA_ROOT}/raw/EuroSAT_RGB"
PROC_DIR="${DATA_ROOT}/processed"

# Ensure PYTHONPATH so `python -m src.*` works when called from anywhere
export PYTHONPATH="${PROJECT_ROOT}"

# 0) Optional deps (assumes your conda env is active)
if [[ "${INSTALL_DEPS:-0}" == "1" ]]; then
  pip install -r "${PROJECT_ROOT}/requirements.txt"
fi

# 1) Download dataset if missing (same logic as run.sh)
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

# 2) Baseline config (manual 10→3). Uses existing configs/data.yaml.
if [[ ! -f "${PROJECT_ROOT}/configs/data.yaml" ]]; then
  cat > "${PROJECT_ROOT}/configs/data.yaml" <<YAML
root: ${RAW_DIR}
batch_size: 64
num_workers: 4
image_size: 64
split: [0.7, 0.15, 0.15]
seed: 42
YAML
fi

# 3) Fuzzy labels and config if missing
mkdir -p "${PROC_DIR}"
if [[ ! -f "${PROJECT_ROOT}/configs/fuzzy.yaml" ]]; then
  ${PYTHON_BIN} -m src.fuzzy.membership write-default --out "${PROJECT_ROOT}/configs/fuzzy.yaml"
fi
# Generate fuzzy labels (features + predictions + split CSVs)
${PYTHON_BIN} -m src.label_fuzzy \
  --input_dir "${RAW_DIR}" \
  --out_dir   "${PROC_DIR}" \
  --image_size 64 \
  --config "${PROJECT_ROOT}/configs/fuzzy.yaml" \
  --split "0.7,0.15,0.15" \
  --seed 42

# Fuzzy data config
cat > "${PROJECT_ROOT}/configs/data_fuzzy.yaml" <<YAML
root: ${RAW_DIR}
batch_size: 64
num_workers: 4
image_size: 64
split: [0.7, 0.15, 0.15]
seed: 42
fuzzy_csv_train: ${PROC_DIR}/fuzzy_train.csv
fuzzy_csv_val:   ${PROC_DIR}/fuzzy_val.csv
fuzzy_csv_test:  ${PROC_DIR}/fuzzy_test.csv
YAML

# 4) Ensure model configs exist
[[ -f "${PROJECT_ROOT}/configs/model_baseline.yaml" ]] || cat > "${PROJECT_ROOT}/configs/model_baseline.yaml" <<YAML
$(cat "${PROJECT_ROOT}/configs/model_baseline.yaml" 2>/dev/null || echo "device: cpu\nnum_classes: 3\nepochs: 20\nout_dir: outputs/run_baseline")
YAML

[[ -f "${PROJECT_ROOT}/configs/model_fuzzy.yaml" ]] || cat > "${PROJECT_ROOT}/configs/model_fuzzy.yaml" <<YAML
$(cat "${PROJECT_ROOT}/configs/model_fuzzy.yaml" 2>/dev/null || echo "device: cpu\nnum_classes: 3\nepochs: 20\nout_dir: outputs/run_fuzzy")
YAML

# 5) Train baseline
${PYTHON_BIN} -m src.train \
  --data_config  "${PROJECT_ROOT}/configs/data.yaml" \
  --model_config "${PROJECT_ROOT}/configs/model_baseline.yaml"

# 6) Train fuzzy
${PYTHON_BIN} -m src.train \
  --data_config  "${PROJECT_ROOT}/configs/data_fuzzy.yaml" \
  --model_config "${PROJECT_ROOT}/configs/model_fuzzy.yaml"

# 7) Compare runs
${PYTHON_BIN} -m src.compare_runs \
  --baseline_dir "${PROJECT_ROOT}/outputs/run_baseline" \
  --fuzzy_dir    "${PROJECT_ROOT}/outputs/run_fuzzy" \
  --out_dir      "${PROJECT_ROOT}/outputs/compare"

echo "[done] Compared results in outputs/compare"
