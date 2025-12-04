#!/usr/bin/env bash
# scripts/run.sh
# End-to-end pipeline:
# 1) (optional) create venv + install deps
# 2) download EuroSAT RGB
# 3) generate fuzzy labels (3 classes)
# 4) train ResNet18 on fuzzy labels

set -euo pipefail

# --- Config (you can tweak these) ---
PYTHON_BIN="${PYTHON_BIN:-python3}"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${PROJECT_ROOT}/data"
RAW_DIR="${DATA_ROOT}/raw/EuroSAT_RGB"
PROC_DIR="${DATA_ROOT}/processed"
OUT_DIR="${PROJECT_ROOT}/outputs/run_eurosat_fuzzy"
IMAGE_SIZE="${IMAGE_SIZE:-64}"
EPOCHS="${EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-4}"
SPLIT="${SPLIT:-0.7,0.15,0.15}"
SEED="${SEED:-42}"
USE_VENV="${USE_VENV:-0}"          # 1=create .venv and install, 0=use system python
DOWNLOAD="${DOWNLOAD:-1}"          # 1=download dataset if not present
PRETRAINED="${PRETRAINED:-0}"      # 1=use torchvision pretrained weights (update model.yaml accordingly)

# EuroSAT RGB (2750 per class) mirror – Official EuroSAT is hosted on Zenodo
EUROSAT_URL="https://madm.dfki.de/files/sentinel/EuroSAT.zip"

usage() {
  cat <<EOF
Usage: $(basename "$0") [stage]
Stages:
  all           run everything (default)
  deps          create venv (if USE_VENV=1) and install requirements
  download      fetch EuroSAT RGB to data/raw/EuroSAT_RGB
  fuzzy         compute features + fuzzy labels and split CSVs
  train         train ResNet18 on fuzzy labels
Env vars you can override:
  PYTHON_BIN, USE_VENV, DOWNLOAD, IMAGE_SIZE, EPOCHS, BATCH_SIZE, NUM_WORKERS, SPLIT, SEED, PRETRAINED
Examples:
  USE_VENV=0 $(basename "$0") all
  IMAGE_SIZE=96 EPOCHS=30 $(basename "$0") train
EOF
}

stage="${1:-all}"

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT"

ensure_dirs() {
  mkdir -p "$DATA_ROOT/raw" "$PROC_DIR" "$OUT_DIR" "configs" "scripts"
}

stage_deps() {
  ensure_dirs
  if [[ "$USE_VENV" == "1" ]]; then
    if [[ ! -d ".venv" ]]; then
      "$PYTHON_BIN" -m venv .venv
    fi
    # shellcheck disable=SC1091
    source .venv/bin/activate
    pip install --upgrade pip
  fi
  pip install -r requirements.txt
}

stage_download() {
  ensure_dirs
  if [[ -d "$RAW_DIR" && -n "$(ls -A "$RAW_DIR" 2>/dev/null || true)" ]]; then
    echo "[download] Found existing EuroSAT at $RAW_DIR"
    return
  fi

  TMP_ZIP="${DATA_ROOT}/EuroSAT.zip"
  echo "[download] Fetching EuroSAT from: $EUROSAT_URL"
  if command -v wget >/dev/null 2>&1; then
    wget -O "$TMP_ZIP" "$EUROSAT_URL"
  elif command -v curl >/dev/null 2>&1; then
    curl -L -o "$TMP_ZIP" "$EUROSAT_URL"
  else
    echo "Error: wget or curl required to download dataset." >&2
    exit 1
  fi

  echo "[download] Unzipping..."
  unzip -q "$TMP_ZIP" -d "${DATA_ROOT}"
  rm -f "$TMP_ZIP"

  # The zip typically extracts to "2750/" with class folders; normalize to EuroSAT_RGB/
  if [[ -d "${DATA_ROOT}/2750" ]]; then
    mv "${DATA_ROOT}/2750" "$RAW_DIR"
  elif [[ -d "${DATA_ROOT}/EuroSAT_RGB" ]]; then
    mv "${DATA_ROOT}/EuroSAT_RGB" "$RAW_DIR"
  fi

  if [[ ! -d "$RAW_DIR" ]]; then
    echo "Error: Could not find class folders after unzip." >&2
    exit 1
  fi
  echo "[download] Dataset ready at: $RAW_DIR"
}

stage_fuzzy() {
  ensure_dirs
  # Write default fuzzy config if not present
  if [[ ! -f "configs/fuzzy.yaml" ]]; then
    echo "[fuzzy] Writing default configs/fuzzy.yaml"
    $PYTHON_BIN -m src.fuzzy.membership write-default --out configs/fuzzy.yaml
  fi

  echo "[fuzzy] Generating features + fuzzy labels..."
  $PYTHON_BIN -m src.label_fuzzy \
    --input_dir "$RAW_DIR" \
    --out_dir "$PROC_DIR" \
    --image_size "$IMAGE_SIZE" \
    --config configs/fuzzy.yaml \
    --split "$SPLIT" \
    --seed "$SEED"

  # Create a data config that points to fuzzy CSVs
  cat > configs/data_fuzzy.yaml <<YAML
root: ${RAW_DIR}
batch_size: ${BATCH_SIZE}
num_workers: ${NUM_WORKERS}
image_size: ${IMAGE_SIZE}
split: [${SPLIT}]
seed: ${SEED}
fuzzy_csv_train: ${PROC_DIR}/fuzzy_train.csv
fuzzy_csv_val:   ${PROC_DIR}/fuzzy_val.csv
fuzzy_csv_test:  ${PROC_DIR}/fuzzy_test.csv
YAML

  # Create/overwrite model config with requested epochs, pretrained flag, and out_dir
  cat > configs/model.yaml <<YAML
device: cuda
num_classes: 3
pretrained: $( [[ "$PRETRAINED" == "1" ]] && echo "true" || echo "false" )
freeze_backbone: false
dropout: 0.1
in_channels: 3
epochs: ${EPOCHS}
lr: 0.001
weight_decay: 0.0001
early_stop_patience: 8
out_dir: ${OUT_DIR}
YAML

  echo "[fuzzy] Wrote configs/data_fuzzy.yaml and updated configs/model.yaml"
}

stage_train() {
  ensure_dirs
  if [[ ! -f "configs/data_fuzzy.yaml" ]]; then
    echo "Error: configs/data_fuzzy.yaml not found. Run 'fuzzy' stage first." >&2
    exit 1
  fi
  echo "[train] Starting training..."
  $PYTHON_BIN -m src.train \
    --data_config configs/data_fuzzy.yaml \
    --model_config configs/model.yaml
  echo "[train] Finished. Artifacts in: $OUT_DIR"
}

case "$stage" in
  all)
    stage_deps
    if [[ "$DOWNLOAD" == "1" ]]; then
      stage_download
    fi
    stage_fuzzy
    stage_train
    ;;
  deps) stage_deps ;;
  download) stage_download ;;
  fuzzy) stage_fuzzy ;;
  train) stage_train ;;
  -h|--help|help) usage ;;
  *)
    echo "Unknown stage: $stage" >&2
    usage
    exit 1
    ;;
esac
