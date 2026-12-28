#!/usr/bin/env bash
# Download the 4 open-source ONNX models into ~/.cache/noramlmanga/models
# and (when onnx + onnxconverter_common are available) compile static FP16 Apple Neural Engine variants.
set -euo pipefail

ROOT="$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)"
OUT_DIR="${1:-$HOME/.cache/noramlmanga/models}"
mkdir -p "$OUT_DIR" "$OUT_DIR/coreml_cache"

echo "Downloading NoramlManga ONNX models into $OUT_DIR ..."

curl -fL --retry 3 -o "$OUT_DIR/anime_dbrating_mnv3.onnx" \
  "https://huggingface.co/deepghs/anime_dbrating/resolve/main/mobilenetv3_large_100_v0_ls0.2/model.onnx"

curl -fL --retry 3 -o "$OUT_DIR/booru_yolov8s_aa11.onnx" \
  "https://huggingface.co/deepghs/booru_yolo/resolve/main/yolov8s_aa11/model.onnx"

curl -fL --retry 3 -o "$OUT_DIR/manga109_yolo11n.onnx" \
  "https://huggingface.co/deepghs/manga109_yolo/resolve/main/v2023.12.07_n_yv11/model.onnx"

curl -fL --retry 3 -o "$OUT_DIR/ogkalu_bubble_v4s_int8.onnx" \
  "https://huggingface.co/ogkalu/comic-text-and-bubble-detector/resolve/main/detector-v4-s_int8.onnx"

if [ "$(uname -s)" = "Darwin" ] && [ -f "$ROOT/scripts/prepare_ane_models.py" ]; then
  if python3 -c "import onnx, onnxconverter_common, onnxruntime" 2>/dev/null; then
    echo "Building static FP16 Apple Neural Engine variants (~1-13 ms inference)..."
    python3 "$ROOT/scripts/prepare_ane_models.py" --src-dir "$OUT_DIR" --dst-dir "$OUT_DIR" || true
  else
    echo "Note: install 'onnx onnxconverter-common onnxruntime' in Python to build 15x faster static FP16 ANE models."
  fi
fi

ls -lh "$OUT_DIR"/*.onnx
echo "Done."
