#!/usr/bin/env bash
set -euo pipefail

DEST="${1:-${NORAMLMANGA_MODELS:-$HOME/.cache/noramlmanga/models}}"
mkdir -p "$DEST"

fetch() {
  local out="$1"
  local url="$2"
  if [ -s "$DEST/$out" ]; then
    echo "ok (cached): $DEST/$out"
    return
  fi
  echo "downloading $out ..."
  curl -fL --progress-bar "$url" -o "$DEST/$out.tmp"
  mv "$DEST/$out.tmp" "$DEST/$out"
}

fetch "anime_dbrating_mnv3.onnx" \
  "https://huggingface.co/deepghs/anime_dbrating/resolve/main/mobilenetv3_large_100_v0_ls0.2/model.onnx"

fetch "booru_yolov8s_aa11.onnx" \
  "https://huggingface.co/deepghs/booru_yolo/resolve/main/yolov8s_aa11/model.onnx"

fetch "manga109_yolo11n.onnx" \
  "https://huggingface.co/deepghs/manga109_yolo/resolve/main/v2023.12.07_n_yv11/model.onnx"

fetch "ogkalu_bubble_v4s_int8.onnx" \
  "https://huggingface.co/ogkalu/comic-text-and-bubble-detector/resolve/main/detector-v4-s_int8.onnx"

echo "All models ready in $DEST (~82 MB total)."
