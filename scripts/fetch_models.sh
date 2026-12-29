#!/usr/bin/env bash
# Download Mango's open-source ONNX detection models into ~/.cache/mango/models.
set -euo pipefail

OUT_DIR="${1:-${XDG_CACHE_HOME:-$HOME/.cache}/mango/models}"
mkdir -p "$OUT_DIR" "$OUT_DIR/coreml_cache"

echo "Downloading Mango ONNX models into $OUT_DIR ..."

# Stage 0: Fast page gatekeeper (anime_rating MobileNetV3)
curl -fL --retry 3 -o "$OUT_DIR/anime_rating_mnv3_v1_384.onnx" \
  "https://huggingface.co/deepghs/anime_rating/resolve/main/mobilenetv3_v1_pruned_ls0.1/model.onnx"

# Stage 1: Explicit anatomy detector (booru_yolov8s_aa11)
curl -fL --retry 3 -o "$OUT_DIR/booru_yolov8s_aa11.onnx" \
  "https://huggingface.co/deepghs/booru_yolo/resolve/main/yolov8s_aa11/model.onnx"

# Stage 1B: Male-chest veto verifier (prevents false blurs on shirtless male characters)
curl -fL --retry 3 -o "$OUT_DIR/nevermore_v2_big_640.onnx" \
  "https://huggingface.co/kinkyrvn/nevermore/resolve/main/det_v2_big/det_v2_big_640.onnx"

# Stage 2A: Speech-bubble shield (keeps dialogue sharp and readable)
curl -fL --retry 3 -o "$OUT_DIR/marco_balloon_v8n_480.onnx" \
  "https://huggingface.co/marco0antonio/Manga-Balloon-Detector/resolve/main/yolo.onnx"

# Stage 2B: Face, text, and panel detector (protects character faces and small text)
curl -fL --retry 3 -o "$OUT_DIR/manga109_yolo11n.onnx" \
  "https://huggingface.co/deepghs/manga109_yolo/resolve/main/v2023.12.07_n_yv11/model.onnx"

ls -lh "$OUT_DIR"/*.onnx
echo "Done. Models are ready in $OUT_DIR"
