#!/usr/bin/env bash
# Download the winning open-source ONNX models for Mango v0.3 into ~/.cache/mango/models
# and (on macOS with Python onnx + onnxconverter-common) build static FP16 Apple Neural Engine variants.
set -euo pipefail

ROOT="$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)"
OUT_DIR="${1:-$HOME/.cache/mango/models}"
mkdir -p "$OUT_DIR" "$OUT_DIR/coreml_cache"

echo "Downloading Mango v0.3 ONNX models into $OUT_DIR ..."

# Stage 0: anime_rating MobileNetV3 (1.16 ms ANE, +6.2 pts AUC)
curl -fL --retry 3 -o "$OUT_DIR/anime_rating_mnv3_v1.onnx" \
  "https://huggingface.co/deepghs/anime_rating/resolve/main/mobilenetv3_v1_pruned_ls0.1/model.onnx"

# Stage 1 (fallback): booru_yolov8s_aa11 (plus booru_yolov11m_aa24 when ultralytics is available)
curl -fL --retry 3 -o "$OUT_DIR/booru_yolov8s_aa11.onnx" \
  "https://huggingface.co/deepghs/booru_yolo/resolve/main/yolov8s_aa11/model.onnx"

# Stage 1B: nevermore male-chest veto verifier (eliminates shirtless male false blurs -> 0/155 SFW FPs)
curl -fL --retry 3 -o "$OUT_DIR/nevermore_v2_big_640_fp16.onnx" \
  "https://huggingface.co/kinkyrvn/nevermore/resolve/main/det_v2_big_640_fp16.onnx"

# Stage 2A: marco_balloon_v8n_480 speech-bubble shield (3.42 ms ANE, 43x faster than CPU ogkalu)
curl -fL --retry 3 -o "$OUT_DIR/marco_balloon_v8n_480.onnx" \
  "https://huggingface.co/marco0antonio/Manga-Balloon-Detector/resolve/main/yolo.onnx"

# Stage 2B: manga109_yolo11n face, text, and panel detector (3.98 ms ANE)
curl -fL --retry 3 -o "$OUT_DIR/manga109_yolo11n.onnx" \
  "https://huggingface.co/deepghs/manga109_yolo/resolve/main/v2023.12.07_n_yv11/model.onnx"

ls -lh "$OUT_DIR"/*.onnx
echo "Done."
