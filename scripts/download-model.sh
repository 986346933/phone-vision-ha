#!/usr/bin/env bash
set -euo pipefail
mkdir -p models
URL="https://huggingface.co/Xenova/yolov8-pose-onnx/resolve/main/yolov8n-pose.onnx"
OUT="models/yolov8n-pose.onnx"
echo "Downloading yolov8n-pose.onnx (~12.9 MB)..."
curl -fL --progress-bar -o "$OUT" "$URL"
echo "Done: $OUT"
