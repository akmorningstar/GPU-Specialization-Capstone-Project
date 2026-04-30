#!/usr/bin/env bash
set -euo pipefail

python3 -m src.gpu_fft_image_pipeline.main \
  --input input \
  --output output \
  --log logs/execution_log.csv \
  --operation all \
  --generate-count 256 \
  --width 256 \
  --height 256 \
  --cutoff-ratio 0.12 \
  --strength 0.65
