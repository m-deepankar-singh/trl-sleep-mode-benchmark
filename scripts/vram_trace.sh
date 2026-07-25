#!/bin/bash
# Sample GPU memory at 10Hz while a GRPO run is going.
#
# 10Hz matters: steps take ~1.2s, so a 1Hz sampler cannot resolve within-step
# oscillation at all (Nyquist). At 100ms you can see the sawtooth -- VRAM
# climbing when vLLM wakes and generates, dropping when it sleeps for the
# optimizer step. One tooth = one training step; each rising edge is a wake.
#
# usage: ./vram_trace.sh out.csv
OUT="${1:-/tmp/vram_trace.csv}"
nvidia-smi --query-gpu=memory.used,utilization.gpu \
  --format=csv,noheader,nounits -lms 100 > "$OUT"
