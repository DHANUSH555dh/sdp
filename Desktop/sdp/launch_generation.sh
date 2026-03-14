#!/bin/bash
# Launch synthetic volume generation with optimized V2 models
# Usage: bash launch_generation.sh [n_samples] [modality] [guidance] [ddim_steps]

N_SAMPLES=${1:-30}
MODALITY=${2:-CT}
GUIDANCE=${3:-5.0}
DDIM_STEPS=${4:-50}

echo "════════════════════════════════════════════════════════════════"
echo "Synthetic Volume Generation — Optimized V2 Models"
echo "════════════════════════════════════════════════════════════════"
echo "Parameters:"
echo "  n_samples:   $N_SAMPLES"
echo "  modality:    $MODALITY"
echo "  guidance:    $GUIDANCE"
echo "  ddim_steps:  $DDIM_STEPS"
echo "════════════════════════════════════════════════════════════════"
echo ""

# Prevent macOS sleep
caffeinate -i /Users/dhanushg/Desktop/sdp/.venv/bin/python /Users/dhanushg/Desktop/sdp/generate_synthetic_v2.py \
    --n_samples $N_SAMPLES \
    --modality $MODALITY \
    --guidance $GUIDANCE \
    --ddim_steps $DDIM_STEPS \
    --seed 42
