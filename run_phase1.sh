#!/bin/bash
#SBATCH --job-name=phase1
#SBATCH --partition=aa100
#SBATCH --qos=gpu-testing
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --time=00:30:00
#SBATCH --output=phase1-%j.log
#
# Inside a GPU session:   bash run_phase1.sh test | chat "your question" | bench | compare | all
# As a batch job:         sbatch run_phase1.sh
set -eo pipefail

SIF=${SIF:-/projects/viko1211/vllm-085.sif}
MODEL_ROOT=${MODEL_ROOT:-/projects/viko1211/hf/hub/models--Qwen--Qwen2.5-1.5B-Instruct}
MODEL_DIR=${MODEL_DIR:-$MODEL_ROOT/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306}

# sbatch runs a copy of this file from another folder, so fall back to where it was submitted
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[ -f "$CODE/model.py" ] || CODE=$SLURM_SUBMIT_DIR
cd "$CODE"
[ -f model.py ] || { echo "model.py not found in $CODE"; exit 1; }
[ -f "$SIF" ] || { echo "image not found: $SIF"; exit 1; }
[ -f "$MODEL_DIR/config.json" ] || { echo "model not found: $MODEL_DIR"; exit 1; }

# The image and the model are only read. The whole model folder is mounted because the
# snapshot files are links into its blobs/ folder.
py() {
  PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    apptainer exec --nv --bind "$CODE" --bind "$MODEL_ROOT:$MODEL_ROOT:ro" --pwd "$CODE" "$SIF" python3 -u "$@"
}

case "${1:-all}" in
  test)  py test_model.py; py test_model.py --model "$MODEL_DIR" ;;
  chat)  py generate.py --model "$MODEL_DIR" --prompt "${2:-Explain what a GPU does in two sentences.}" ;;
  bench) py bench.py --model "$MODEL_DIR" "${@:2}" ;;     # extra options go to bench.py
  all)   nvidia-smi -L; py test_model.py; py test_model.py --model "$MODEL_DIR"
         py generate.py --model "$MODEL_DIR"; py bench.py --model "$MODEL_DIR" ;;
  compare)   # is copying K and V what makes each extra request expensive?
         for attn in copy fold; do for prompt in 64 512; do
           py bench.py --model "$MODEL_DIR" --decode-only --attn $attn --decode-prompt $prompt \
              --out results/decode_${attn}_${prompt}.json
         done; done ;;
  *)     echo "usage: bash run_phase1.sh test | chat \"question\" | bench | compare | all"; exit 1 ;;
esac
