#!/bin/bash
#SBATCH --job-name=phase2
#SBATCH --partition=aa100
#SBATCH --qos=gpu-testing
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --time=01:00:00
#SBATCH --output=phase2-%j.log
#
# Login node (needs internet, no GPU):   bash run_phase2.sh data
# GPU session:                           bash run_phase2.sh test | train TASK | eval TASK | all | random
#   TASK is intent, sql or summary
set -eo pipefail

SIF=${SIF:-/projects/viko1211/vllm-085.sif}
MODEL_ROOT=${MODEL_ROOT:-/projects/viko1211/hf/hub/models--Qwen--Qwen2.5-1.5B-Instruct}
MODEL_DIR=${MODEL_DIR:-$MODEL_ROOT/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306}
RANDOM_DIR=${RANDOM_DIR:-/scratch/alpine/viko1211/multilora/random-adapters}

CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[ -f "$CODE/model.py" ] || CODE=$SLURM_SUBMIT_DIR
cd "$CODE"
[ -f lora.py ] || { echo "lora.py not found in $CODE"; exit 1; }

py() {
  PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    apptainer exec --nv --bind "$CODE" --bind "$MODEL_ROOT:$MODEL_ROOT:ro" $EXTRA_BIND --pwd "$CODE" "$SIF" python3 -u "$@"
}
need_data() { [ -f "data/$1/train.jsonl" ] || { echo "no data for '$1': run 'bash run_phase2.sh data' on a login node first"; exit 1; }; }

case "${1:-all}" in
  data)   python3 prepare_data.py ;;
  test)   py test_model.py; py test_lora.py; py test_lora.py --model "$MODEL_DIR" ;;
  train)  need_data "$2"; py train.py --model "$MODEL_DIR" --task "$2" "${@:3}" ;;
  eval)   py evaluate.py --model "$MODEL_DIR" --task "$2" "${@:3}" ;;
  all)    for t in intent sql summary; do need_data $t; done
          for t in intent sql summary; do
            py train.py --model "$MODEL_DIR" --task $t; py evaluate.py --model "$MODEL_DIR" --task $t
          done ;;
  random) mkdir -p "$RANDOM_DIR"; EXTRA_BIND="--bind $RANDOM_DIR"
          py make_random.py --model "$MODEL_DIR" --out "$RANDOM_DIR" "${@:2}" ;;
  *)      echo "usage: bash run_phase2.sh data | test | train TASK | eval TASK | all | random"; exit 1 ;;
esac
