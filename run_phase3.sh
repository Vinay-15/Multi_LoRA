#!/bin/bash
#SBATCH --job-name=phase3
#SBATCH --partition=aa100
#SBATCH --qos=gpu-testing
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --time=01:00:00
#SBATCH --output=phase3-%j.log
#
# In a GPU session:   bash run_phase3.sh test | demo | bench | all
set -eo pipefail

SIF=${SIF:-/projects/viko1211/vllm-085.sif}
MODEL_ROOT=${MODEL_ROOT:-/projects/viko1211/hf/hub/models--Qwen--Qwen2.5-1.5B-Instruct}
MODEL_DIR=${MODEL_DIR:-$MODEL_ROOT/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306}
RANDOM_DIR=${RANDOM_DIR:-/scratch/alpine/viko1211/multilora/random-adapters}

CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[ -f "$CODE/model.py" ] || CODE=$SLURM_SUBMIT_DIR
cd "$CODE"
[ -f multi.py ] || { echo "multi.py not found in $CODE"; exit 1; }
[ -f lora.py ]  || { echo "lora.py not found in $CODE: Phase 3 needs the Phase 1 and 2 files next to it"; exit 1; }
mkdir -p "$RANDOM_DIR"

py() {
  PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
    apptainer exec --nv --bind "$CODE" --bind "$MODEL_ROOT:$MODEL_ROOT:ro" --bind "$RANDOM_DIR" \
      --pwd "$CODE" "$SIF" python3 -u "$@"
}
need_trained() {
  for t in intent sql summary; do
    [ -f "adapters/$t/adapter_model.safetensors" ] || { echo "adapters/$t is missing: run 'bash run_phase2.sh train $t' first"; exit 1; }
  done
}
run_test()  { need_trained; py test_multi.py; py test_multi.py --model "$MODEL_DIR"; }
run_demo()  { need_trained; py demo_multi.py --model "$MODEL_DIR" "$@"; }
run_bench() {
  # 32 random adapters at each rank, about 0.8 GB on scratch, made once
  [ -f "$RANDOM_DIR/r64-031/adapter_config.json" ] || py make_random.py --model "$MODEL_DIR" --out "$RANDOM_DIR"
  py bench_multi.py --model "$MODEL_DIR" --random "$RANDOM_DIR" "$@"
}

case "${1:-all}" in
  test)  run_test ;;
  demo)  run_demo "${@:2}" ;;
  bench) run_bench "${@:2}" ;;
  all)   run_test; run_demo; run_bench ;;
  *)     echo "usage: bash run_phase3.sh test | demo | bench | all"; exit 1 ;;
esac
