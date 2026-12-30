#!/bin/bash
#SBATCH --job-name=phase4
#SBATCH --partition=aa100
#SBATCH --qos=gpu-testing
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --time=01:00:00
#SBATCH --output=phase4-%j.log
#
# In a GPU session:   bash run_phase4.sh test | watch | demo | bench | all
set -eo pipefail

SIF=${SIF:-/projects/viko1211/vllm-085.sif}
MODEL_ROOT=${MODEL_ROOT:-/projects/viko1211/hf/hub/models--Qwen--Qwen2.5-1.5B-Instruct}
MODEL_DIR=${MODEL_DIR:-$MODEL_ROOT/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306}

CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[ -f "$CODE/model.py" ] || CODE=$SLURM_SUBMIT_DIR
cd "$CODE"
for f in engine.py multi.py lora.py train.py; do
  [ -f $f ] || { echo "$f not found in $CODE: Phase 4 needs the files from Phases 1 to 3 next to it"; exit 1; }
done
for t in intent sql summary; do
  [ -f "adapters/$t/adapter_model.safetensors" ] || { echo "adapters/$t is missing: run 'bash run_phase2.sh train $t' first"; exit 1; }
  [ -f "data/$t/eval.jsonl" ] || { echo "data/$t is missing: run 'bash run_phase2.sh data' on a login node first"; exit 1; }
done

py() {
  PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
    apptainer exec --nv --bind "$CODE" --bind "$MODEL_ROOT:$MODEL_ROOT:ro" --pwd "$CODE" "$SIF" python3 -u "$@"
}

case "${1:-all}" in
  test)  py test_model.py; py test_engine.py; py test_engine.py --model "$MODEL_DIR" ;;
  watch) py watch_engine.py --model "$MODEL_DIR" "${@:2}" ;;      # add --static to compare
  demo)  py loadgen.py demo --model "$MODEL_DIR" "${@:2}" ;;
  bench) py loadgen.py bench --model "$MODEL_DIR" "${@:2}" ;;
  all)   py test_model.py; py test_engine.py; py test_engine.py --model "$MODEL_DIR"
         py loadgen.py demo --model "$MODEL_DIR"; py loadgen.py bench --model "$MODEL_DIR" ;;
  *)     echo "usage: bash run_phase4.sh test | watch | demo | bench | all"; exit 1 ;;
esac
