# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

# Paper v1 regression ablations (contextual skim model): train both variants, then their fill-up eval cells.
# One 4-GPU job per system. Env: SYS=gemma|qwen  (run from the repo root, PYTHONPATH=.)
#   nolen    --design mean   equal-weight mean over the kept clips instead of length reweighting
#   plainmse --loss plain    MSE on the raw subset rewards, no per-(window, budget) centring
set -uo pipefail
export HF_HUB_OFFLINE=1
PY=envs/las-all/bin/python
W=runs/selection-v1/windows
P=runs/paper-v1
R=$P/cells
SEL=audio-bi
case $SYS in
gemma) RO=runs/selection-v2/rollouts ;;
qwen)  RO=runs/selection-v2-e2e-qwen/rollouts ;;
*) echo "SYS must be gemma|qwen"; exit 1 ;;
esac
IFS=, read -ra G <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
[ ${#G[@]} -ge 4 ] || { echo "need 4 GPUs, got ${CUDA_VISIBLE_DEVICES:-}"; exit 1; }
mkdir -p $P/ablation/$SYS $P/logs
log() { echo "[$(date -u +%T)] $*"; }
FILT='it/s\]|INFO|Warning'

# same config as runs/selection-v2{,-e2e-qwen}/models/audio-bi_mix (defaults: 12 epochs, patience 4, 8 windows/step)
train() {  # name gpu extra-args...
  local name=$1 gpu=$2; shift 2
  local O=$P/ablation/$SYS/${SEL}_mix_$name
  [ -f $O/scores.jsonl ] && { log "skip $name (scores exist)"; return 0; }
  CUDA_VISIBLE_DEVICES=$gpu $PY scripts/selection/train_scorer.py --model $SEL --reward mix "$@" \
    --train $W/ego4d_train.jsonl:$RO/ego4d_train.jsonl --val $W/ego4d_val.jsonl:$RO/ego4d_val.jsonl \
    --score-windows $W/ego4d_test.jsonl $W/egolife.jsonl --out $O > $P/logs/ablation_${SYS}_$name.log 2>&1
  log "train $name exit=$? $(grep -h best_val_spearman $O/metrics.json 2>/dev/null | tr -d ' \n')"
}
train nolen ${G[0]} --design mean &
train plainmse ${G[1]} --loss plain &
wait

POL=""
for name in nolen plainmse; do
  f=$P/ablation/$SYS/${SEL}_mix_$name/scores.jsonl
  [ -f $f ] && POL="$POL scores:${SEL}_mix_$name=$f" || log "MISSING $f"
done
[ -n "$POL" ] || { log "ABLATION_TRAIN_FAILED $SYS"; exit 1; }
log "TRAIN_DONE $SYS"

if [ $SYS = gemma ]; then
  $PY scripts/selection/run_selection_cells.py --mode fill --budgets 1 2 4 8 \
    --windows $W/ego4d_test.jsonl $W/egolife.jsonl --policies $POL --run-root $R 2>&1 | grep --line-buffered -v -E "$FILT"
else
  CELLS="scripts/selection/run_selection_cells.py --arch e2e --model qwen3-omni --mode fill --budgets 1 2 4 8
    --chunk-captions 8 --max-new-tokens 4096 --windows $W/ego4d_test.jsonl $W/egolife.jsonl --policies $POL
    --run-root $R --answers-dir $R/_answers_qwen_ablation"
  for i in 0 1; do
    CUDA_VISIBLE_DEVICES=${G[$((2*i))]},${G[$((2*i+1))]} $PY $CELLS --shard $i --n-shards 2 --tp 2 --gpu-mem 0.90 \
      --max-num-seqs 64 --chunk-size 2000 >> $P/logs/cells_qwen_ablation_$i.log 2>&1 &
  done
  wait
  $PY $CELLS --collect 2>&1 | grep --line-buffered -v -E "$FILT"
fi
log "CELLS_DONE $SYS"
