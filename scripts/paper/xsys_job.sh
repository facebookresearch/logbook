# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

# Paper v1 cross-system transfer: run one open system with the other system's audio skim models (regression + RL),
# no retraining. One 4-GPU job per target. Env: SYS=gemma|qwen = target system (run from the repo root, PYTHONPATH=.). Gemma (cascade) gets the E2E Qwen skim models; Qwen (E2E) gets the Casc. Gemma skim models.
# Gemma's text skim model is left out: it needs captions of every clip, which an E2E system does not produce.
set -uo pipefail
export HF_HUB_OFFLINE=1
PY=envs/las-all/bin/python
RUNS=runs
W=$RUNS/selection-v1/windows
P=$RUNS/paper-v1
R=$P/cells
IFS=, read -ra G <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
[ ${#G[@]} -ge 4 ] || { echo "need 4 GPUs, got ${CUDA_VISIBLE_DEVICES:-}"; exit 1; }
mkdir -p $P/logs
log() { echo "[$(date -u +%T)] $*"; }
FILT='it/s\]|INFO|Warning'

POL=""
for sel in audio-bi audio-none; do
  if [ $SYS = gemma ]; then  # source: E2E Qwen (regression v2, RL rl_v2 step 140)
    POL="$POL scores:xfer-qwen-${sel}_mix=$RUNS/selection-v2-e2e-qwen/models/${sel}_mix/scores.jsonl"
    POL="$POL scores:xfer-qwen-${sel}_mix_rl=$P/rl_v2/qwen/${sel}_mix/scores.jsonl"
  else                       # source: Casc. Gemma (regression v2, RL rl)
    POL="$POL scores:xfer-gemma-${sel}_mix=$RUNS/selection-v2/models/${sel}_mix/scores.jsonl"
    POL="$POL scores:xfer-gemma-${sel}_mix_rl=$P/rl/gemma/${sel}_mix/scores.jsonl"
  fi
done
for f in $(echo $POL | tr ' ' '\n' | cut -d= -f2); do [ -f $f ] || { log "MISSING $f"; exit 1; }; done
log "policies:$POL"

if [ $SYS = gemma ]; then
  $PY scripts/selection/run_selection_cells.py --mode fill --budgets 1 2 4 8 \
    --windows $W/ego4d_test.jsonl $W/egolife.jsonl --policies $POL --run-root $R 2>&1 | grep --line-buffered -v -E "$FILT"
elif [ $SYS = qwen ]; then
  CELLS="scripts/selection/run_selection_cells.py --arch e2e --model qwen3-omni --mode fill --budgets 1 2 4 8
    --chunk-captions 8 --max-new-tokens 4096 --windows $W/ego4d_test.jsonl $W/egolife.jsonl --policies $POL
    --run-root $R --answers-dir $R/_answers_qwen_xsys"
  for i in 0 1; do
    CUDA_VISIBLE_DEVICES=${G[$((2*i))]},${G[$((2*i+1))]} $PY $CELLS --shard $i --n-shards 2 --tp 2 --gpu-mem 0.90 \
      --max-num-seqs 64 --chunk-size 2000 >> $P/logs/cells_qwen_xsys_$i.log 2>&1 &
  done
  wait
  $PY $CELLS --collect 2>&1 | grep --line-buffered -v -E "$FILT"
else
  echo "SYS must be gemma|qwen"; exit 1
fi
log "CELLS_DONE xsys $SYS"
