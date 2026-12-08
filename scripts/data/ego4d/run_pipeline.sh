#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

# Ego4D data pipeline wrapper. Chains:
#   1. extract_audio   — mux 16 kHz mono WAV + audio_manifest.json
#   2. build_manifest  — join narrations/moments → manifest.json
#   3. annotate        — OLMo 3-stage enrichment → annotated_manifest.json
#
# Download is NOT included (one-shot setup; run scripts/data/ego4d/download.py
# manually and ensure datasets/ego4d/ is populated before invoking this).
#
# Version differences (long_audio/datasets/versions.py; v1 = Logbook, v2 = Skimming):
#   universities   v1 eval-only drop     v2 non-eval unis route to train (_assign_split)
#   annotate model v1 OLMo-2-1124-7B-SFT  v2 Olmo-3-7B-Instruct
#
# Usage:
#   ./run_pipeline.sh                             # all stages, v1 (Logbook)
#   ./run_pipeline.sh --version v2                # Skimming
#   ./run_pipeline.sh --from annotate              # resume from stage 3
#
# Env overrides:
#   VENV         default las-all
#   MODEL_ID     default per version (see above)
#   TP           default 1  (annotate tensor-parallel-size; a 7B OLMo fits
#                             comfortably on a single H100 at bf16)
#   LIMIT        smoke-cap for extract_audio
#   LIMIT_VIDEOS smoke-cap for annotate

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "${REPO_ROOT}"

PIPELINE_VERSION="v1"  # v1 = Logbook, v2 = Skimming
FROM_STAGE="extract_audio"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --version|--pipeline-version) PIPELINE_VERSION="$2"; shift 2 ;;
        --from)             FROM_STAGE="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,20p' "$0"; exit 0 ;;
        *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done

case "${PIPELINE_VERSION}" in
    v1)
        DEFAULT_MODEL="allenai/OLMo-2-1124-7B-SFT"
        ;;
    v2)
        DEFAULT_MODEL="allenai/Olmo-3-7B-Instruct"
        ;;
    *)  echo "--version must be v1 or v2 (got ${PIPELINE_VERSION})" >&2; exit 2 ;;
esac

VENV="${VENV:-las-all}"
MODEL_ID="${MODEL_ID:-${DEFAULT_MODEL}}"
TP="${TP:-1}"
PY="./envs/${VENV}/bin/python"

STAGES=(extract_audio build_manifest annotate)
start_idx=-1
for i in "${!STAGES[@]}"; do
    [[ "${STAGES[$i]}" == "${FROM_STAGE}" ]] && start_idx=$i && break
done
[[ $start_idx -lt 0 ]] && { echo "--from must be one of: ${STAGES[*]}" >&2; exit 2; }

run_stage() {
    local name="$1"; shift
    echo "[$(date -u +%H:%M:%SZ)] ego4d::${name} — $*"
    "$@"
}

for i in "${!STAGES[@]}"; do
    [[ $i -lt $start_idx ]] && continue
    stage="${STAGES[$i]}"
    case "${stage}" in
        extract_audio)
            EXTRA=()
            [[ -n "${LIMIT:-}" ]] && EXTRA+=(--limit "${LIMIT}")
            run_stage extract_audio \
                $PY scripts/data/ego4d/extract_audio.py --skip-existing "${EXTRA[@]}"
            ;;
        build_manifest)
            run_stage build_manifest \
                $PY scripts/data/ego4d/build_manifest.py --version "${PIPELINE_VERSION}"
            ;;
        annotate)
            EXTRA=()
            [[ -n "${LIMIT_VIDEOS:-}" ]] && EXTRA+=(--limit-videos "${LIMIT_VIDEOS}")
            run_stage annotate \
                $PY scripts/data/ego4d/annotate_manifest.py \
                    --version "${PIPELINE_VERSION}" \
                    --model-id "${MODEL_ID}" \
                    --tensor-parallel-size "${TP}" \
                    "${EXTRA[@]}"
            ;;
    esac
done

echo "[$(date -u +%H:%M:%SZ)] ego4d pipeline DONE (version=${PIPELINE_VERSION})."
