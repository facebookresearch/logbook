#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

# EgoLife data pipeline wrapper.
#
# v1 (Logbook)   stages: extract_audio → annotate → build_manifest   (no summarize)
# v2 (Skimming) stages: extract_audio → annotate → summarize → build_manifest
#
# Version differences (long_audio/datasets/versions.py):
#   model        v1 OLMo-2-1124-7B-SFT   v2 Olmo-3-7B-Instruct
#   afg max tok  v1 128                  v2 768
#   CLEAN prompt v1 keeps proper names   v2 strips to "another person"
#   summarize    v1 skipped              v2 OLMo prose summary per window
#
# Download is NOT included (one-shot setup; run download.py manually and
# ensure datasets/egolife/ raw tree is populated first).
#
# Usage:
#   ./run_pipeline.sh                       # v1 (Logbook), all stages
#   ./run_pipeline.sh --version v2          # Skimming (with summarize)
#   ./run_pipeline.sh --from summarize       # resume from stage N
#
# Env overrides (all have version-aware defaults; override to force):
#   VENV            default las-all
#   MODEL_ID        default per-version
#   AFG_MAX_TOKENS  default per-version
#   OUTPUT_DIR      default datasets/egolife
#   LIMIT           smoke-cap for annotate (sessions)
#   MAX_TOKENS      default 220 (summarize; v2 only)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "${REPO_ROOT}"

PIPELINE_VERSION="v1"  # v1 = Logbook, v2 = Skimming
FROM_STAGE=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --version|--pipeline-version) PIPELINE_VERSION="$2"; shift 2 ;;
        --from)             FROM_STAGE="$2"; shift 2 ;;
        -h|--help) sed -n '2,27p' "$0"; exit 0 ;;
        *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done

case "${PIPELINE_VERSION}" in
    v1)
        STAGES=(extract_audio annotate build_manifest)
        DEFAULT_MODEL="allenai/OLMo-2-1124-7B-SFT"
        DEFAULT_AFG_MAX_TOKENS=128
        LABELS_INPUT="activity_labels.json"
        ;;
    v2)
        STAGES=(extract_audio annotate summarize build_manifest)
        DEFAULT_MODEL="allenai/Olmo-3-7B-Instruct"
        DEFAULT_AFG_MAX_TOKENS=768
        LABELS_INPUT="summarized_labels.json"
        ;;
    *) echo "--version must be v1 or v2 (got ${PIPELINE_VERSION})" >&2; exit 2 ;;
esac

VENV="${VENV:-las-all}"
MODEL_ID="${MODEL_ID:-${DEFAULT_MODEL}}"
AFG_MAX_TOKENS="${AFG_MAX_TOKENS:-${DEFAULT_AFG_MAX_TOKENS}}"
OUTPUT_DIR="${OUTPUT_DIR:-datasets/egolife}"
MAX_TOKENS="${MAX_TOKENS:-220}"
PY="./envs/${VENV}/bin/python"

FROM_STAGE="${FROM_STAGE:-${STAGES[0]}}"
start_idx=-1
for i in "${!STAGES[@]}"; do
    [[ "${STAGES[$i]}" == "${FROM_STAGE}" ]] && start_idx=$i && break
done
[[ $start_idx -lt 0 ]] && { echo "--from must be one of: ${STAGES[*]}" >&2; exit 2; }

run_stage() {
    local name="$1"; shift
    echo "[$(date -u +%H:%M:%SZ)] egolife::${name} (${PIPELINE_VERSION}) — $*"
    "$@"
}

for i in "${!STAGES[@]}"; do
    [[ $i -lt $start_idx ]] && continue
    stage="${STAGES[$i]}"
    case "${stage}" in
        extract_audio)
            run_stage extract_audio \
                $PY scripts/data/egolife/extract_audio.py --skip-existing
            ;;
        annotate)
            EXTRA=()
            [[ -n "${LIMIT:-}" ]] && EXTRA+=(--limit "${LIMIT}")
            run_stage annotate \
                $PY scripts/data/egolife/annotate_manifest.py \
                    --version "${PIPELINE_VERSION}" \
                    --model-id "${MODEL_ID}" \
                    --output-dir "${OUTPUT_DIR}" \
                    --prompt-version "${PIPELINE_VERSION}" \
                    --afg-max-tokens "${AFG_MAX_TOKENS}" \
                    "${EXTRA[@]}"
            ;;
        summarize)
            run_stage summarize \
                $PY scripts/data/egolife/summarize.py \
                    --input "${OUTPUT_DIR}/activity_labels.json" \
                    --output "${OUTPUT_DIR}/summarized_labels.json" \
                    --prompt scripts/data/egolife/summarize_prompt.txt \
                    --model-id "${MODEL_ID}" \
                    --max-tokens "${MAX_TOKENS}"
            ;;
        build_manifest)
            run_stage build_manifest \
                $PY scripts/data/egolife/build_manifest.py \
                    --version "${PIPELINE_VERSION}" \
                    --labels "${OUTPUT_DIR}/${LABELS_INPUT}" \
                    --output "${OUTPUT_DIR}/manifest.json"
            ;;
    esac
done

echo "[$(date -u +%H:%M:%SZ)] egolife pipeline DONE (version=${PIPELINE_VERSION})."
