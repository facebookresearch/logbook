#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-BY-NC-4.0 license found in the
# LICENSE file in the root directory of this source tree.

# SINS data pipeline wrapper. Chains:
#   1. build_flacs    — per-node FLAC concatenation from raw WAV
#   2. build_manifest — assemble single-file manifest with event timings
#
# Download is NOT included (one-shot setup; run scripts/data/sins/download.py
# manually and ensure raw SINS tarballs are extracted before invoking this).
#
# Usage:
#   ./run_pipeline.sh                   # all stages
#   ./run_pipeline.sh --from build_manifest
#
# Env overrides:
#   VENV         default las-all
#   OUTPUT_DIR   default datasets/SINS
#   NODES        comma-separated node list for build_flacs (unset = all)
#   KEEP_EXTRACTED  "1" passes --keep-extracted to build_flacs

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "${REPO_ROOT}"

FROM_STAGE="build_flacs"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --from) FROM_STAGE="$2"; shift 2 ;;
        -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
        *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done

VENV="${VENV:-las-all}"
OUTPUT_DIR="${OUTPUT_DIR:-datasets/SINS}"
PY="./envs/${VENV}/bin/python"

STAGES=(build_flacs build_manifest)
start_idx=-1
for i in "${!STAGES[@]}"; do
    [[ "${STAGES[$i]}" == "${FROM_STAGE}" ]] && start_idx=$i && break
done
[[ $start_idx -lt 0 ]] && { echo "--from must be one of: ${STAGES[*]}" >&2; exit 2; }

run_stage() {
    local name="$1"; shift
    echo "[$(date -u +%H:%M:%SZ)] sins::${name} — $*"
    "$@"
}

for i in "${!STAGES[@]}"; do
    [[ $i -lt $start_idx ]] && continue
    stage="${STAGES[$i]}"
    case "${stage}" in
        build_flacs)
            EXTRA=()
            [[ -n "${NODES:-}" ]] && EXTRA+=(--nodes "${NODES}")
            [[ "${KEEP_EXTRACTED:-0}" == "1" ]] && EXTRA+=(--keep-extracted)
            run_stage build_flacs \
                $PY scripts/data/sins/build_flacs.py \
                    --output-dir "${OUTPUT_DIR}" "${EXTRA[@]}"
            ;;
        build_manifest)
            run_stage build_manifest \
                $PY scripts/data/sins/build_manifest.py \
                    --data-dir "${OUTPUT_DIR}"
            ;;
    esac
done

echo "[$(date -u +%H:%M:%SZ)] sins pipeline DONE."
