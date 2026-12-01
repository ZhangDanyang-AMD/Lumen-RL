#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 MODEL_PATH NEW_OUTPUT_DIR" >&2
  exit 2
fi

MODEL_PATH=$1
OUTPUT_DIR=$2
PACKAGE_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BENCH_PYTHON=${BENCH_PYTHON:-python}

if [[ ! -d "$MODEL_PATH" ]]; then
  echo "model path is not a directory: $MODEL_PATH" >&2
  exit 2
fi
if [[ -e "$OUTPUT_DIR" ]]; then
  echo "refusing to reuse output directory: $OUTPUT_DIR" >&2
  exit 2
fi
mkdir -p "$OUTPUT_DIR"
cd "$PACKAGE_ROOT"

for ARM in A1 B1 B2 A2; do
  export NATIVE_MXFP4_FIXED_WORKLOAD_ROOT="$PACKAGE_ROOT"
  export NATIVE_MXFP4_FIXED_WORKLOAD_ARM="$ARM"
  export NATIVE_MXFP4_MODEL_GATE_EVENTS="$OUTPUT_DIR/$ARM.events.jsonl"
  export NATIVE_MXFP4_MODEL_GATE_PHASE_FILE="$OUTPUT_DIR/$ARM.phase"
  export NATIVE_MXFP4_MODEL_GATE_OUTPUT="$OUTPUT_DIR/$ARM.json"
  if [[ "$ARM" == B* ]]; then
    export LUMEN_ATOM_MXFP4_NATIVE_A4W4_ASM=1
  else
    unset LUMEN_ATOM_MXFP4_NATIVE_A4W4_ASM || true
  fi
  "$BENCH_PYTHON" -B -m benchmark_driver --arm "$ARM" --model "$MODEL_PATH" --output "$NATIVE_MXFP4_MODEL_GATE_OUTPUT"
done

"$BENCH_PYTHON" -B -m summarize_abba --input-dir "$OUTPUT_DIR" --output "$OUTPUT_DIR/summary.json"
