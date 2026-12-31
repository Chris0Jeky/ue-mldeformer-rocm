#!/usr/bin/env bash
# Both networks on one device: bench_pair.sh <python.exe> <cpu|gpu> <out dir> [more bench_train.py options]
set -eu
here=$(cd "$(dirname "$0")" && pwd -W 2>/dev/null || pwd); py=$1; device=$2; out=$3; shift 3
for mode in local global; do "$py" "$here/bench_train.py" --device "$device" --mode $mode --out "$out" "$@"; done
