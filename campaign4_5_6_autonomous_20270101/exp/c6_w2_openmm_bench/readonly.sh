#!/bin/bash
# External callers only. All outputs, plugin links and caches stay outside the locked tree.
set -euo pipefail
if (( $# != 3 )); then
    echo 'usage: bash readonly.sh INPUT.cif OUTPUT.cif RECEIPT.json' >&2
    exit 64
fi
here=$(cd "$(dirname "$0")" && pwd -P)
export OPENMM_RUNTIME="${OPENMM_RUNTIME:-$(dirname "$3")/.openmm_runtime}"
for name in "$2" "$3" "$OPENMM_RUNTIME"; do
    resolved=$(realpath -m "$name")
    if [[ "$resolved" == "$here" || "$resolved" == "$here/"* ]]; then
        echo 'Choose output paths outside the frozen benchmark directory.' >&2
        exit 64
    fi
done
exec bash "$here/openmm_cpu.sh" "$1" "$2" "$3"
