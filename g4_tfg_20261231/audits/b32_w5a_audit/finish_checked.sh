#!/usr/bin/env bash
# CPU-only. Run from the B32 archive after the independent GPU run completes.
set -euo pipefail
cd "$(dirname "$0")"
exp=../../exp/w5a_controls
test ! -e SHA256SUMS && test ! -e ../../STOP && test ! -e ../../PAUSE
grep -q '^COMPLETE 61 runs ' "$exp/gpu1.log"
sha256sum -c --quiet tables_method.sha256
sha256sum -c --quiet similarity_checked.sha256
sha256sum -c --quiet prereg.sha256
sha256sum -c --quiet endpoint_method.sha256
sha256sum -c --quiet readout.sha256
if ! test -e wrong_locked.json; then
    bash cpu.sh lock_controls.py wrong | tee wrong.log
    sha256sum wrong_locked.json wrong.log > wrong.sha256
fi
sha256sum -c --quiet wrong.sha256
if ! test -e execution.json; then bash cpu.sh execution.py; fi
if ! test -e wrong_endpoints.json; then bash cpu.sh grade.py wrong > grade_controls.log; fi
for script in panels false_closure paired safety scaling similarity report32; do
    test ! -e ../../STOP && test ! -e ../../PAUSE
    if ! test -e "${script}_complete.log"; then
        runner="$script.py"
        if [[ "$script" == similarity ]]; then runner=similarity_checked.py; fi
        bash cpu.sh "$runner" > "${script}_partial.log"
        mv "${script}_partial.log" "${script}_complete.log"
    fi
    echo "Done $script"
done
bash cpu.sh grade.py repeat > repeat.log
tail -n2 repeat.log
