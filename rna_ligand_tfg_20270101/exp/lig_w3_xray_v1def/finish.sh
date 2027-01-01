#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test ! -e SHA256SUMS
for i in {1..600};do
    test ! -f ../../STOP && test ! -f ../../PAUSE || exit 3
    if grep -q '^COMPLETE v1defx1 15' v1defx1.log;then break;fi
    if grep -q '^Traceback' v1defx1.log;then exit 5;fi
    sleep 4
done
grep -q '^COMPLETE v1defx1 15' v1defx1.log
for s in inputs physics polish upstream release;do sha256sum -c --quiet "$s.sha256";done
bash cpu.sh polish_batch.py final |tee polish.log
bash cpu.sh polish_batch.py repeat |tee repeat.log
test "$(grep -c 'exact' repeat.log)" = 21
echo '21 versions exact'
