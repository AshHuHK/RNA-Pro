#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test ! -f SHA256SUMS && test ! -f raw.lock || exit 8
function check_channel_running(){
  test ! -e ../../STOP && test ! -e ../../PAUSE || exit 3
}
function wait_for_track(){
  until grep -qE "^$2" "$1"; do
    check_channel_running
    if grep -qE '^Traceback|^AssertionError' "$1"; then tail -17 "$1";exit 7;fi
    sleep 4
  done
}
wait_for_track "logs/$1.log" "COMPLETE $1 120$"
check_channel_running
date -u
bash cpu.sh blindcheck.py raw |tee logs/raw_audit.log
wait_for_track logs/polish.log 'COMPLETE 120 sha256'
check_channel_running
date -u > choice.time
bash cpu.sh blindcheck.py select |tee logs/choice.log
check_channel_running
sha256sum --quiet -c choice.lock
date -u
bash cpu.sh eval/evaluate.py >logs/eval.log 2>&1 || { tail -25 logs/eval.log;exit 1; }
tail -4 logs/eval.log
check_channel_running
bash cpu.sh stats/report.py >logs/stats.log 2>&1 || { tail -25 logs/stats.log;exit 1; }
tail -7 logs/stats.log
check_channel_running
bash cpu.sh blindcheck.py verify |tee logs/replay.log
date -u

