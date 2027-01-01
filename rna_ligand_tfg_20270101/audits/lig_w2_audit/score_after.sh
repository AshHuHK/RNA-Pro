#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
case "$1" in
blind) p=../../exp/lig_w2_blind_rfm_tfg; rank=(blind_lock.py);;
v2) p=../../exp/lig_w2_confirm_v2; rank=(locks.py v2);;
*) exit 2;;
esac
test ! -e SHA256SUMS
for i in {1..600};do
    test ! -e ../../STOP && test ! -e ../../PAUSE || exit 3
    if [ -e "$p/poses.sha256" ] && [ -s "$p/poses.sha256" ]; then
        if (cd "$p" && sha256sum --quiet -c poses.sha256);then break;fi
    fi
    sleep 4
done
(cd "$p";sha256sum --quiet -c poses.sha256)
if [ ! -s "rank_$1.json" ]; then bash cpu.sh "${rank[@]}" | tee "lock_$1.log";fi
if [ "$1" = v2 ] && [ ! -e crosscard.tsv ];then bash cpu.sh locks.py cross;fi
test ! -e "$1_scores.json"
bash cpu.sh lig.py "$1" >"ligand_$1.log" 2>&1 || { tail -20 "ligand_$1.log"; exit 1; }
tail -3 "ligand_$1.log"
