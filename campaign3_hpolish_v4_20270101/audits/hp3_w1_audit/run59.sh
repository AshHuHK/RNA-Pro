#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for ((i=0;i<450;i++));do
   [[ ! -e ../../STOP && ! -e ../../PAUSE && ! -e SHA256SUMS ]] || exit 3
   [[ ! -s ../../pkg_hpolish_rna/SHA256SUMS || ! -s ../../exp/hp3_w1_dev/SHA256SUMS ]] || break
   sleep 4
done
test -s ../../pkg_hpolish_rna/SHA256SUMS && test -s ../../exp/hp3_w1_dev/SHA256SUMS || exit 2
if [[ ! -e locked.json ]]; then bash hcpu.sh freeze59.py;fi
if [[ ! -e blinded.json ]];then bash hcpu.sh blind59.py first;fi
if [[ ! -e repeat.json ]];then bash hcpu.sh blind59.py repeat;fi
