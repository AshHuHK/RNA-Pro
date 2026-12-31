#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for q in '7939a3b661d58a42f942382cb64829b5c0e251ea33f68329e4c68767b23dabef  ../../exp/w6b_v1def_confirm' '1cf71caaccd2605daf805ef67b82420a4ea14fa42ebc4783a86a39bb7bc89af7  ../../exp/w6a_protenix_v1def_g4' '28b18baa94dea8c28428a8d068faaaa495557123d239646ab28e7af0a8b502ec  ../b36_w6a_audit'; do
    echo "$q/SHA256SUMS" | sha256sum -c
    (cd "${q##* }"; sha256sum -c --quiet SHA256SUMS; wc -l SHA256SUMS)
done
(cd ../../exp/w6b_v1def_confirm; sha256sum -c --quiet verify/dependencies.sha256)
echo COMPLETE
