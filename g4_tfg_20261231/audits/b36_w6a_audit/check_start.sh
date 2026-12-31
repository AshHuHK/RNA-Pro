#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/../../exp/w6a_protenix_v2_g4
echo '51aeb7e169c8e23ca338255e8c5bcb3438e71dfd64cf58bb5473ad9069e9b446  SHA256SUMS'|sha256sum -c
sha256sum --quiet -c SHA256SUMS
wc -l SHA256SUMS
echo '2b7d5a8b30494514fc47fd2271a16260528cdba170ba09cc112fdecd8f85ec04  /inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3/checkpoint/protenix_base_default_v1.0.0.pt'|sha256sum -c
grep -F '8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599' verify/dependencies.sha256
sha256sum --quiet -c verify/dependencies.sha256
echo "A sources, deps, v2, v1-default verified"
