#!/usr/bin/env bash
set -eu -o pipefail
test "$(sha256sum "$O363/SHA256SUMS"|cut -d' ' -f1)" = 69bde490ea62522c776d4cdb3bea1050d8bb69b754b2df1da81c0f5600f08fb6
(cd "$O363";sha256sum --quiet -c SHA256SUMS)
(cd "$PROD";sha256sum -c "$O363/candidate363/SHA256SUMS")
bash "$O363/recheck363.sh"
echo 'Independent byte binding PASS. Static only.'
