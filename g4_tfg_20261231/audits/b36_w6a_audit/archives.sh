#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c archives.sha256
while read -r digest manifest; do
    echo "checking $manifest"
    (cd "$(dirname "$manifest")"; sha256sum --quiet -c SHA256SUMS; wc -l SHA256SUMS)
done < archives.sha256
(cd ../b06_p0_and_kernel_audit; sha256sum --quiet -c validation_tools.sha256)
echo DONE
