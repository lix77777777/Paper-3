#!/usr/bin/env bash
# Rebuild both peer label files before validating the finished PDFs.
set -euo pipefail
cd "$(dirname "$0")"
for document in supplement article supplement article; do
    tectonic -X compile --keep-logs --keep-intermediates "$document.tex"
done
for document in article supplement; do
    if grep -Ei 'undefined|multiply defined|Overfull \\[hv]box' "$document.log"; then
        exit 1
    fi
    if pdftotext "$document.pdf" - | grep -F '??'; then
        exit 1
    fi
    pdfinfo "$document.pdf" | grep '^Pages:'
    cp "$document.pdf" "../$document.pdf"
done
cp supplement.pdf ESM_1.pdf
cp supplement.pdf ../ESM_1.pdf
