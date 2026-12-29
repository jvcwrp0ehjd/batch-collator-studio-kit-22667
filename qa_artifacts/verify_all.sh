#!/bin/sh
# One command offline verification for the batch collator task package.
# Exits 0 only when the baseline fails, both solutions pass, every negative
# control is rejected, the rubric scores 16 of 16, the SPDX scan is clean,
# the behaviour tests pass, and all checksums match.
set -eu
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1

echo "== verifier: nop, reference, alt_impl, negative controls, spdx, trial =="
python3 verifier/verify.py all

echo "== rubric engine on reference =="
python3 verifier/rubric_engine.py solution/reference/collator.py

echo "== behaviour tests on reference =="
COLLATOR_IMPL="$PWD/solution/reference/collator.py" \
    python3 -m unittest discover -s tests -v

echo "== checksum manifest =="
sha256sum -c qa_artifacts/checksums.sha256 > /tmp/checksums_result.txt
echo "checksums OK: $(grep -c ': OK' /tmp/checksums_result.txt) files"

echo "VERIFY_ALL_SH PASS"
