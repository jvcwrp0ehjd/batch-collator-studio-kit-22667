#!/bin/sh
# Apply the reference optimisation to the workspace collator.
set -eu
cd "$(dirname "$0")/.."
cp solution/reference/collator.py workspace/collator.py
echo "reference collator applied to workspace/collator.py"
