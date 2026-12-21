#!/bin/sh
# Run from this folder. Keep original batch scores untouched.
set -eu
cd "$(dirname "$0")"
py=${PYTHON:-python3}
dest=$(mktemp -d "./replay/run.XXXXXX" 2>/dev/null) || {
    mkdir -p replay
    dest=$(mktemp -d "./replay/run.XXXXXX")
}
echo "Working directory: $dest"
for exp in E18_external steps; do
    cp -R "$exp" "$dest/$exp"
    cp -R input "$dest/$exp/input"
    "$py" "$dest/$exp/fit_ext.py"
    if [ "$exp" = steps ]; then
        "$py" "$dest/$exp/fit_steps.py"
        "$py" "$dest/$exp/score_steps.py" 0 1
        table=draws/01.csv
    else
        "$py" "$dest/$exp/score_ext.py" 0 1
        table=splits/01.csv
    fi
    "$py" - "$exp/$table" "$dest/$exp/$table" <<'PY'
import sys
import pandas as pd
old, new = (pd.read_csv(path) for path in sys.argv[1:])
pd.testing.assert_frame_equal(old, new, check_exact=False, rtol=1e-7, atol=1e-8)
print(sys.argv[1], len(new), "rows matched")
PY
done
