#!/usr/bin/env bash
# EE599 50-seed grid on macOS. Run from the repo folder:  bash run_mac.sh
# Safe to rerun at any time: finished seeds are skipped.
set -e
cd "$(dirname "$0")"

# 1. Python >= 3.11 (numba 0.68 needs it)
PY=""
for c in python3.13 python3.12 python3.11 python3; do
  if command -v $c >/dev/null && $c -c 'import sys; sys.exit(sys.version_info < (3,11))'; then PY=$c; break; fi
done
[ -z "$PY" ] && { echo "Need Python 3.11+. Install with: brew install python@3.13"; exit 1; }
command -v git >/dev/null || { echo "Need git (xcode-select --install)"; exit 1; }

# 2. One-time venv
if [ ! -d .venv ]; then
  echo "Setting up .venv with $PY ..."
  $PY -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q numpy==2.5.4 numba==0.68.1 matplotlib==3.11.2 pytest==9.2.0
fi

# 3. The formal runner only runs at the tagged lock
git rev-parse HEAD >/dev/null 2>&1 || git config --global --add safe.directory "$PWD"
git describe --tags --exact-match >/dev/null 2>&1 || git tag final-lock-v1-run
echo "Lock tag at HEAD: $(git describe --tags --exact-match)"

# 4. Quick checks (about 30 s)
.venv/bin/python -m pytest -q 2>&1 | tail -1

# 5. Run. Keep the Mac awake while it works (caffeinate).
#    'bash run_mac.sh pack' skips straight to packing whatever is finished.
if [ "$1" != "pack" ]; then
  caffeinate -dimsu .venv/bin/python partc_scripts/launch_mac.py "$@" 2>&1 | tee -a run_mac.log
fi

# 6. Pack results for Claude to pick up from Downloads
.venv/bin/python partc_scripts/launch_mac.py status
OUT="$HOME/Downloads/EE599_results_50seed.zip"
rm -f "$OUT"
zip -qr "$OUT" results/final/evaluation run_mac.log -x '*.npz'
echo "Packed: $OUT ($(du -h "$OUT" | cut -f1))"
