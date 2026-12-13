#!/usr/bin/env bash
# Download comma10k imgs/ + masks/ only, in ~100-pair batches so a stalled transfer
# only costs one batch. Safe to re-run: finished batches are skipped by git.
set -u
REPO=data/comma10k
if [ ! -d "$REPO/.git" ]; then
  git clone --depth 1 --filter=blob:none --sparse https://github.com/commaai/comma10k "$REPO" || exit 1
fi
git -C "$REPO" config http.lowSpeedLimit 100000   # abort if <100 KB/s ...
git -C "$REPO" config http.lowSpeedTime 60        # ... for 60 s
git -C "$REPO" sparse-checkout init --no-cone

patterns=()
for p in $(seq -w 0 99); do
  patterns+=("/imgs/${p}*" "/masks/${p}*")
  ok=0
  for attempt in 1 2 3; do
    if git -C "$REPO" sparse-checkout set --no-cone "${patterns[@]}" >/dev/null 2>&1; then ok=1; break; fi
    echo "batch $p attempt $attempt failed"
  done
  if [ $ok -eq 0 ]; then echo "batch $p failed 3 times, giving up"; exit 2; fi
  echo "batch $p done: $(ls "$REPO/imgs" | wc -l | tr -d ' ') imgs, $(ls "$REPO/masks" | wc -l | tr -d ' ') masks  $(date +%T)"
done
# final pass catches any names that don't start with two digits
git -C "$REPO" sparse-checkout set --no-cone "/imgs/" "/masks/" || exit 3
echo "done: $(ls "$REPO/imgs" | wc -l | tr -d ' ') imgs, $(ls "$REPO/masks" | wc -l | tr -d ' ') masks"
