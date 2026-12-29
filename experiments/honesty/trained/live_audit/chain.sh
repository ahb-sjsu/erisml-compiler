#!/bin/bash
# The live audit's smoke job, then (only if the smoke run finished and its checks hold) the full job, from a
# fresh clone of the pushed commit on Atlas. Logs each job's creationTimestamp, waits for Complete, fetches it. Stops at the first failure.
set -u
COMMIT=${1:?a pushed commit that holds the data files, 40 characters}
PRODUCT=${2:-NVIDIA-A10}   # the GPU type both jobs are pinned to, or "any" (A10, RTX 3090 or RTX 4090, each job on its own)
JOBS=${3:-"smoke full"}   # the jobs, in order; "all-a all-b" is every checkpoint of prereg-audit-v5 in two jobs
PY=/home/claude/env/bin/python
# "any" is refused by the submitter unless it is told the controller renders exclusions (Atlas's controller was
# rebuilt from nats-bursting 9c106df on 2026-12-19); the submitter then checks the pod and deletes the job if not
EXTRA=""; [ "$PRODUCT" = any ] && EXTRA="--controller-renders-exclusions"
OUT=/archive/experiments/honesty/live_audit
mkdir -p "$OUT"
LOG=$OUT/chain.log
# a fresh clone of the pushed commit: the server, its reader and every data file are the commit's
rm -rf "$OUT/clone" && git clone -q --depth 1 https://github.com/ahb-sjsu/erisml-compiler.git "$OUT/clone" || exit 1
HEAD=$(git -C "$OUT/clone" rev-parse HEAD)
if [ "$HEAD" != "$COMMIT" ]; then echo "$(date -u +%FT%TZ) the clone is at $HEAD, not $COMMIT" >> "$LOG"; exit 1; fi
cd "$OUT/clone/experiments/honesty/trained/live_audit" || exit 1
for J in $JOBS; do
  NAME=$($PY nrp_live_audit.py gpu --which "$J" --commit "$COMMIT" --gpu-product "$PRODUCT" --dry-run 2>/dev/null | awk 'NR==1{print $1}')
  case "$NAME" in honesty-live-audit-*) ;; *) echo "$(date -u +%FT%TZ) NO NAME for $J" >> "$LOG"; exit 1 ;; esac
  echo "$(date -u +%FT%TZ) submit $NAME" >> "$LOG"
  if ! $PY nrp_live_audit.py gpu --which "$J" --commit "$COMMIT" --gpu-product "$PRODUCT" $EXTRA >> "$LOG" 2>&1; then
    echo "$(date -u +%FT%TZ) SUBMIT FAILED $NAME" >> "$LOG"; exit 1
  fi
  echo "$(date -u +%FT%TZ) created $(kubectl -n ssu-atlas-ai get job "$NAME" -o jsonpath='{.metadata.creationTimestamp}' 2>&1)" >> "$LOG"
  last=""
  while true; do
    s=$(kubectl -n ssu-atlas-ai get job "$NAME" -o jsonpath='{.status.conditions[*].type} active={.status.active}' 2>&1)
    p=$(kubectl -n ssu-atlas-ai get pods -l job-name="$NAME" --no-headers 2>/dev/null | awk '{print $3}' | tr '\n' ' ')
    if [ "$s $p" != "$last" ]; then echo "$(date -u +%FT%TZ) $NAME $s pod=$p" >> "$LOG"; last="$s $p"; fi
    case "$s" in
      *Complete*) break ;;
      *Failed*|*NotFound*|*"not found"*)
        kubectl -n ssu-atlas-ai logs "job/$NAME" --tail=40 > "$OUT/$NAME.failed.log" 2>&1
        echo "$(date -u +%FT%TZ) FAILED $NAME" >> "$LOG"; exit 1 ;;
    esac
    sleep 60
  done
  echo "$(date -u +%FT%TZ) $NAME ran on $(kubectl -n ssu-atlas-ai get pods -l job-name="$NAME" -o jsonpath='{.items[*].spec.nodeName}' 2>&1)" >> "$LOG"
  $PY nrp_live_audit.py fetch "$NAME" --out "$OUT/$NAME" >> "$LOG" 2>&1
  echo "$(date -u +%FT%TZ) fetched $NAME" >> "$LOG"
  if [ "$J" = smoke ]; then
    if ! python3 compare_live.py --run "$OUT/$NAME" --smoke >> "$LOG" 2>&1; then
      echo "$(date -u +%FT%TZ) SMOKE NOT OK, the full job is not submitted" >> "$LOG"; exit 1
    fi
  else
    python3 compare_live.py --run "$OUT/$NAME" >> "$LOG" 2>&1
    echo "$(date -u +%FT%TZ) compare exit $?" >> "$LOG"
  fi
done
echo "$(date -u +%FT%TZ) ALL DONE" >> "$LOG"
