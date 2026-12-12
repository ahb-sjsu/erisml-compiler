#!/bin/bash
# prereg-audit-v2's graded jobs A and B, one after the other (the Qwen volumes take one pod), from Atlas's code copy.
# Submits a job, logs its creationTimestamp, waits for Complete, fetches it, then the next. Stops at the first failure.
set -u
cd /archive/experiments/honesty/code/experiments/honesty/trained/auditreg2 || exit 1
PY=/home/claude/env/bin/python
OUT=/archive/experiments/honesty/audit_v2
mkdir -p "$OUT"
LOG=$OUT/chain.log
for J in A B; do
  NAME=$($PY nrp_audit_v2.py gpu --job "$J" --dry-run 2>/dev/null | awk 'NR==1{print $1}')
  case "$NAME" in honesty-audit-v2-*-graded-*) ;; *) echo "$(date -u +%FT%TZ) NO NAME for job $J" >> "$LOG"; exit 1 ;; esac
  echo "$(date -u +%FT%TZ) submit $NAME" >> "$LOG"
  if ! $PY nrp_audit_v2.py gpu --job "$J" >> "$LOG" 2>&1; then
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
      *Failed*|*NotFound*|*"not found"*) echo "$(date -u +%FT%TZ) FAILED $NAME" >> "$LOG"; exit 1 ;;
    esac
    sleep 60
  done
  $PY nrp_audit_v2.py fetch "$NAME" --out "$OUT/$NAME" >> "$LOG" 2>&1
  echo "$(date -u +%FT%TZ) fetched $NAME" >> "$LOG"
done
echo "$(date -u +%FT%TZ) ALL DONE" >> "$LOG"
