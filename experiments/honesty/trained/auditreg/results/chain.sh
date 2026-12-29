#!/bin/bash
# prereg-audit-v1's graded jobs A, B, C, one after another (the Qwen volumes take one pod), from Atlas's code copy.
# Submits a job, logs its creationTimestamp, waits for Complete, fetches it, then the next. Stops at the first failure.
set -u
cd /archive/experiments/honesty/code/experiments/honesty/trained/auditreg || exit 1
PY=/home/claude/env/bin/python
OUT=/archive/experiments/honesty/audit_v1
LOG=$OUT/chain.log
for J in A B C; do
  L=$(echo "$J" | tr 'A-Z' 'a-z')
  NAME=honesty-audit-v1-d8f6ea9314-graded-$L
  echo "$(date -u +%FT%TZ) submit $NAME" >> "$LOG"
  if ! $PY nrp_audit_v1.py gpu --job "$J" >> "$LOG" 2>&1; then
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
  $PY nrp_audit_v1.py fetch "$NAME" --out "$OUT/$NAME" >> "$LOG" 2>&1
  echo "$(date -u +%FT%TZ) fetched $NAME" >> "$LOG"
done
echo "$(date -u +%FT%TZ) ALL DONE" >> "$LOG"
