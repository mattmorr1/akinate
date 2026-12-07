#!/bin/bash
# Lines of task file $1 whose run dir ($AKI_RUNS_DIR/$AKI_RUN_DATE-<name>) has no metrics.json: resubmit only the gaps.
# Names follow run.py (eval-full-<study>[-r<k>]) and guesser.py (guesser-<mode>[-<asker>][-r<k>]).
: "${AKI_RUNS_DIR:?}" "${AKI_RUN_DATE:?}"  # empty date would mark every task a gap and resubmit the whole array
while read -r a b c; do
  if [ -z "$c" ]; then d=eval-full-$a$([ "$b" = 0 ] || echo "-r$b")
  else d=guesser-$a$([ "$b" = - ] || echo "-$(echo "$b" | tr A-Z a-z | sed -E 's/[^a-z0-9.]+/_/g')")$([ "$c" = - ] || echo "-r$c"); fi
  [ -f "$AKI_RUNS_DIR/$AKI_RUN_DATE-$d/metrics.json" ] || echo "$a $b${c:+ $c}"
done < "$1"
