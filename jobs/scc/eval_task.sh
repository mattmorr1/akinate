#!/bin/bash -l
#$ -j y
#$ -pe omp 1
#$ -l mem_per_core=4G
#$ -l h_rt=6:00:00
# CPU array task: line $SGE_TASK_ID of the task file is `study rep` (rep 0: one unreplicated run). Engine is 1.5 ms/game.
source "$(dirname "$0")/env.sh"  # before set -u: module scripts read unset variables
set -euo pipefail
read -r study rep < <(sed -n "${SGE_TASK_ID:-1}p" "$1")
echo "$(hostname) $study r$rep $(date -Is)" >&2
aki aki.eval.run --no-report --study "configs/studies/$study.yaml" $([ "$rep" = 0 ] || echo "--rep $rep")
