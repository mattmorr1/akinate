#!/bin/bash -l
#$ -j y
#$ -l avx2
#$ -pe omp 3
#$ -l mem_per_core=4G
#$ -l h_rt=6:00:00
# CPU array task: line $SGE_TASK_ID of the task file is `study rep` (rep 0: one unreplicated run). omp 3 = 12G:
# a canonical replicate peaks near 9.3G (E-13 pilot), and the reaper kills tasks over their request.
source "${REPO:?qsub -V exports REPO}/jobs/scc/env.sh"  # spooled copy: no dirname $0
set -euo pipefail
cpuok
read -r study rep < <(sed -n "${SGE_TASK_ID:-1}p" "$1")
echo "$(hostname) $study r$rep $(date -Is)" >&2
export OMP_NUM_THREADS=$NSLOTS OPENBLAS_NUM_THREADS=$NSLOTS MKL_NUM_THREADS=$NSLOTS
aki aki.eval.run --no-report --study "configs/studies/$study.yaml" $([ "$rep" = 0 ] || echo "--rep $rep")
