#!/bin/bash -l
#$ -j y
#$ -l avx2
#$ -pe omp 1
#$ -l mem_per_core=8G
#$ -l h_rt=2:00:00
# J0 (--pins-only) and JR: re-check pins, pool replicates, Holm/TOST, write paper/generated/ (05 E-12). Runs after every J task.
source "${REPO:?qsub -V exports REPO}/jobs/scc/env.sh"  # spooled copy: no dirname $0
set -euo pipefail
cpuok
aki aki.eval.pins verify
[ "${1:-}" = --pins-only ] || aki aki.eval.paper
