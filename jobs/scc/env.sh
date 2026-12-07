# Sourced by every SCC task and by submit.sh (planning/05 §7.2). SCC_PROJECT is the `qconf -sprjl` project (A1).
: "${SCC_PROJECT:?set SCC_PROJECT to your SCC project (qconf -sprjl)}"
export BASE=${BASE:-/projectnb/$SCC_PROJECT/students/$USER}  # the project root is TA-only
export REPO=${REPO:-$BASE/akinate} AKI_RUNS_DIR=${AKI_RUNS_DIR:-$BASE/runs} UV_CACHE_DIR=$BASE/uv-cache
export OLLAMA_MODELS=$BASE/ollama/models OLLAMA_NUM_PARALLEL=4 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=-1
export OLLAMA_NOPRUNE=1 HF_HUB_OFFLINE=1 PATH=$BASE/bin:$HOME/.local/bin:$PATH
module load python3/3.12.4 >/dev/null 2>&1 || true  # A3: uv brings its own interpreter when the module is absent
aki() { (cd "$REPO" && .venv/bin/python -m "$@"); }  # .venv synced by submit.sh: uv run races on the NFS cache
cpuok() {  # polars 2.x is built for x86-64-v3: a node without it dies on SIGILL, so requeue (exit 99), 3 tries then 6
  (cd "$REPO" && .venv/bin/python -c 'import polars' >/dev/null 2>&1) && return
  local f=$BASE/logs/retry-cpu-$JOB_ID-${SGE_TASK_ID:-0} t; t=$(( $(cat "$f" 2>/dev/null || echo 0) + 1 )); echo "$t" > "$f"
  echo "polars cannot load on $(hostname) ($(grep -m1 'model name' /proc/cpuinfo)), try $t/3" >&2; exit $((t < 3 ? 99 : 6)); }
pin() {  # bind this shell (and every child: ollama, llama-server, python) to NSLOTS of its allowed CPUs, at a random
  # offset: llama-server spawns ~8 threads whatever the PE, and SCC's reaper kills tasks over their slots (E-14)
  local all n k s; all=$(awk '/^Cpus_allowed_list/{m=split($2,r,",");for(i=1;i<=m;i++){split(r[i],b,"-");
    for(c=b[1];c<=(b[2]==""?b[1]:b[2]);c++)print c}}' /proc/self/status); n=$(echo "$all" | wc -l); k=${NSLOTS:-1}
  s=$(( RANDOM % (n > k ? n - k + 1 : 1) )); taskset -cp "$(echo "$all" | sed -n "$((s + 1)),$((s + k))p" | paste -sd, -)" $$ >&2; }
