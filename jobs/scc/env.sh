# Sourced by every SCC task and by submit.sh (planning/05 §7.2). SCC_PROJECT is the `qconf -sprjl` project (A1).
: "${SCC_PROJECT:?set SCC_PROJECT to your SCC project (qconf -sprjl)}"
export BASE=${BASE:-/projectnb/$SCC_PROJECT/students/$USER}  # the project root is TA-only
export REPO=${REPO:-$BASE/akinate} AKI_RUNS_DIR=${AKI_RUNS_DIR:-$BASE/runs} UV_CACHE_DIR=$BASE/uv-cache
export OLLAMA_MODELS=$BASE/ollama/models OLLAMA_NUM_PARALLEL=4 OLLAMA_MAX_LOADED_MODELS=2 OLLAMA_KEEP_ALIVE=-1
export OLLAMA_NOPRUNE=1 HF_HUB_OFFLINE=1 PATH=$BASE/bin:$HOME/.local/bin:$PATH
module load python3/3.12.4 >/dev/null 2>&1 || true  # A3: uv brings its own interpreter when the module is absent
aki() { (cd "$REPO" && UV_OFFLINE=1 uv run --frozen python -m "$@"); }
