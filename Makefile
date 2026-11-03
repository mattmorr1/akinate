export UV_CACHE_DIR ?= $(TMPDIR)/uv-cache
.PHONY: pilot corpus label label-b theta eval app test lint

pilot:  ## planning/01 §8 pilot corpus -> data/processed/pilot/, reports/pilot_data_card.md
	uv run python -m aki.data.pilot

corpus:  ## 01 §3 full corpus -> data/processed/full/, reports/data_card.md
	uv run python -m aki.data.corpus

label:  ## 02 §1 LLM labels (Ollama on matt-pc via `ssh -N -L 11435:127.0.0.1:11434 matt-pc`)
	uv run python -m aki.labeling.runner llm

label-b:  ## simulator LLM (02 §5)
	uv run python -m aki.labeling.runner llm_b

theta:  ## 02 §2 calibration + theta.npy, reports/calibration.md
	uv run python -m aki.model.theta

eval:  ## 02 §5 simulated players, reports/eval.md
	uv run python -m aki.eval.run

app:  ## 02 §6
	uv run streamlit run src/aki/app/streamlit_app.py

test:
	uv run pytest -q

lint:
	uv run ruff check src tests && uv run pyright
