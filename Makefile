export UV_CACHE_DIR ?= $(TMPDIR)/uv-cache
.PHONY: pilot corpus label label-b theta eval bundle serve upload deploy test lint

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

VERSION ?= v1
RUN ?= train/runs/2026-11-02-eval-full
SERVICE ?= aki
COHORT ?= open
REGION ?= us-east1

bundle:  ## A-02 frozen serving bundle -> data/bundles/$(VERSION)/ (theta + tuned knobs of $(RUN))
	uv run python -m aki.app.bundle $(VERSION) $(RUN)

serve:  ## A-02 local server on :8080, games -> data/games/
	AKI_BUNDLE=data/bundles/$(VERSION) uv run uvicorn --factory aki.app.server:from_env --port 8080 --reload

upload:  ## copy a bundle to gs://$(BUCKET)/$(VERSION)/
	gcloud storage cp -r data/bundles/$(VERSION) gs://$(BUCKET)/

deploy:  ## Cloud Run: make deploy BUCKET=... VERSION=v1 [SERVICE=aki-study COHORT=study]
	gcloud run deploy $(SERVICE) --source . --region $(REGION) --allow-unauthenticated --execution-environment gen2 \
	  --add-volume name=bundles,type=cloud-storage,bucket=$(BUCKET),readonly=true \
	  --add-volume-mount volume=bundles,mount-path=/bundles \
	  --set-env-vars AKI_BUNDLE=/bundles/$(VERSION),AKI_COHORT=$(COHORT),AKI_FIRESTORE=games

test:
	uv run pytest -q

lint:
	uv run ruff check src tests && uv run pyright
