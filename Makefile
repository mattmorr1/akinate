export UV_CACHE_DIR ?= $(TMPDIR)/uv-cache
.PHONY: pilot test lint

pilot:  ## planning/01 §8 pilot corpus -> data/processed/pilot/, reports/pilot_data_card.md
	uv run python -m aki.data.pilot

test:
	uv run pytest -q

lint:
	uv run ruff check src tests && uv run pyright
