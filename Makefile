.PHONY: test lint data demo probe smoke reproduce-results
GPU_PYTHON ?= python
SMOKE_OUTPUT ?= experiments/new-smoke
REPORT_OUTPUT ?= reports/reproduced

test:
	uv run pytest -q
lint:
	uv run ruff check .
	uv run ruff format --check .
data:
	uv run python -m tooluse.generate_data
demo:
	uv run python -m tooluse.demo
probe:
	uv run python -m tooluse.probe
smoke:
	$(GPU_PYTHON) scripts/local_gpu_smoke.py --model-path "$(MODEL_PATH)" --output "$(SMOKE_OUTPUT)" --steps 5 --group-size 2 --lora-r 4 --model-tokens 128
reproduce-results:
	uv run python -m tooluse.report --runs experiments/local-pilot-v1 --config configs/local-pilot-v1.json --output "$(REPORT_OUTPUT)"
