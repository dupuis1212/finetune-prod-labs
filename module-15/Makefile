# Anvil capstone (Module 15) — one command from raw data to a published v1.0.
# Run from module-15/ (uses the repo-root shared venv).
.PHONY: anvil anvil-grpo anvil-smoke

anvil:            ## Minimal pipeline on a free T4: data -> SFT -> DPO -> merge -> base-vs-tuned eval
	uv run --env-file .env python -m anvil.pipeline

anvil-grpo:       ## Add the GRPO stage (heavy; rented-GPU path)
	uv run --env-file .env python -c "from anvil.pipeline import run_pipeline; print(run_pipeline(tier='qlora', stages=('sft','dpo','grpo')))"

anvil-smoke:      ## Offline smoke test of the whole pipeline (no GPU, no network) — the CI suite
	uv run pytest tests/
