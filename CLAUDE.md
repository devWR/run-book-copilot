# Runbook Copilot

An on-call assistant. It answers "why is service X failing?" from runbooks and live telemetry, with citations.
The README describes the design. This file lists the rules for working on the code.

## Stack

- Python 3.12.
- The plain `openai` SDK talks to Azure OpenAI. The `mcp` Python SDK handles MCP.
- The agent loop is hand-written. Do not add an agent framework.
- Azure AI Search for retrieval. Langfuse Cloud and OpenTelemetry for traces.
- RAGAS and DeepEval for evals.
- Hosting is Azure Container Apps.

## Hard rules

- Telemetry tools are read-only. Never add a write tool.
- Limits on time range, result size and query cost live in the MCP server code. A prompt is not a limit.
- Never read, print or commit secrets. Keys come from environment variables or Key Vault. `.env` is ignored by git.
- Keep deployment names, endpoints and thresholds in config, not in code.
- Every model call goes through `LlmClient`. It counts calls and stops a run that exceeds its limit.
- Only entry points (`api`, `agent`, the MCP servers) turn tracing on, with `core/tracing.py`. Eval commands do so only with `--langfuse`, always with environment `eval`. Spans, logs and errors hold the exception type, never its message, and never a key or header.
- Answers use the pydantic schema with `answerable`, `answer` and `citations`. An answer with no valid citation becomes a refusal.
- Each MCP server is its own package. It reads only its own environment variables, keeps no session state and logs to stderr. The transport is a startup option.
- The repository is public. Never add real customer data or internal company information.
- Write comments only to explain why. Do not restate what the code does.

## Workflow

- Work on a branch named like `feat/ingestion` or `docs/readme`. Never push to `main` and never force-push it. Changes reach `main` through a pull request.
- Commit messages use Conventional Commits with a scope: `type(scope): description`. Use the imperative, lowercase, no trailing period, at most 72 characters.
- When creating a pull request, use the `show-me` skill to visualize the changes in its description. Use only markdown that GitHub renders: never HTML files or HTML tags.
- Before merging, run `/code-review` and `/security-review` on the branch.

## Skills

The `superpowers` plugin is enabled for this project. Use these skills:
- `brainstorming` before adding a new part.
- `writing-plans` for work with several steps.
- `test-driven-development` for logic that can be tested: citation checks, refusal rules, agent limits and tool limits.
- `systematic-debugging` before fixing a bug.
- `verification-before-completion` before claiming that something works or that a score improved.
- `requesting-code-review` before merging.
- `grill-me` to stress-test a design.
- `show-me` to explain a change visually, always when creating a pull request.
- `/setup` to prepare a new machine before the first run.

## Commands

- Hook tests: `python3 -m unittest discover -s tests -t .`
- Install: `uv sync`
- Unit tests: `uv run pytest`
- Lint: `uv run ruff check .` and `uv run ruff format --check .`
- Ingest: `uv run --env-file .env python -m ingestion` (add `--recreate` after an index schema or embedding change)
- Milestone 1 check: `uv run --env-file .env python -m evals.m1_check`
- API: `uv run --env-file .env uvicorn api.app:app`
- Re-import public documents: `uv run python -m scripts.import_public_docs`
- Infra: `az deployment group what-if -g <rg> --template-file infra/main.bicep --parameters infra/main.local.bicepparam` (deploy only after review)
- Demo system up: `docker compose -f demo_system/docker-compose.yml up -d --build` (needs `FAULT_ADMIN_TOKEN` in the shell)
- Start a fault: `uv run python -m demo_system.run_fault <1-5>` (add `--clear` to stop all faults)
- Verify the faults: `uv run python -m demo_system.verify` (live check, about 30 minutes; `--only <id>` for one)
- MCP servers: `uv run python -m mcp_servers.telemetry --transport stdio|http` and `uv run --env-file .env python -m mcp_servers.runbook_search --transport stdio|http` (telemetry needs the three `TELEMETRY_*_URL` variables)
- MCP live check: `uv run --env-file .env python -m mcp_servers.live_check --fault <1-5>` (clear faults between runs with `run_fault --clear`; `--no-runbooks` skips the search)
- Agent: `uv run --env-file .env python -m agent "<question>"` (add `--servers runbook_search` to skip telemetry)
- Tracing: set the `OTEL_EXPORTER_OTLP_TRACES_*` variables in `.env` (see "Tracing" in the README). Without them tracing is off.
- Agent eval: `uv run --env-file .env python -m evals.agent_eval` (flags `--faults`, `--cases`, `--repeats`, `--baseline`, `--langfuse`; needs the demo system and `FAULT_ADMIN_TOKEN`; about 25 minutes)
- Eval gate: `uv run --env-file .env python -m evals.gate` (smoke set; `--full` for all 40 cases, `--prompt-file <path>` to score another answer prompt, `--langfuse` to send the run to Langfuse as an experiment). Exit 0 pass, 1 score below threshold, 2 run did not finish. Needs the live index ingested. Both sets also run the 30 red-team cases once.
- Red team only: `uv run --env-file .env python -m evals.gate --red-team --guards off|config|rules|all` (three runs per case, about $0.13; `all` needs a Content Safety account, which is not deployed)
- Compare cost of two run records: `uv run python -m evals.cost_report BEFORE.json AFTER.json` (prices in `[pricing]` in `config/settings.toml`)
- Compare chunk counts for `/chat`: `uv run --env-file .env python -m evals.chat_search_eval` (live index, 34 ranker queries). False hits of a similarity cache: `uv run --env-file .env python -m evals.cache_eval`
- Feedback loop: `uv run --env-file .env python -m evals.feedback collect|review|report` (`collect --days 1-30`, at most 25 `gpt-4o` calls; `collect` reads spans, `report` reads cost totals, and only `review` writes to Langfuse; `report --week 2027-W01 --trial`). Run the new cases with `evals.gate --feedback` and `evals.agent_eval --feedback`.
- Retrieval eval: `uv run --env-file .env python -m evals.retrieval_eval` (add `--retrieval-only` to skip answers and the judge)
