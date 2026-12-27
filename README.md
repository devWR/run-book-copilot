# Runbook Copilot

An on-call assistant for a platform team.

An engineer asks "why is service X returning 503s?" and gets a grounded answer.
The answer cites runbooks and past incidents.
The assistant also queries live metrics, logs and traces to find evidence.

> **Status:** milestones 1 and 2 done: ingestion, retrieval and cited answers through `POST /chat`, and a first eval set that compares chunk sizes and search modes.
> The agent, MCP servers, demo system and agent evals come in later milestones. Sections marked *planned* do not exist yet.

## Overview

Runbook Copilot combines document search with live telemetry.
Retrieval-augmented generation (RAG) finds the relevant runbooks and past incidents.
An agent then checks metrics, logs and traces through read-only MCP tools.
The answer cites its sources, and the system refuses when the sources do not support an answer.
Evals score both retrieval and the agent's diagnoses against faults with a known root cause.
Traces record cost and latency for every request.

The project runs against a demo system with injected faults and uses no real customer data.

## What it does (planned)

1. **Ask.** `POST /chat` takes a question and returns an answer as one JSON body.
2. **Retrieve.** The service searches runbooks, postmortems and architecture notes. It answers only from what it finds, with citations.
3. **Investigate.** An agent calls read-only tools through MCP. Examples: a PromQL query for the error rate, a Loki log search, a Tempo trace search.
4. **Refuse.** If the sources do not support an answer, the system says so and names what is missing.
5. **Observe.** Every request produces a trace with token cost and latency.
6. **Evaluate.** Eval runs score retrieval and answers against labelled questions (this part exists), and later agent diagnoses against faults with a known root cause.

## Architecture (planned)

```
 Engineer -----> FastAPI gateway
                      |
                 Agent (own loop on the openai SDK)
                   |                       |
        MCP: runbook search       MCP: telemetry (read-only)
                   |                       |
          Azure AI Search       Prometheus, Loki, Tempo
                                           ^
                                           | OTLP
                               Demo system: 3 small Python services
                               (frontend, orders, payments) with fault injection

 Azure OpenAI: answer model, judge model, embedding model
 Langfuse Cloud: traces of the copilot itself
```

Two separate telemetry flows exist.
The demo system's telemetry is what the agent investigates.
The copilot's own telemetry goes to Langfuse, so the investigator is never confused with the system under investigation.

## Tech stack

| Area | Choice |
|---|---|
| Language | Python 3.12 |
| LLM access | Azure OpenAI through the plain `openai` SDK |
| Agent | A hand-written loop with step, token and repeat limits |
| Tools | MCP servers, stdio first and remote HTTP later |
| Search | Azure AI Search, Free tier |
| Evals | Own script for retrieval and answers; RAGAS and DeepEval *planned* |
| LLM traces | OpenTelemetry and Langfuse Cloud |
| Demo telemetry | `grafana/otel-lgtm` (Prometheus, Loki, Tempo, Grafana) |
| Hosting | Azure Container Apps, scaled to zero when idle |

## The demo system and its faults (planned)

Each fault has a known root cause, which gives the evals ground truth.

| # | Root cause | Reported symptom |
|---|---|---|
| 1 | `orders`: added latency | "frontend is slow" |
| 2 | `payments`: random 500 errors | "orders returns 503" |
| 3 | `orders`: slow database query | "orders timeouts" |
| 4 | `payments`: memory leak | "payments restarts sometimes" |
| 5 | `orders`: connection pool exhausted | "orders hangs under load" |

## Repository layout

```
api/                 FastAPI app: POST /chat and GET /health
rag/                 retrieval, answering and the citation check
  answering.py       embed the question, search, ask the model, check citations
  citations.py       verifies each quote against the retrieved chunks; no valid citation means a refusal
  models.py          pydantic answer schema (answerable, answer, citations)
  prompts/answer.md  system prompt that forces citations
ingestion/           turns corpus/docs into search documents
  chunker.py         splits markdown by heading; stable chunk ids
  pipeline.py        embed, upsert, then delete stale chunks (safe to re-run)
  __main__.py        CLI: python -m ingestion [--recreate]
adapters/azure/      the only code that talks to Azure
  llm_client.py      LlmClient: every model call, with a per-run call limit
  vector_index.py    Azure AI Search index: schema, upsert, delete, hybrid search
core/                shared types with no Azure dependency
  settings.py        loads config/settings.toml plus endpoints and keys from the environment
  models.py          Chunk, SearchHit and related types
  index.py           VectorIndex interface, so tests can use a fake index
config/settings.toml non-secret settings: deployment names, limits, chunk size, search mode
corpus/              documents the assistant answers from
  docs/runbooks/     synthetic runbooks, some deliberately outdated
  docs/services/     synthetic service docs
  docs/public/       permissively licensed public docs, pinned to upstream commits
  MANIFEST.md        what each document is, where it came from, which ones are outdated
  THIRD_PARTY_NOTICES.md  licenses and notices for docs/public
evals/               evaluation
  datasets/m1_questions.jsonl  10 hand-written questions with expected sources
  m1_check.py        asks the questions and checks the answers
  datasets/retrieval_cases.jsonl  40 labelled cases: easy, ambiguous and unanswerable
  retrieval_eval.py  CLI: compares 3 chunk sizes and 2 search modes
  runner.py          rebuilds a separate eval index per chunk size, then runs every case
  cases.py           case model and dataset loader
  scoring.py         hit, heading and refusal checks, and the winner rule
  judge.py           asks the judge model whether an answer is correct
  prompts/judge.md   system prompt of the judge
  report.py          prints the score table and writes the output file
  output/            every answer and verdict of a run; ignored by git
scripts/import_public_docs.py  re-downloads docs/public from GitHub at pinned commits
infra/               Bicep for the Azure resources (see "Deploying the infrastructure")
docs/                design notes: decisions.md and interview-qa.md
tests/unit/          pytest suite; runs with fakes, no Azure needed
tests/hooks/         tests for the Claude Code hook
.claude/             Claude Code settings, a hook that blocks reading secret files, project skills
```

*Planned* for later milestones: `agent/` (agent loop and MCP client), `mcp_servers/` (runbook search and read-only telemetry), `demo_system/` (services with injected faults), and Container Apps in `infra/`.

### How a question is answered

1. `POST /chat` receives the question. It must be 1 to 2000 characters, otherwise the API returns 422.
2. The question is embedded and sent to Azure AI Search as a hybrid query (keywords plus 50 vector candidates), which returns the top 5 chunks.
3. The model gets the chunks and returns a structured answer that quotes them.
4. `rag/citations.py` checks each quote word for word against the chunks retrieved for this request. An answer with no valid citation becomes a refusal.
5. A request uses at most 3 model calls. Azure failures return 503 with a short message.

## Scope limits

- Telemetry tools are read-only. There are no write tools.
- No real customer data. All documents are public or written for this project.
- One tenant, no billing, no UI beyond a simple chat page or CLI.
- A budget of 50 USD for Azure. An Azure budget only sends alerts, so the code also counts model calls and stops eval runs that exceed a limit.

## Getting started

### Prerequisites

- [`uv`](https://docs.astral.sh/uv/). It installs Python 3.12 and the dependencies.
- The Azure CLI, signed in with `az login`. You need it only to deploy `infra/`.
- An Azure OpenAI resource with a chat deployment and an embedding deployment, and an Azure AI Search service. `infra/main.bicep` describes them. The deployment names live in `config/settings.toml`.

Unit tests need none of the Azure resources.

### Run it

```bash
# 1. Install
uv sync

# 2. Configure: copy the template, then fill in the endpoints and keys in your editor
cp .env.example .env

# 3. Check the code (no Azure needed)
uv run pytest
uv run ruff check . && uv run ruff format --check .

# 4. Index the documents in corpus/docs (safe to re-run; add --recreate after a schema or embedding change)
uv run --env-file .env python -m ingestion

# 5. Ask the 10 milestone-1 questions and check the answers
uv run --env-file .env python -m evals.m1_check

# 6. Start the API on http://127.0.0.1:8000
uv run --env-file .env uvicorn api.app:app

# 7. Optional: compare chunk sizes and search modes on the 40 eval cases
uv run --env-file .env python -m evals.retrieval_eval
```

Step 7 uses its own index, `runbooks-eval`, and deletes it at the end. The live index is not touched.
A full run makes about 760 model calls. Add `--retrieval-only` to skip the answers and the judge.
The results of milestone 2 are in `docs/decisions.md` (D31).

Ask a question:

```bash
curl -s http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"question": "Why is orders returning 503s?"}'
```

The response looks like this:

```json
{
  "answerable": true,
  "answer": "...",
  "citations": [{"chunk_id": "...", "quote": "..."}],
  "refusal_reason": null,
  "retrieved_chunk_ids": ["..."],
  "top_score": 0.03
}
```

When the documents don't support an answer, `answerable` is `false` and `refusal_reason` says why.
`GET /health` returns `{"status": "ok"}` and needs no configuration.

Other commands:
- `uv run python -m scripts.import_public_docs` re-downloads `corpus/docs/public`. Ingest again afterwards.
- `python3 -m unittest discover -s tests -t .` runs the hook tests.

## Deploying the infrastructure

`infra/main.bicep` describes the Azure resources the app uses: the Azure OpenAI account with its three model deployments, the Azure AI Search service, and the monthly budget with its alerts.

How it works:
- **Bicep is declarative.** The file says what should exist, not the steps to create it. Azure Resource Manager compares the file with what is live and changes only what differs.
- **It adopts existing resources.** The resources were first created by hand. The template uses the same names and the live property values, so deploying it changes nothing unless a value in the file differs.
- **Incremental mode.** A deployment never deletes resources that are not in the file. The resource group, and anything else in it, stays as it is.
- **Parameters stay local.** Real names and the alert email live in `infra/main.local.bicepparam`, which git ignores. `infra/main.example.bicepparam` shows the shape. Keys never go in parameters or outputs.

Deploy in three steps. You need the Azure CLI, signed in with `az login`, and Contributor access to the resource group.

```bash
cp infra/main.example.bicepparam infra/main.local.bicepparam   # once, then fill in real values

# 1. Check the template compiles
az bicep build --file infra/main.bicep --stdout > /dev/null

# 2. Preview: lists every create, modify and delete without changing anything
az deployment group what-if -g <resource-group> \
  --template-file infra/main.bicep --parameters infra/main.local.bicepparam

# 3. Deploy, only after reading every change in the preview
az deployment group create -g <resource-group> -n runbook-copilot \
  --template-file infra/main.bicep --parameters infra/main.local.bicepparam
```

To check that the deployment worked, run the what-if again. It should show no real changes. `currentCapacity` on the model deployments always shows up as a delete. It is a read-only value Azure reports, and nothing changes. `infra/README.md` lists this and the other known noise.

## Secrets

Never commit keys or connection strings.
Keep them in environment variables or Key Vault.
`.env` files are ignored by git.

## License

Released under the [MIT License](LICENSE).
