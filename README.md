# Runbook Copilot

An on-call assistant for a platform team.

An engineer asks "why is service X returning 503s?" and gets a grounded answer.
The answer cites runbooks and past incidents.
The assistant also queries live metrics, logs and traces to find evidence.

> **Status:** milestone 1 done: ingestion, retrieval and cited answers through `POST /chat`.
> The agent, MCP servers, demo system and evals come in later milestones. Sections marked *planned* do not exist yet.

## Overview

Runbook Copilot combines document search with live telemetry.
Retrieval-augmented generation (RAG) finds the relevant runbooks and past incidents.
An agent then checks metrics, logs and traces through read-only MCP tools.
The answer cites its sources, and the system refuses when the sources do not support an answer.
Evals score both retrieval and the agent's diagnoses against faults with a known root cause.
Traces record cost and latency for every request.

The project runs against a demo system with injected faults and uses no real customer data.

## What it does (planned)

1. **Ask.** `POST /chat` takes a question and streams an answer.
2. **Retrieve.** The service searches runbooks, postmortems and architecture notes. It answers only from what it finds, with citations.
3. **Investigate.** An agent calls read-only tools through MCP. Examples: a PromQL query for the error rate, a Loki log search, a Tempo trace search.
4. **Refuse.** If the sources do not support an answer, the system says so and names what is missing.
5. **Observe.** Every request produces a trace with token cost and latency.
6. **Evaluate.** Eval runs score retrieval and agent diagnoses against cases with a known root cause.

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
| Evals | RAGAS and DeepEval |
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

## Repository layout (planned)

```
api/            FastAPI app, routes, auth
agent/          agent loop, MCP client config, prompts
mcp_servers/    runbook_search/, telemetry_readonly/
demo_system/    docker-compose.yml, 3 services, load generator, fault scenarios
ingestion/      parsers, chunkers, embedding job
adapters/       azure/ (default), aws/ (stubs with comments)
evals/          datasets/, runs/, judge prompts
infra/          Bicep or Terraform for Container Apps and budget alerts
docs/           eval reports
tests/          unit and integration tests
```

## Scope limits

- Telemetry tools are read-only. There are no write tools.
- No real customer data. All documents are public or written for this project.
- One tenant, no billing, no UI beyond a simple chat page or CLI.
- A budget of 50 USD for Azure. An Azure budget only sends alerts, so the code also counts model calls and stops eval runs that exceed a limit.

## Getting started

You need Python 3.12 through [`uv`](https://docs.astral.sh/uv/), the Azure CLI, and access to an Azure OpenAI resource and an Azure AI Search service. `infra/` describes them in Bicep.

```bash
uv sync                                   # create .venv with Python 3.12 and dependencies
cp .env.example .env                      # then fill in endpoints and keys in your editor
uv run pytest                             # unit tests, no Azure needed
uv run --env-file .env python -m ingestion           # index corpus/docs (add --recreate after a schema change)
uv run --env-file .env python -m evals.m1_check      # ask the 10 milestone-1 questions
uv run --env-file .env uvicorn api.app:app           # serve POST /chat and GET /health
```

Settings that are not secret (deployment names, limits, chunk size, search mode) live in `config/settings.toml`.
The corpus and its sources are described in `corpus/MANIFEST.md`.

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
