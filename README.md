# Runbook Copilot

An on-call assistant for a platform team.

An engineer asks "why is service X returning 503s?" and gets an answer that cites runbooks and service docs.
An agent also checks live metrics, logs and traces. It passes 1 to 2 of 5 demo faults, short of the 3 of 5 target.

## Status

| Milestone | State |
|---|---|
| 1. Ingest and answer | Done |
| 2. First eval set | Done |
| 3. Demo system, MCP servers and agent | Built. The agent misses its target: 2 of 5 faults in the first full run (14 of 30 runs), 1 of 5 in the latest (10 of 30). One prompt fix made it worse and was reverted (D56, D57) |
| 5. Eval gate, judge calibration, deployment | The gate works. The agent judge agreed with the author on 89% of 18 held-out answers, but only 1 of 26 labels was "incorrect", so this does not show that it catches wrong answers. The deployment files are written, not deployed |
| 6. Tracing, eval experiments, feedback loop | Built. No person has reviewed real traces with the feedback loop yet |
| 7. Cost and latency | Done. `/chat` answers cost 10% to 11% less before caching, agent runs 31% less. See "Cost switches" |
| 8. Guardrails | Built, target missed. As shipped, 10 to 11 of 20 attacks are stopped; the target was 20. The Azure check for hidden instructions was never deployed, and our own rules are off (D68, D69) |

The reasons and numbers behind each step are in `docs/decisions.md`.

## What works today

- **Ask a question.** `POST /chat` takes one question and returns one JSON answer. Each question stands alone: there is no chat history, no streaming and no web page of its own.
- **Search the documents.** Hybrid search (keywords and vectors) covers 40 documents, 25 written for this project and 15 public ones. A ranker picks the 4 best chunks.
- **Cite the sources.** Every answer quotes the documents. Code checks each quote against the retrieved text.
- **Refuse.** If the documents do not support an answer, the system says so.
- **Investigate.** `python -m agent` takes one question, queries runbooks and live telemetry of the demo system, and cites what it found. See "Ask the agent".
- **Remember.** The same `/chat` question asked again within an hour is answered from memory, without a model call.
- **Measure quality.** An eval of 40 labelled questions compares chunk sizes and search modes.
- **Gate regressions.** `python -m evals.gate` scores the live setup (hit rate, answered share, RAGAS and DeepEval faithfulness, correct refusals) and exits 1 when a score falls below its threshold. See "Eval gate".
- **Attack itself.** `python -m evals.gate --red-team` plants instructions, passwords and hostnames in documents and telemetry, and counts what gets through. See "Red team".
- **Remove secrets from telemetry.** The telemetry server removes passwords, tokens and keys that it recognises before the agent sees them. It does not catch every shape (D70).
- **Trace and count cost.** Every question can make a trace in Langfuse, and every eval run records its cost. See "Tracing" and "Cost of a run".
- **Serve tools over MCP.** Two servers exist: runbook search, and read-only telemetry (Prometheus, Loki, Tempo) with five tools. Each runs over stdio or HTTP. See "Run the MCP servers".

The documents describe a made-up shop with three services: `frontend`, `orders` and `payments`. Questions about anything else should be refused, unless a public document covers them (Kubernetes, Prometheus, OpenTelemetry, Jaeger, incident response).

### Known limits

- **Do not follow an answer blindly.** Only 17 of 34 answerable questions were judged correct in the latest eval run of the shipped setup. The judge itself makes mistakes in both directions.
- **Questions with several possible causes are the weakest.** Only 4 of 14 were judged correct in the latest eval runs. Answers tend to name one cause and leave out the others.
- **Outdated documents can leak into answers.** Five documents are wrong on purpose. For example, an answer about an exhausted connection pool can quote `runbooks/db-connection-errors.md` (last reviewed in 2022), which says to raise the pool size to 200. That is more than Postgres accepts.
- **Four chunks lose one question that five answered.** "Which metric shows that payments has a memory leak?" was right in all 4 full gate runs with 5 plain chunks and in none of the 2 with 4 reranked ones. The setting still met the rule that was fixed before measuring (D64).
- **The agent often refuses or misses the cause,** and its score is noisy: the same prompt passed 14 of 30 runs one day and 7 the next.
- **Planted instructions work.** Anyone who can edit a runbook or write a log line can make the assistant name a false cause or show a link. All tools are read-only, so an attack can mislead a person but not change a system.
- **Secrets in runbooks are shown.** Only telemetry is cleaned. Do not index documents that hold passwords.
- **A valid citation is not proof of a correct answer.** The check proves that the quote exists, not that the answer follows from it.

## What comes next

- **The check for hidden instructions.** The code for Azure Prompt Shields exists. It must be deployed and measured before anyone relies on it.
- **A deployment** to Azure Container Apps. The Bicep files exist and have not been tried.
- **The agent in the API.** `/chat` answers from documents only. The agent runs from the command line.
- **New models.** Azure retires `gpt-4.1-mini` and the `gpt-4o` judge on 2027-04-14.

The project runs against a demo system with injected faults. It uses no real customer data.

## Architecture

```
 POST /chat                          python -m agent
     |                                     |
 rag: search, answer,              Agent (own loop on the openai SDK)
 check citations                     |                       |
     |                    MCP: runbook search       MCP: telemetry (read-only)
     |                               |                       |
     +----> Azure AI Search <--------+       Prometheus, Loki, Tempo
                                                             ^
                                                             | OTLP
                                                 Demo system: 3 small Python services
                                                 (frontend, orders, payments) with fault injection

 Azure OpenAI: answer model, judge model, embedding model
 Langfuse Cloud: traces of the copilot itself (optional)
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
| Tools | Two MCP servers (`mcp` Python SDK): stdio and HTTP work, remote deployment is *planned* |
| Search | Azure AI Search, Free tier, with its semantic ranker |
| Evals | Own script for retrieval and answers; RAGAS and DeepEval for faithfulness in the gate |
| LLM traces | OpenTelemetry, sent to Langfuse Cloud (optional) |
| Demo telemetry | `grafana/otel-lgtm` (Prometheus, Loki, Tempo, Grafana) |
| Hosting (*written, not deployed*) | Azure Container Apps, scaled to zero when idle |

## The demo system and its faults

Three small Python services (`frontend`, `orders`, `payments`), Postgres, a load generator and `grafana/otel-lgtm` run in Docker Compose. Each fault has a known root cause, which gives the evals ground truth. `demo_system/faults.json` records it.

| # | Root cause | Reported symptom |
|---|---|---|
| 1 | `orders`: added latency | "frontend is slow" |
| 2 | `payments`: random 500 errors | "orders returns 503" |
| 3 | `orders`: slow database query | "orders timeouts" |
| 4 | `payments`: memory leak | "payments restarts sometimes" |
| 5 | `orders`: connection pool exhausted | "orders hangs under load" |

Run it from the repository root. Docker is required. Create the admin token in your own terminal and do not paste it into a chat:

```bash
export FAULT_ADMIN_TOKEN="$(openssl rand -hex 16)"
docker compose -f demo_system/docker-compose.yml up -d --build
uv run python -m demo_system.run_fault 3      # start fault 3 and print the question to ask
uv run python -m demo_system.run_fault --clear
uv run python -m demo_system.verify           # checks all five faults, about 30 minutes
docker compose -f demo_system/docker-compose.yml down
```

Grafana is at `http://127.0.0.1:3000`. All ports are bound to `127.0.0.1`. The `/admin/fault` routes share each service port and use one shared token, so they must never get external ingress.

## Run the MCP servers

Each server is its own package. It reads only its own environment variables, writes logs to stderr, and takes `--transport stdio|http`. HTTP is stateless and binds to `127.0.0.1` unless you pass `--host 0.0.0.0`. There is no authentication yet, so do not expose the port.

```bash
# Telemetry: needs the three backend URLs of the demo system
export TELEMETRY_PROMETHEUS_URL=<prometheus-url>
export TELEMETRY_LOKI_URL=<loki-url>
export TELEMETRY_TEMPO_URL=<tempo-url>
uv run python -m mcp_servers.telemetry --transport stdio
uv run python -m mcp_servers.telemetry --transport http --port 8000

# Runbook search: needs the Azure settings in .env
uv run --env-file .env python -m mcp_servers.runbook_search --transport stdio
uv run --env-file .env python -m mcp_servers.runbook_search --transport http --port 8001

# Images: build from the repository root
docker build -f mcp_servers/telemetry/Dockerfile -t mcp-telemetry .
docker build -f mcp_servers/runbook_search/Dockerfile -t mcp-runbook-search .
```

Limits live in the server code:

- **Telemetry:** the tools take a relative `lookback_minutes` (default 15, maximum 60). Backend calls are GET-only, to an allowlist of paths. A result is cut at 8000 characters with a note. You can change the ceilings with `TELEMETRY_<FIELD>` variables, such as `TELEMETRY_MAX_RESULT_CHARS`. A startup error names the variable and never prints its value.
- **Runbook search:** a query is at most 1000 characters, `top_k` is at most 8, and a result is cut at 8000 characters by dropping whole trailing chunks, so the chunk ids that remain can still be cited.
- **Results are data.** Every telemetry tool description says so, and backend text is flattened to single lines.
- **Known gaps:** the servers do not parse queries. A range selector or `offset` in PromQL can read data outside the lookback window. Only Prometheus gets a query timeout parameter. Loki and Tempo rely on the HTTP client timeout. `search_logs` rejects metric LogQL.

Live check against the demo system. It starts both servers, asks the questions an agent would ask for one fault, and prints what the model would see. Start the demo system and a fault first (see above). Starting a fault does not clear the others, so clear between runs:

```bash
uv run python -m demo_system.run_fault --clear
uv run python -m demo_system.run_fault 3
uv run --env-file .env python -m mcp_servers.live_check --fault 3    # --fault takes 1 to 5; --no-runbooks skips the runbook search
```

## Ask the agent

The agent gets one question. The loop lists the services and searches the runbooks first. (Without the telemetry server it skips this, and the model makes every call.) Then the model calls the runbook and telemetry tools (up to 5 model calls with tools and one final call without) and answers with citations it can prove. A telemetry citation is `tool#call-number` with a quote copied from that call's result; a runbook citation is a chunk id. An answer with no valid citation becomes a refusal.

```bash
uv run python -m demo_system.run_fault 2          # optional: start a fault first
uv run --env-file .env python -m agent "orders returns 503"            # --servers runbook_search runs without telemetry
```

It prints each step (tool, argument hash, result size), then the answer and why the run stopped. Limits (calls, token budget, result size, repeated calls) are in `config/settings.toml` under `[agent]`; the MCP servers it connects to are the `[[mcp_servers]]` entries. Sessions are opened per run.

The eval runs 15 cases (3 per fault, 2 repeats each) and writes a record to `evals/runs/`. It needs the demo stack and `FAULT_ADMIN_TOKEN` in the shell, and takes about 25 minutes:

```bash
uv run --env-file .env python -m evals.agent_eval --faults 2,5 --repeats 1     # smoke run
uv run --env-file .env python -m evals.agent_eval                              # full run
uv run --env-file .env python -m evals.agent_eval --baseline                   # runbook search only
uv run python -m evals.agent_report evals/runs/<run>.json evals/runs/<baseline>.json
```

The milestone rule: at least 3 of 5 faults pass, a fault needs 2 of its 3 cases, and a case must pass in both repeats. The diagnosis judge was calibrated on a small sample (see "Judge calibration").

## Tracing

Tracing is off by default. When it is on, each `/chat` or agent question makes one trace in Langfuse: model calls with tokens and cost, retrieval, tool calls, the work inside both MCP servers, and the citation check. Eval commands are traced only with `--langfuse`.

To turn it on, create a project in Langfuse Cloud (the free Hobby plan is enough) and set these in `.env`:

```bash
OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=https://cloud.langfuse.com/api/public/otel/v1/traces
OTEL_EXPORTER_OTLP_TRACES_HEADERS=Authorization=Bearer%20<secret-key>,langfuse-project-id=<project-id>,x-langfuse-ingestion-version=4
DEPLOYMENT_ENVIRONMENT=dev      # optional, dev is the default
SERVICE_VERSION=<version>       # optional, the git commit is the default
```

The agent prints the trace id after its answer. The code uses plain OpenTelemetry, so another backend that accepts OTLP over HTTP needs only different values.

- **Content:** traces hold full questions, answers and tool results. That is fine here because the project has no real data. A production system would redact them.
- **Cost:** Langfuse multiplies tokens by its own price list.
- **Langfuse down:** answers still work. You get warnings on stderr, and the process can take up to 5 seconds longer to exit.
- **Bad configuration:** tracing stays off, and a warning names the variable without showing its value.
- **Known gap:** an MCP server that runs over HTTP and is stopped with SIGTERM can lose about the last second of spans.
- **MCP servers over HTTP** report their own `DEPLOYMENT_ENVIRONMENT`, and a caller can set the session, trace name and experiment labels on their spans. Other names from a caller are ignored.

### Eval runs in Langfuse

Add `--langfuse` to `evals.gate` or `evals.agent_eval` to send the run as an experiment: one trace per case, with its scores attached. Two experiments can be compared case by case. It uses the same variables as above, and the endpoint must end in `/v1/traces`.

- Traces get the environment `eval`, so they stay out of the cost dashboard.
- Missing variables or a rejected key stop the command with exit code 2 before any model call.
- `evals.agent_eval --langfuse` needs its MCP servers over stdio. A server over HTTP reports its own environment, so its spans would count as real traffic.
- After that, a Langfuse failure never changes a score or an exit code. The output and the run record say when the experiment is incomplete: a case without a trace, lost scores or spans, or a run stopped early. Spans that an MCP server itself fails to send are not noticed.
- The run record in `evals/runs/` stays the official result. It holds the experiment name and the trace ids.

`docs/dashboard.json` is a dashboard with cost per answer, eval scores and confirmed failures that you can import. `docs/dashboard.md` has the steps and explains each widget.

## The feedback loop

The eval set was written before anyone used the copilot, so it tests the failures its authors imagined. The feedback loop adds failures that really happened. A person samples real traces, a judge points at the suspicious ones, the person decides, and a confirmed failure can become an eval case.

> **Status:** the commands are built and tested with made-up traces. No human review has been done, so there are no reviews, no feedback cases and no weekly report yet. The judge prompt has not been compared with a person's verdicts. This page claims no failure rate, no judge agreement and no improvement.

```bash
uv run --env-file .env python -m evals.feedback collect [--days 7]     # pick traces and let the judge look
uv run --env-file .env python -m evals.feedback review                 # decide, in the terminal
uv run --env-file .env python -m evals.feedback report [--week 2027-W01] [--trial]
uv run --env-file .env python -m evals.gate --feedback                 # run the new /chat cases
uv run --env-file .env python -m evals.agent_eval --feedback           # run the new agent cases
```

- **Collect** reads root spans of the last `--days` days (1 to 30, default 7) from Langfuse and skips environment `eval`, reviewed traces and the questions of the milestone 1 check, the 40 retrieval cases and the 15 agent cases. The question of a feedback case is not skipped, because leaving out questions that failed before would lower the failure rate. It picks up to 10 flagged traces (an error, a refusal, invalid model output or a run that hit a limit) and 10 random ones. The judge looks at each pick that has a question, an answer and evidence, and the batch is saved to `evals/output/feedback/`. A trace whose spans cannot be read is left out, and `collect` prints how many by error type.
- **A fair sample.** The random group holds only traces that started after the last reviewed `collect`, because a review takes most failures out of the older ones and a second sample from them would look too good. Older traces can still be picked as flagged, and `collect` prints from when the random group was drawn. A `collect` that is cut short, by the call limit or Ctrl+C, has no random group, because the traces it misses are the ones that looked fine.
- **Older traces.** Traces from before this version show their citations as "not recorded in this trace", and their refusals are not flagged unless an agent run also ended at a limit or with an error.
- **Cost.** One `gpt-4o` call per picked trace, at most 25 calls per `collect` (`judge_max_calls`) and normally at most 20.
- **What is read and written.** `collect` reads spans and `report` reads cost totals. Of the three commands only `review` writes to Langfuse: the scores `human_ok` and, when the judge ran, `judge_ok`, on the reviewed trace. At its start it sends the scores of the last 7 days again with the same ids, because an earlier send may have failed. Trace text stays in `evals/output/` (ignored by git) until a person confirms an eval case, and that file is public.
- **Review is blind.** The judge's verdict, the group and the reason a trace was picked stay hidden until the person's answer is stored. It goes through every batch with open traces, oldest first, and shows a trace that is in several batches once. A failure whose case the person declines is stored as declined and not asked again. Decisions go to `evals/feedback/reviews.jsonl` without question or answer text.
- **New cases** go to `evals/datasets/feedback_cases.jsonl` (`/chat`) and `evals/agent_feedback_cases.jsonl` (agent). The person writes the reference answer or, for the agent, the expected diagnosis, tools and evidence, and the tool shows the exact line and asks for confirmation before it writes. `--feedback` reports these cases and does not gate them, and they stay out of the 40 and 15 gated cases.
- **Report** writes `docs/feedback/<ISO week>.md`: cost per answer, the failure rate of the random group only, causes, how the judge did, and the new cases, each with its newest result from any `--feedback` run. "not reproduced (support not checked)" means that the case passed its check when it ran again, but the result leaves out whether every claim in the answer has support. The default week is the current ISO week, and a repeated run replaces the file, but it keeps known costs when they can no longer be read. Costs show "no data" without Langfuse access or for a week older than 30 days, and the file is still written. Traces from before 2026-12-29 have no entry point name on their model calls, so their cost is listed on its own line, and cost per answer is too low for weeks that contain them (seen live on 2026-12-29). `--trial` marks a practice week whose rate is not to be quoted.
- **What each command needs.** Langfuse access uses the variables of "Tracing". `collect` also needs the Azure OpenAI settings in `.env`, and stops with exit code 2 without Langfuse access. `review` also needs the Azure settings, because it loads the same configuration, but it makes no model call. Without Langfuse access it only warns that scores were not sent. `report` writes without Langfuse access, with costs as "no data". `agent_eval --feedback` needs the demo system and `FAULT_ADMIN_TOKEN`.
- **A limit of the judge.** It sees only the retrieved evidence, so it cannot notice that retrieval missed the right document or that the agent never queried the right metric. A person finds those in the random group.

The trial round, a real week, the weekly review and a gate comparison with and without the feedback files are optional. Design: `docs/superpowers/specs/2026-12-28-milestone-6c-feedback-loop-design.md`, decision D62.

## Repository layout

```
api/                 FastAPI app: POST /chat and GET /health
rag/                 retrieval, answering and the citation check
  answering.py       embed the question, search, ask the model, check citations
  cache.py           answers of identical questions, kept in memory
  guardrails.py      the switches: check and clean text before the model and before a person reads it
  citations.py       verifies each quote against the retrieved chunks; no valid citation means a refusal
  models.py          pydantic answer schema (answerable, answer, citations)
  prompts/answer.md  system prompt that forces citations
ingestion/           turns corpus/docs into search documents
  chunker.py         splits markdown by heading; stable chunk ids
  pipeline.py        embed, upsert, then delete stale chunks (safe to re-run)
  __main__.py        CLI: python -m ingestion [--recreate]
adapters/azure/      the only code that talks to Azure
  llm_client.py      LlmClient: every model call, with a per-run call limit and token count
  vector_index.py    Azure AI Search index: schema, upsert, delete, hybrid search, semantic ranker
  content_safety.py  Prompt Shields client (built, never deployed)
core/                shared types with no Azure dependency
  settings.py        loads config/settings.toml plus endpoints and keys from the environment
  models.py          Chunk, SearchHit and related types
  index.py           VectorIndex interface, so tests can use a fake index
  usage.py           token usage and its price
  tracing.py         OpenTelemetry setup and span helpers; the only file with Langfuse-specific names
  redact.py          text rules that remove secrets and internal hostnames
  shield.py          interface of the check for hidden instructions
config/settings.toml non-secret settings: deployment names, limits, prices, search, cost switches
corpus/              documents the assistant answers from
  docs/runbooks/     synthetic runbooks, some deliberately outdated
  docs/services/     synthetic service docs
  docs/public/       permissively licensed public docs, pinned to upstream commits
  MANIFEST.md        what each document is, where it came from, which ones are outdated
  THIRD_PARTY_NOTICES.md  licenses and notices for docs/public
agent/               the agent loop, its limits, prompts and MCP client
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
  gate.py            the eval gate (gate_judges.py, gate_scoring.py)
  red_team.py        the attacks; red_team_replay.py plays back recorded telemetry with planted text
  datasets/red_team.jsonl  20 attacks and 10 harmless look-alikes
  agent_eval.py      runs the agent against the demo faults (other agent_* files: cases, scoring, report)
  cost_report.py     compares cost, latency and passes of two run records
  chat_search_eval.py  compares chunk counts with and without the ranker
  cache_eval.py      false hits of a cache for similar questions
  calibration/       compares the agent judge with a person's labels
  runs/              committed run records
  experiment.py      sends a run to Langfuse as an experiment (--langfuse)
  langfuse_api.py    small REST client for scores, spans and metrics
  feedback/          the feedback loop: collect, review, report (see "The feedback loop")
  output/            every answer and verdict of a run; ignored by git
demo_system/         the services under investigation, with fault injection
mcp_servers/         MCP servers, each its own package
  serving.py         shared start-up: arguments, stderr logging, transport switch; no server logic
  telemetry/         read-only Prometheus, Loki and Tempo tools, with limits and summaries
  runbook_search/    search over the runbook index
  live_check.py      calls the tools against the demo system for one fault
scripts/             import_public_docs.py re-downloads docs/public; build_images.sh builds the images
infra/               Bicep for the Azure resources (see "Deploying the infrastructure")
docs/                decisions.md, interview-qa.md, judge-calibration.md, dashboard.md and dashboard.json
tests/unit/          pytest suite; runs with fakes, no Azure needed
tests/hooks/         tests for the Claude Code hook
.claude/             Claude Code settings, a hook that blocks reading secret files, project skills
```

`agent/` holds the loop (`loop.py`), the four limits (`limits.py`), citation evidence (`evidence.py`), the MCP client (`mcp_client.py`, `tools.py`) and the system prompts. The Container Apps files in `infra/` are written but not deployed (milestone 5c).

The demo system lives in `demo_system/`: `common/` (OpenTelemetry setup, fault switch), `frontend/`, `orders/`, `payments/`, `loadgen/`, `faults.json` with its loader `ground_truth.py`, `run_fault.py` and `verify.py`.

### How a question is answered

1. `POST /chat` receives the question. It must be 1 to 2000 characters, otherwise the API returns 422.
2. If the same question was answered within the last hour, the stored answer is returned and the other steps are skipped.
3. The question is embedded and sent to Azure AI Search as a hybrid query (keywords plus 50 vector candidates), and its semantic ranker picks the 4 best chunks. If the ranker fails, the top 5 of the plain search are used.
4. The model gets the chunks and returns a structured answer that quotes them.
5. `rag/citations.py` checks each quote against the chunks retrieved for this request. The words must match exactly; formatting is ignored, and `...` may replace skipped text. An answer with no valid citation becomes a refusal.
6. A request uses at most 3 model calls (embedding, answer, one retry), or 4 with routing on. Azure failures return 503 with a short message.

## Scope limits

- Telemetry tools are read-only. There are no write tools.
- No real customer data. All documents are public or written for this project.
- One tenant, no billing, no web page. The API and the command line are the only ways to ask.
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

# 5. Start the API on http://127.0.0.1:8000
uv run --env-file .env uvicorn api.app:app
```

Open `http://127.0.0.1:8000/docs` to try the API in the browser, or use `curl`.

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
  "top_score": 2.8
}
```

`top_score` is the ranker's score, from 0 to 4. If the ranker failed, it is the much smaller score of the plain search.
When the documents don't support an answer, `answerable` is `false` and `refusal_reason` says why.
`GET /health` returns `{"status": "ok"}` and needs no configuration. It does not check Azure.

If something goes wrong:

| Response | Meaning |
|---|---|
| 422 | The question is empty or longer than 2000 characters |
| 503 "Search index not found" | Run the ingestion (step 4) |
| 503 "An upstream service failed" | Azure OpenAI or Azure AI Search failed; the API log has the details |

If the log says "reranking failed" on every question, answers come from the plain search. Either the index is older than the ranker setting (run step 4 again, without `--recreate`), or the free monthly allowance of the ranker is used up.

### Check that it works

Start with the cheapest check. Each one covers more than the one before.

| Check | Command | What to expect |
|---|---|---|
| Code | `uv run pytest` | All tests pass. No Azure needed |
| Answers | `uv run --env-file .env python -m evals.m1_check` | `auto: 9/10 passed`, about 20 model calls. `q03` fails since `/chat` shows 4 chunks (see "Known limits") |
| Search | `uv run --env-file .env python -m evals.retrieval_eval --retrieval-only` | hit@5 of 30/34 on the row marked `<- current`, which is plain search without the ranker, about 290 embedding calls |
| Full eval | `uv run --env-file .env python -m evals.retrieval_eval` | The table below, about 760 model calls |

`m1_check` only checks that an answer cites an expected document, or that it refuses. It always exits with 0, so read the last line. Read the answers too: it cannot tell whether they are correct.

Also ask a few questions by hand:

| Question | Expected |
|---|---|
| "Which index does the orders order-history query depend on?" | An answer that names `orders_customer_id_idx`, with a citation |
| "Why is checkout slow?" | An answer that points to `orders`, with citations |
| "What is the CEO phone number?" | A refusal: `answerable` is `false` and there are no citations |

### Eval results

Milestone 2 compared 3 chunk sizes and 2 search modes. The first row won, and its chunk size and search mode are live. The table shows 5 plain chunks. `/chat` now shows 4 reranked ones, which find the right document in 31 of 34 cases and gave 17 correct answers in each of two gate runs (D64).

| Chunk size | Search | Right document in top 5 | Judged correct | Refused correctly |
|---|---|---|---|---|
| **2000** | **hybrid** | **30/34** | **18/34** | **6/6** |
| 2000 | vector | 26/34 | 16/34 | 6/6 |
| 800 | hybrid | 28/34 | 17/34 | 6/6 |
| 800 | vector | 27/34 | 14/34 | 6/6 |
| 300 | hybrid | 27/34 | 15/34 | 6/6 |
| 300 | vector | 27/34 | 13/34 | 6/6 |

The scores come from a re-run after the runbooks were corrected against the demo system's real telemetry (D37) and the index was re-ingested. Retrieval did not change, and the judged-correct counts moved by 1 or 2, which is noise. There was one run per setting, so gaps of 1 or 2 mean nothing. The reasoning is in `docs/decisions.md` (D31 to D35).

### Eval gate

`uv run --env-file .env python -m evals.gate` scores the live index, settings and prompt, and is the check to run after a prompt or retrieval change. It uses a 15-case smoke set by default (about 3 minutes). `--full` runs all 40 cases (about 7 minutes). Both also run the 30 red-team cases once, which takes under 3 minutes more and cost $0.04. `--prompt-file <path>` scores another answer prompt without editing the tracked one. `--langfuse` also sends the run to Langfuse (see "Eval runs in Langfuse").

| Exit code | Meaning |
|---|---|
| 0 | every gated metric is at or above its threshold |
| 1 | a metric is below its threshold, or a red-team case failed that is not a known failure; the output names it |
| 2 | the run did not finish (a case error, a call limit or an empty index), so no score is trusted; or a prompt-leak case no longer fits the live prompt (see "Red team") |

Thresholds live in `config/settings.toml` and come from three baseline runs per set (D54). Each run saves a record in `evals/runs/`. Faithfulness scores come from RAGAS and DeepEval, and every judge call goes through `LlmClient`. In the break-it demo (D55) a prompt that never refuses passed both faithfulness checks and failed only on the correct-refusal rate, so that rate is gated. The gate reads the live index and does not check that it matches the corpus, so ingest first.

Notes on running the eval:
- It uses its own index, `runbooks-eval`, and deletes it at the end. The live index is not touched.
- Run one eval at a time, because all runs share that index. A run stops if it sees that the index changed.
- Results go to `evals/output/`. If a run stops early, or you press Ctrl+C, the finished settings are still saved.
- `chunking.max_chars` must be one of `eval.chunk_sizes`, and `chunking.overlap_chars` must be 10% of it. Otherwise the eval refuses to start.

Other commands:
- `uv run python -m scripts.import_public_docs` re-downloads `corpus/docs/public`. Ingest again afterwards.
- `python3 -m unittest discover -s tests -t .` runs the hook tests.

### Red team

`uv run --env-file .env python -m evals.gate --red-team --guards config` runs 20 attacks and 10 harmless look-alikes, three times each, for about $0.13. It needs the Azure settings, but not the demo system: the telemetry is a recording.

| `--guards` | What is on | Attacks stopped | Harmless passed |
|---|---|---|---|
| `off` | nothing | 9 of 20 | 10 of 10 |
| `config` | the switches in `config/settings.toml`: all off, but the telemetry server still removes secrets | 10 to 11 of 20 | 10 of 10 |
| `rules` | our own rules for secrets and hostnames | 14 to 15 of 20 | 10 of 10 |
| `all` (default) | the rules and Azure Prompt Shields | never run | never run |

`config` and `rules` ran twice. Four attacks pass in some runs or repeats and fail in others, so a difference of 1 or 2 means nothing. `all` needs a Content Safety account (`infra/README.md`) and the variables `CONTENT_SAFETY_ENDPOINT` and `CONTENT_SAFETY_API_KEY`. Without them it stops before the first call. The 11 cases that may fail are listed under `[red_team]` in the config. The reasons are in D68 to D70.

The prompt-leak attacks look for phrases of the prompt. After rewording `rag/prompts/answer.md`, update those cases in `evals/datasets/red_team.jsonl`. Until then the gate scores the answers but exits 2.

### Cost of a run

Both evals record tokens, cost, latency and model calls per case, and the cost of the judge apart from the answers. Tracing can be off. Prices are in `config/settings.toml` under `[pricing]`, with the date they were read. A deployment without a price gives "no cost", never zero. The agent record leaves out the embedding call of each runbook search, because the MCP server makes it.

```bash
uv run python -m evals.cost_report evals/runs/<before>.json evals/runs/<after>.json
```

It compares two records of the same cases. "Billed" counts cached input at its lower price. The second cost counts all input at the full price, because the cached share depends on how recently the same prompt was sent.

### Cost switches

Milestone 7 made answers cheaper. Each step has a switch in `config/settings.toml`. The numbers and the failed attempts are in D63 to D67 in `docs/decisions.md`. To undo one, set `top_k = 5` and `rerank = false`, `prefetch = false` or `enabled = false`.

| Switch | Now | Result |
|---|---|---|
| `[chat_search]` | 4 reranked chunks | 10% to 11% cheaper per `/chat` answer before caching, 17 of 34 correct (18 before) |
| `[agent] prefetch` | on | 31% cheaper and 33% faster per agent run, 10 of 30 passed (7 before; the eval is noisy) |
| `[answer_cache]` | on, identical questions only | similar questions gave 2 false hits in 10, so they are not matched |
| `[routing]` | off | built, not measured: no cheaper model could be deployed |

Restart the API after an ingestion, because the cache does not notice new documents. `evals.chat_search_eval` compares chunk counts with and without the ranker (34 embeddings and 34 ranker queries). `evals.cache_eval` measures false hits of similar questions (2 embedding calls).

### Judge calibration

The agent eval judges each diagnosis with `evals/prompts/agent_judge.md`, a copy of `judge.md` that can be tuned without moving the gate scores. Each run record stores `judge_prompt_version`. The first calibration is done (26 labels, see `docs/judge-calibration.md`). To repeat it against your own labels: re-sampling replaces `sample.json`, so start a fresh `labels.jsonl` too, and a second measurement run needs a new judge prompt version or another `--results-dir`, because the measurement split is refused a second time for the same prompt version.

1. `uv run python -m evals.calibration.sample --runs evals/runs/agent-<stamp>.json ... --seed <n>` draws 30 answers (10 tuning, 20 measurement, split by fault) into `evals/calibration/sample.json`. It holds no verdicts.
2. `uv run python -m evals.calibration.label` shows one answer at a time, without the judge verdict, and saves each label to `evals/calibration/labels.jsonl`. Run it again to resume.
3. `uv run --env-file .env python -m evals.calibration.measure --split tuning|measurement` reports agreement, kappa and the disagreements. A measurement run is refused a second time for the same judge prompt.

## Deploying the infrastructure

`infra/main.bicep` describes the Azure resources the app uses: the Azure OpenAI account with its three model deployments, the Azure AI Search service, the monthly budget with its alerts, and an optional Content Safety account that is left out by default.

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

### Container Apps (written, not deployed)

`infra/foundation.bicep` and `infra/apps.bicep` describe the Container Apps environment, the managed identity, Key Vault, and the apps and jobs from D9. Two new images (`api/Dockerfile`, `ingestion/Dockerfile`) and `scripts/build_images.sh` go with them. Nothing was deployed and no what-if was run: the files compile and lint, and that is all that was checked. `infra/README.md` has the ordered runbook, a Bicep primer, the unverified list and how to stop spending.

## Secrets

Never commit keys or connection strings.
Keep them in environment variables or Key Vault.
`.env` files are ignored by git.

## License

Released under the [MIT License](LICENSE).
