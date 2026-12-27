# Decision log: Runbook Copilot

This file records each design decision: what was chosen, what else was considered, and why.
It comes from a design review of `ai-engineer-learning-path.md`.
Update it after every milestone. Add new decisions, and change a decision's status when it turns out wrong.

Status values:
- **Decided**: chosen in the review.
- **Verify**: the choice depends on a fact that was not confirmed. The fact is listed in the decision.

---

## Goal and scope

### D1. The goal is learning and interview preparation
- **Decision.** Build the project to learn how an AI engineer builds a real system. Be able to explain what was done, how and why. No live demo. No public audience. No hard deadline.
- **Alternatives.** A portfolio project polished for strangers. A two-week deadline.
- **Why.** The reader is you, before an interview. The study notes matter more than a polished demo. A deadline would force cuts in the parts that teach the most.
- **Status.** Decided.

### D2. Skip the courses
- **Decision.** Learn by building. Use free docs as reference when stuck.
- **Alternatives.** Buy the Udemy courses from the learning path.
- **Why.** You prefer practical work to watching video. The courses also overlap, since three are by one author.
- **Status.** Decided.

### D3. No fine-tuning
- **Decision.** Remove QLoRA, vLLM, AKS, GPU compute and milestone 9 (the router model).
- **Alternatives.** Keep milestone 9 as an optional experiment.
- **Why.** You are not interested in fine-tuning. Most AI engineer work is retrieval, agents, evals and observability. Removing it also removes the most expensive Azure resources.
- **Status.** Decided.

---

## Code stack

### D4. Plain `openai` SDK and the `mcp` SDK, no Semantic Kernel
- **Decision.** Python 3.12. The `openai` SDK calls Azure OpenAI. The `mcp` Python SDK handles MCP. The agent loop is written by hand.
- **Alternatives.** Semantic Kernel (the original plan). LangChain or LangGraph.
- **Why.**
  - The agent loop is about 50 lines. A framework hides it.
  - Semantic Kernel for Python is less mature than the .NET version. I did not verify the current gap.
  - You learn more from a loop you wrote. You can also explain every line in an interview.
- **Keep in mind.** `LlmClient`, `VectorIndex` and `BlobStore` stay as small interfaces, so a framework or another cloud can be added later.
- **Status.** Decided.

---

## Azure setup and budget

### D5. Region, models and deployments
- **Decision.** Region: Sweden Central. Subscription: "Azure subscription 1".

| Deployment | Role | TPM |
|---|---|---|
| `gpt-4.1-mini` | answer and agent model | 100K |
| `gpt-4o` | judge in evals | 50K |
| `text-embedding-ada-002` | embeddings, vector size 1536 | 120K |

- **Alternatives.**
  - Poland Central. It has the older models but lacked the newer ones in the docs I read.
  - `gpt-4.1` as judge. You could not deploy it, because its quota was 0.
  - `text-embedding-3-small`. It did not appear in your model list.
  - `gpt-6.1-sol` as judge. I could not confirm it exists in the docs.
- **Why.**
  - Sweden Central had the widest model coverage in the tables I read. Those tables were an older snapshot.
  - A judge only needs to be stronger than the answer model.
  - `ada-002` works fine for about 50 documents.
- **Keep in mind.** Keep deployment names in config, not in code. If you change the embedding model, re-embed all documents and re-run the evals, because scores change.
- **Status.** Decided. Verify current prices before you budget.

### D6. A quota is a speed limit, and a budget is only an alert
- **Decision.** The spending limit is 50 USD. Azure budgets only send alerts. They do not stop spending. Use these brakes together:
  1. A budget with alerts at 50%, 80% and 100%.
  2. A call counter in `LlmClient` that stops an eval run after a set number of calls.
  3. A moderate TPM on each deployment, which slows a runaway loop.
  4. Check the cost after every milestone.
- **Alternatives.** An automation that deletes resources at 100%. It is a hard stop, but it takes about an hour to build. Add it only if the alerts prove too slow.
- **Why.** Quota limits tokens per minute. It does not limit total tokens or dollars.
- **Status.** Decided.

### D7. Azure AI Search on the Free tier
- **Decision.** Use the Free tier. The index has a vector field of 1536 dimensions plus keyword fields.
- **Alternatives.** Basic tier. From memory it costs roughly 70 USD or more per month. That would use more than the whole budget.
- **Why.** About 50 documents fit in the free limits (I recall about 50 MB and 3 indexes).
- **Status.** Decided (milestone 1). Verified on Microsoft Learn: 50 MB storage, one free service per subscription, and the service may be deleted after long inactivity. Verified live: a hybrid query (keyword plus vector) works on Free (D25). The index-statistics endpoint lags minutes behind writes on Free, so storage numbers appear late. Semantic ranker not used yet.

### D8. Langfuse Cloud on the free plan, no Azure Monitor
- **Decision.** Send the copilot's own traces to Langfuse Cloud, free plan. Skip Azure Monitor for these traces.
- **Alternatives.** Self-host Langfuse. It needs several services and about a day of setup. Add Azure Monitor as a second exporter.
- **Why.** Cloud is ready in minutes. You already know Azure Monitor from your work, so it adds little learning. Sending to two places doubles the setup.
- **Keep in mind.** Instrument with OpenTelemetry once, so adding another exporter later is one change.
- **Status.** Verify the free plan's monthly usage limit after the first eval run. Move to self-hosting only if it is too small.

---

## Hosting

### D9. Everything on Container Apps, scaled to zero
- **Decision.**
  - Run the frontend, orders, payments, Postgres, LGTM and the copilot API as apps in one Container Apps environment.
  - Default: min replicas 0, max replicas 1.
  - While testing, set min replicas to 1 on the demo apps, then set it back to 0.
  - Data loss on a cold start is accepted.
  - The load generator is a Container Apps Job. A person starts it by hand. It stops after about 15 minutes.
  - Each service has `POST /admin/fault`, protected by a secret. A helper script starts the load, sets the fault and prints the question.
- **Alternatives.** A small VM that you start and stop. Run the demo system only on your laptop.
- **Why.** It is cheap, because idle apps cost almost nothing. You accepted losing telemetry on restart.
- **Consequences.**
  - Scale to zero wakes on traffic, not on a schedule. A load generator that never stops keeps everything awake.
  - After a cold start the telemetry is empty. Generate load for about 10 minutes before you ask the agent.
  - Container Apps runs each container as its own app. The Compose file does not carry over directly.
- **Status.** Verify early that OTLP traffic reaches LGTM through Container Apps ingress. Also verify the current pricing and free allowance.

### D10. MCP over stdio first, remote later, with a shared secret
- **Decision.** Start with both MCP servers as child processes inside the API container (stdio). Later move them to their own apps over HTTP. The change must be configuration only. Seven rules make it possible:
  1. The agent reads a list of servers from config: name, transport, command or URL, auth.
  2. Each server is its own Python package with its own entrypoint. It never imports API code.
  3. Each server reads only its own environment variables. Test each with a clean environment.
  4. The transport is a startup option: `--transport stdio|http`.
  5. Servers keep no session state in memory.
  6. Servers never write to stdout in stdio mode. Logs go to stderr.
  7. One contract test runs against every transport.
- **Auth.** A shared secret bearer token first. The `auth` field exists in the config from the start. Stdio ignores it. Entra ID with managed identity is a stretch goal.
- **Limits.** Time range, result size and query cost are enforced in the server code, not in the prompt.
- **Alternatives.** HTTP from day one. It costs three apps, three cold starts and auth work before you have a working agent.
- **Why.** Stdio is the fastest way to a working agent. The seven rules stop the later switch from becoming a rewrite.
- **Status.** Decided. Verify the exact transport flags in the `mcp` SDK docs when you build.

---

## Data

### D11. Document mix
- **Decision.** About 45 documents:
  - 10 runbooks for the five fault scenarios, drafted with an LLM and edited by hand.
  - 10 documents about the three demo services.
  - 20 public postmortems and runbooks, as realistic noise.
  - 5 outdated or wrong documents, to test whether the agent is fooled.
- **Alternatives.** Only public documents.
- **Why.** Public documents do not mention your services. Without matching runbooks the agent can never combine documents and telemetry, and that is its main job.
- **Status.** Decided.

### D12. Five fault scenarios
Each scenario has a root cause in one service and a symptom the user reports.

| # | Root cause | Reported symptom | Evidence |
|---|---|---|---|
| 1 | `orders`: added latency | "frontend is slow" | slow span in `orders` traces |
| 2 | `payments`: random 500 errors | "orders returns 503" | errors in `payments` traces and logs |
| 3 | `orders`: slow database query | "orders timeouts" | long database span, query-time metric |
| 4 | `payments`: memory leak | "payments restarts sometimes" | rising memory metric, out-of-memory log line |
| 5 | `orders`: connection pool exhausted | "orders hangs under load" | pool-in-use metric at maximum, waiting logs |

- **Alternatives.** The original list had a crash loop instead of pool exhaustion.
- **Why.**
  - A crashed service sends no telemetry over OTLP, so the agent would see only silence.
  - Scenario 2 puts the root cause in a different service than the symptom. That is where an agent beats a plain search.
  - Scenario 5 looks like scenario 1 but has a different cause. It tests whether the agent tells them apart.
- **Needs.** The services must export a process memory metric and a connection pool metric. Each eval case records the expected service, cause and proving signal.
- **Status.** Decided.

---

## Evals

### D13. RAGAS and DeepEval, LangSmith skipped
- **Decision.** Use both RAGAS and DeepEval. LangSmith is optional and skipped for now. A note in the learning path says where it fits: next to the Langfuse work in milestone 6.
- **Alternatives.** Only DeepEval. I recommended this to keep one learning curve. You chose both.
- **Why.** You want to compare the tools. LangSmith appears in many job offers, but the skills transfer from Langfuse.
- **Status.** Decided. Verify the current features of both libraries before you rely on my descriptions.

### D14. What the judge sees and how it is calibrated
- **Decision.**
  - The judge receives only the final diagnosis, a short evidence summary and the expected root cause. It never receives raw logs or traces.
  - Label 30 real answers by hand after milestone 3. Mix: 10 clearly good, 10 clearly bad, 10 borderline.
  - Split: 10 answers to tune the judge prompt, 20 for the final measurement.
  - Report percent agreement and the list of disagreements. Aim for about 80%.
  - Store the result with the judge prompt version.
- **Alternatives.** 50 labelled answers, as in the original plan. Give the judge the full transcript.
- **Why.**
  - Raw telemetry is 20K to 40K tokens per call. At 50K TPM that makes evals take hours and hit rate limits. It also costs more.
  - 30 answers show a pattern in half the time.
  - Measuring on the tuning set would inflate the agreement number.
- **Status.** Decided.

### D15. Evals run on demand, with run records
- **Decision.**
  - No CI pipeline. All evals run from one local command.
  - RAG evals run on demand.
  - Agent evals run live against the demo system on Container Apps, with min replicas set to 1. Wait for a warm-up check and run each case 3 times.
  - The eval command exits with an error when scores drop below thresholds.
  - Every run saves a timestamped record in `evals/runs/`: model names, prompt text, config, scores and failed cases. Commit the records.
  - Build and deploy with local scripts, such as `az acr build` and the Azure CLI or Bicep.
- **Alternatives.** GitHub Actions on every pull request. Recorded telemetry fixtures replayed in CI. You chose live runs.
- **Why.** Live runs test the whole system. They cost more and are flakier, so the 3 repeats and the warm-up check are needed. Compare scores as relative changes.
- **Status.** Decided.

### D16. Retrieval labels point to documents, and ingestion is idempotent
- **Decision.**
  - Document id is the file path. It is stable.
  - Chunk id is the document id plus a chunk number plus a content hash. It changes when chunking changes.
  - Retrieval cases name expected documents. A hit at 5 means at least one of the top 5 chunks belongs to an expected document.
  - The 10 key cases also name an expected heading.
  - Re-running ingestion on the same files gives the same document ids and replaces old chunks. It never adds duplicates.
- **Alternatives.** Label expected chunks.
- **Why.** Chunk labels break when you change chunking, and milestone 2 does exactly that.
- **Status.** Decided.

---

## Agent behaviour

### D17. Four limits on the agent loop
- **Decision.**
  1. Max steps per question. Start with 8 model calls.
  2. A token budget per question.
  3. Each tool result is capped in the MCP server.
  4. Repeat detection: the same tool call with the same arguments twice triggers a stop or a warning.
  - When a limit hits, make one last model call without tools. It answers with the evidence found and says what is missing.
  - Log which limit ended each run.
- **Alternatives.** Stop only when the model decides to answer.
- **Why.** Without limits an agent can loop and burn tokens, which also threatens the budget. A forced final answer gives a partial but honest result that an eval can score.
- **Status.** Decided. The numbers are placeholders. Set them after the first real traces.

### D18. Refusal rule
- **Decision.**
  - The answer schema (pydantic) requires `answerable`, `answer` and `citations`. A citation is a chunk id plus a short quote.
  - Code checks that each cited chunk id was retrieved in this request.
  - An answer with `answerable: true` and no valid citation becomes a refusal.
  - The top search score is logged but does not decide anything.
- **Alternatives.** Refuse below a search score threshold. Let the model decide alone.
- **Why.** A threshold is hard to set, because scores differ by index and query. The model alone can say "true" and still guess. A citation check catches made-up sources cheaply.
- **Status.** Decided. Add a score threshold later only if the first eval run shows it helps.

---

## Observability

### D19. Tracing design
- **Decision.**
  - One trace per question. Each retrieval, model call, tool call and citation check is a span.
  - Resource attributes, set once per service: `service.name`, `service.version` (the git commit or release tag) and `deployment.environment` (`dev` or `prod`).
  - One per-request attribute: `session.id`. No user names and no free text as attributes.
  - Everything else is data inside spans.
  - Spans hold full content, because the project uses no real data. A production system would redact it.
  - Eval runs use Langfuse datasets and dataset runs. The run name is the service version plus a timestamp.
  - The cost-per-answer view shows `prod` traces and excludes dataset runs. Fall back to an `eval` environment value if that is hard.
  - Sampling is 100%, because the volume is tiny.
- **Alternatives.** Many tags per trace, such as eval run id and environment per trace. Rejected because production systems keep attributes few and stable.
- **Why.** The design copies how real teams run services. A version on every trace ties a score change to the code change that caused it.
- **Status.** Verify the current OpenTelemetry name of the environment attribute and the Langfuse dataset-run calls in the SDK docs.

---

## Process

### D20. Version control, secrets and order of work
- **Decision.**
  - Code lives in a dedicated GitHub repository. There is no CI pipeline.
  - Never commit secrets. Keep keys in environment variables or Key Vault. Add `.env` to `.gitignore` and turn on GitHub secret scanning.
  - The repository may be public, so it holds no real data.
  - Milestones 1 to 6 in order, then 7 and 8.
  - Write `decisions.md` and `interview-qa.md` after each milestone.
- **Why.** The notes are the main deliverable for your goal. Writing them at the end loses the reasons.
- **Status.** Decided.

---

## Milestone 1: ingest and answer

### D21. Hand-written ingestion and answer pipeline
- **Decision.** Our own parser, heading chunker and embedder. The index is reached through `azure-search-documents` behind a `VectorIndex` interface. The model is reached through `LlmClient`. Chunk size and search mode are config.
- **Alternatives.** A local index first (SQLite and numpy), then Azure. Azure-managed ingestion (Blob, indexer, skillset).
- **Why.** Every step can be explained. Milestone 2's chunk-size and hybrid experiments are config changes. Managed ingestion hides chunking and fights the idempotent-id rule. A local index would mean building retrieval twice.
- **Status.** Decided.

### D22. `/chat` returns one JSON body, no streaming
- **Decision.** `POST /chat` returns the validated answer in one response.
- **Alternatives.** Stream the answer, then send a validated final event. Buffer, validate, then replay as a stream.
- **Why.** The citation check must run before anything is shown. A streamed answer could turn into a refusal after the user has read it.
- **Status.** Decided.

### D23. Public documents: permissive licenses only, pinned and attributed
- **Decision.** Commit only CC BY, CC BY-SA, CC BY-NC, Apache-2.0 or MIT documents, copied from a pinned commit, with attribution front matter and `corpus/THIRD_PARTY_NOTICES.md`. `scripts/import_public_docs.py` does the copy. Anything else would be link-only.
- **Alternatives.** Link-only for everything (a fetch script). Rewriting each document in our own words.
- **Why.** The repository is public. Pinned copies keep ids stable. Link-only pages change under you.
- **Status.** Decided.

### D24. Quote check: normalised substring, elision allowed
- **Decision.** A citation is valid when its chunk was retrieved in this request and its quote appears in the chunk after normalising case, markdown markers, smart quotes and whitespace. A quote may skip text with `...` if every fragment appears verbatim, in order. Document context (D29) counts as chunk text.
- **Alternatives.** Exact substring. Fuzzy match with a similarity threshold.
- **Why.** The model drops markdown, retypes quotes and elides long passages. In the first live run the exact check turned a correct two-part answer (q07) into a refusal, because the model joined two verbatim fragments with `...`. Fuzzy matching would let paraphrases through.
- **Status.** Decided.

### D25. Hybrid search is the default on the Free tier
- **Decision.** `mode = "hybrid"`: BM25 plus a vector query, fused by Azure with reciprocal rank fusion. Scores are RRF values around 0.016 to 0.033, not similarities.
- **Alternatives.** Vector-only, if hybrid had failed on Free.
- **Why.** A throwaway test confirmed hybrid works on Free. Milestone 2 compares it with vector-only.
- **Status.** Decided.

### D26. Index key is the base64 of the chunk id
- **Decision.** The search key is the URL-safe base64 of the chunk id. `chunk_id` is stored as its own field.
- **Alternatives.** Replace forbidden characters. Use a hash as key.
- **Why.** Azure Search keys allow only letters, digits, `_`, `-` and `=`. Chunk ids contain `/`, `#` and file-name characters. Base64 round-trips, so the key can always be traced back.
- **Status.** Decided.

### D27. Tooling: `uv`, `pytest`, `ruff`
- **Decision.** `uv` manages Python 3.12 and dependencies. `pytest` runs the app tests in `tests/unit/`. `ruff` lints and formats. The hook tests stay on `unittest` with the system Python.
- **Alternatives.** pip and venv, only `unittest`.
- **Why.** One fast tool for Python versions and locking. pytest fixtures keep the fakes simple.
- **Status.** Decided.

### D28. Bicep adopts the existing resources; what-if first
- **Decision.** `infra/main.bicep` describes the Azure OpenAI account with its three deployments, the Search service and the budget. It is deployed only after a reviewed what-if. The resource group is not in Bicep, because its tags hold organisation metadata that must not be in a public repository. Unused resources in the group are left unmanaged.
- **Alternatives.** Leave the resources hand-made. Recreate everything from Bicep.
- **Why.** The resources were live. An incremental deployment with the same names and properties adopts them. A mismatch can change a live resource, so what-if is the gate. The first what-if showed the budget lacked its 50% alert.
- **Status.** Decided.

### D29. Chunker: parser-based blocks, front matter stripped, document context
- **Decision.** Front matter is stripped, and its `title` becomes the root of the heading path when a document has no H1. Oversized sections split on markdown blocks, never inside a code fence, keeping indentation. Chunks without letters or digits are dropped. A first paragraph with "Last reviewed:" becomes the document context, embedded and shown with every chunk.
- **Alternatives.** The first version: split on blank lines, keep front matter as text.
- **Why.** A fresh review of the real chunks found front matter turned into headings in 17 of 28 public files, about 20 cut code fences, and outdated documents whose date sat in a separate chunk from the wrong instructions, so the model never saw it.
- **Status.** Decided.

### D30. Public noise set: 15 documents, balanced against the synthetic part
- **Decision.** 15 public documents: PagerDuty incident response, two Kubernetes CI postmortems, two Kubernetes debug guides, four prometheus-operator runbooks, OpenTelemetry Collector and Jaeger troubleshooting, three Prometheus practice pages. That is 178 chunks against 103 synthetic chunks.
- **Alternatives.** All 28 candidates (407 chunks, 3.7 times the synthetic part).
- **Why.** Dropped: a CloudNativePG page whose "default pool size is 10" matches the q02 answer and would make that eval ambiguous; three GitLab runbooks with internal hostnames and IP addresses; etcd and cluster-admin pages nothing competes with. Kept on purpose: a Prometheus page with "95% within 300ms", a hard distractor for the orders "p95 below 400 ms" question.
- **Status.** Decided. No public document competes with the memory-leak questions yet.

## Open items

These were not decided. Decide them while you build.

- Security of the admin endpoint and secrets handling, in detail.
- Ingestion details and Python tooling: closed in milestone 1 (D21, D27, D29).
- Which interview questions to add to `interview-qa.md` as you learn.

## Facts to verify

These came from memory or older docs. Check them before you rely on them.

- Azure AI Search Free tier limits, and vector plus keyword fields on that tier. Verified in milestone 1 (D7, D25).
- Langfuse free plan monthly usage limit, and the dataset-run SDK calls.
- Container Apps pricing and free allowance.
- Whether OTLP over Container Apps ingress works with scale to zero.
- Current prices of `gpt-4.1-mini`, `gpt-4o` and `text-embedding-ada-002`, and whether Batch deployments are cheaper for big eval runs.
- The current OpenTelemetry attribute name for the environment.
- Current features of RAGAS and DeepEval.
- Whether `gpt-6.1-sol` exists in your catalog. It is not needed now.
