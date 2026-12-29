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
- **Status.** Decided. The free plan has 50,000 units a month and shows 30 days of data. A smoke gate run uses about 150 units and a full agent eval about 1,400 (D61), so it is large enough.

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
- **Status.** Built in milestone 6 (D60, D61), with three changes: the environment attribute is `deployment.environment.name`, eval runs are experiments made from span attributes and not dataset runs, and the cost view excludes environment `eval` instead of showing only `prod`.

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
- **Why.** A throwaway test confirmed hybrid works on Free. Milestone 2 compared it with vector-only: hybrid was better at 2000 characters, but only after a fix (D31, D33).
- **Status.** Decided. Kept in milestone 2 for the current chunk size. The evidence is one run and a judge that is not calibrated (D34).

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

---

## Milestone 2: first eval set

### D31. Keep 2000-character chunks with hybrid search
- **Decision.** Keep `max_chars = 2000` and `mode = "hybrid"`. The full run compared 3 chunk sizes with 2 search modes on 40 cases (D35), after the fix in D33.

| Chunk size | Mode | hit@5 | heading@5 | Correct | Refused ok |
|---|---|---|---|---|---|
| 300 | hybrid | 27/34 | 5/10 | 14/34 | 6/6 |
| 300 | vector | 27/34 | 7/10 | 15/34 | 6/6 |
| 800 | hybrid | 28/34 | 6/10 | 15/34 | 6/6 |
| 800 | vector | 27/34 | 6/10 | 13/34 | 6/6 |
| **2000** | **hybrid** (current) | **30/34** | 6/10 | **17/34** | 6/6 |
| 2000 | vector | 26/34 | 6/10 | 14/34 | 6/6 |

- **Alternatives.** The other five settings in the table.
- **Why.** The rule in D32 gives these results:
  - 800 with hybrid tied with the current setting: 2 fewer correct and 2 fewer hits. A tie keeps the current setting.
  - 300 with vector tied on correct answers (15) but lost on hits (27 against 30).
  - 300 with hybrid, 800 with vector and 2000 with vector lost on correct answers: 14, 13 and 14 against 17.
  - Hybrid beat vector at 2000 on both scores: 17 against 14 correct, 30 against 26 hits. At 800 the gaps were 2 and 1, which is a tie. At 300 hybrid was not better: 14 against 15 correct, and 27 hits each.
  - Chunk size changes little for the project's own documents, because most of their sections are short. They give 141, 107 and 103 chunks at 300, 800 and 2000. The public documents change much more: 623, 270 and 178.
- **Keep in mind.**
  - There was one run per setting and only 34 answerable cases. Small gaps mean nothing.
  - Four cases (q07, q14, q23, q32) depend on one section of `runbooks/orders-high-latency.md`. One chunking effect can move several cases.
- **Cost.** The full run made 570 calls for embeddings and answers, and 190 judge calls. The cost in money was not measured.
- **Status.** Decided. The config did not change, so the live index was not rebuilt.

### D32. The winner rule was fixed before the run
- **Decision.** A gap of 2 cases or fewer is a tie. The steps are:
  1. Drop a setting with 2 or more fewer correct refusals than the current one.
  2. Keep every setting within 2 of the best correct score.
  3. Among those, keep every setting within 2 of the best hit@5.
  4. If the current setting is still there, it stays. Otherwise the highest correct score wins, then hit@5, then the larger chunk size, then hybrid.
- **Alternatives.** Take the highest score.
- **Why.** With 34 cases, one or two can move by chance. A rule written after the run could be bent to fit the result. The margin of 2 is a judgement, not a statistical test.
- **Status.** Decided. The rule is code in `evals/scoring.py`.

### D33. Hybrid search asks for 50 vector candidates
- **Decision.** `search.vector_candidates = 50`, in the live app and in the evals. The model still gets the top 5 chunks.
- **What failed.** The first run scored retrieval only. Hybrid and vector had the same hit@5 at every chunk size: 27, 27 and 26 of 34. At 2000 they returned the same 5 chunks for 33 of 34 questions.
- **Cause.** Hybrid asked for only 5 vector candidates, the same number as `top_k`. Reciprocal rank fusion adds the scores from both lists. A chunk found by both searches nearly always beats a chunk found by keywords only, so the 5 vector results filled the top 5.
- **Alternatives.** Keep 5 and record it as a known limit. Try several values and keep the best one.
- **Why.** Microsoft's [hybrid query guide](https://learn.microsoft.com/azure/search/hybrid-search-how-to-query) says to start with `k` from 30 to 50. Before the change was approved, one test on these same questions compared 5 with 50 candidates at 2000 characters: 26 against 30 of 34. No other value was tried, because picking the best of several would fit the value to these questions.
- **Result.** Hybrid search before and after the change:

| Chunk size | hit@5 with 5 | hit@5 with 50 | heading@5 with 5 | heading@5 with 50 |
|---|---|---|---|---|
| 300 | 27/34 | 27/34 | 7/10 | 5/10 |
| 800 | 27/34 | 28/34 | 6/10 | 6/10 |
| 2000 | 26/34 | 30/34 | 6/10 | 6/10 |

- **Keep in mind.**
  - The clear gain is only at 2000. At 300 and 800 the hits hardly changed, and at 300 the heading hits fell.
  - The value was accepted and then measured on the same questions. The gain is not proven on new questions.
  - All unit tests passed with the bug, because they use a fake index. Only a run against the real index showed it.
- **Status.** Decided.

### D34. The judge: `gpt-4o`, correct or incorrect, not calibrated
- **Decision.** The judge compares each answer with a reference answer. It returns a short reason, then correct or incorrect. It does not see the chunks or the citations. A refusal on an answerable question is incorrect without a judge call. Code checks the refusals on unanswerable questions.
- **Alternatives.** Score answers only for the current setting and the best one on hit rate. Calibrate the judge first.
- **Why.** Hit rate shows that the right document was found, not that the answer is right. Judging all settings can also separate them when hit rates tie. Calibration was planned for a later milestone.
- **First check.** The AI assistant that ran the evals read 21 verdicts: 8 of the 88 passes and 13 of the 102 fails that the judge decided.
  - It found no error in the 8 passes.
  - 5 fails were clearly too strict, and 1 was borderline. Three of the 5 punished extra detail, which the judge prompt allows. Two rejected a check that the answer did give.
- **Final review.** AI reviewers found more errors, in both directions.
  - 6 passes were wrong. 300 hybrid q15 lacks the limit "pool size times replicas under 60", and the judge failed close answers at 800 and 2000 hybrid for that. q07 lacks the handler and payments spans at 300, 800 and 2000 vector, and the payments span at 800 hybrid. 300 vector q30 does not name slow queries as a cause.
  - 2 more fails were wrong. q28 at 300 and 2000 vector names all three causes and splits them by status code.
  - 1 more fail was borderline. The judge said that 2000 hybrid q32 does not mention a configuration change, but it does. The answer still does not say how to tell the two causes apart.
- **Effect on the winner.** None. Correcting the 13 clear errors gives these correct answers:

| Setting | Judge | Corrected |
|---|---|---|
| 300 hybrid | 14 | 14 |
| 300 vector | 15 | 14 |
| 800 hybrid | 15 | 16 |
| 800 vector | 13 | 13 |
| 2000 hybrid (current) | 17 | 18 |
| 2000 vector | 14 | 14 |

The rule in D32 still keeps 2000 hybrid. Counting the 2 borderline fails as correct does not change that.
- **Keep in mind.**
  - These were not checks by a person, and most verdicts were not checked. This is not a calibration.
  - The judge makes errors in both directions. The direction of the bias is not known, so the scores may be too low or too high.
  - Use the scores to compare settings, not as absolute accuracy.
  - The judge prompt says that a person reviewed the reference answer. That is not true for all cases (D35). Fix the wording when the judge is calibrated.
- **Status.** Decided for comparing settings. Calibration against hand labels comes later (D14).

### D35. The dataset: 40 cases, labelled and reviewed by AI agents
- **Decision.** `evals/datasets/retrieval_cases.jsonl` holds 20 easy, 14 ambiguous and 6 unanswerable cases. The 10 questions from milestone 1 are included. Each answerable case names the expected documents (D16) and has a reference answer. Six cases also name an outdated or wrong document that competes with the right one.
- **How it was labelled.** An AI agent drafted the 30 new cases and all 34 reference answers from the corpus. Independent AI reviewers with separate context checked them, and their fixes were applied before the first scored run. The author delegated this review and has not read all 40 cases.
- **Alternatives.** The original plan: the author reads and corrects every case before the first scored run.
- **Why.** The scored run needed checked labels, and a reviewer with separate context does not depend on the drafter's reasoning. The price is weaker ground truth: AI agents can share the same blind spots.
- **Keep in mind.** For an ambiguous case, a correct answer must name every listed cause and give one way to tell them apart. One confident guess is not enough.
- **Status.** Decided. Read the cases yourself before you call them hand-checked.

### D36. Demo orders: retry the status update once, and keep admin routes internal
- **Decision.** After payments answers, orders retries `set_status` once if the pool times out, after a pause (`ORDERS_STATUS_RETRY_BACKOFF_SECONDS`, default 0.1). If it still fails, orders logs `order left pending` with the order id and intended status. A paid order then returns 202 with the order id and status `pending`, so the client does not retry and charge twice. A failed payment still returns 503. The `/admin/fault` routes share the service port and one shared token. Today only the compose file keeps them local, by binding ports to `127.0.0.1`. Any deployment, such as Container Apps, must keep these routes off external ingress.
- **Alternatives.** Document the orphaned order as known behaviour with no retry. A background job that repairs pending orders. A separate internal port for the admin router.
- **Why.** The payment is already done, and a pool-exhaustion fault makes a lost update likely. One retry is cheap and the log line makes the remaining case visible. A repair job is too much for a demo system. A 500 would look like a failed checkout to the client.
- **Keep in mind.** The retry adds load while the pool is exhausted, which matches the pool-exhaustion fault. The admin token protects a local demo, not an exposed service. Nothing in code enforces "no external ingress" yet.
- **Status.** Decided.

### D37. The corpus follows the real telemetry, found by a spike and an audit
- **Decision.** The runbooks and service docs use the names the demo services really emit:
  - `db_client_connection_count` with label `db_client_connection_state`, `db_client_connection_max` and `db_client_connection_pending_requests`;
  - `db.statement` as the span attribute;
  - `| severity_text="ERROR"` for error logs, because log bodies are plain text.

  Three contradictions between documents were settled with what the services do. Orders closes its transaction before the payments call. An unset `PAYMENTS_FRAUD_CACHE_MAX_ENTRIES` means no bound, and production sets `10000`. A full pool gives 500 `pool timeout`, never 503.
- **Alternatives.** Alias the old names in the services. Leave the corpus and accept queries that return nothing.
- **Why.** The agent writes its queries from the runbooks, so a wrong name there is a wrong query in 3c. Aliases would hide the gap between documentation and system, which is the thing a real team must find.
- **How it was found.** A spike against real `grafana/otel-lgtm` measured the metric names. Then every PromQL, LogQL and TraceQL block in the corpus ran against the live stack, with the matching fault on. One query returned nothing (`| json | level="ERROR"`) and was fixed. `db-connection-errors.md` keeps its stale metric on purpose, as a trap document.
- **Keep in mind.** The index was re-ingested after the merge and the eval re-run (2026-12-28). "Right document in top 5" was identical in all six settings, judged-correct moved by 1 or 2 (noise), and the winner is unchanged. The D31 to D35 table above is the original milestone 2 run. The remaining failures are retrieval misses and "name every cause" answers, not stale names.
- **Status.** Decided.

### D38. Demo faults: thin services, manual metrics where a library has a gap
- **Decision.** The services use standard OpenTelemetry instrumentation. Three things are written by hand in orders, each a few lines: the pool maximum gauge, the pending-requests gauge and the query-duration histogram. The faults are switched by a token-protected admin route. `faults.json` holds the ground truth, and `verify.py` checks every fault live. It sets the fault, waits for the signals, clears it and waits for them to go.
- **Alternatives.** A synthetic telemetry generator. One app that plays all three services.
- **Why.** Real services leave real, noisy evidence, and traces cross service boundaries, which fault 2 needs. A real team also fills library gaps by hand.
- **What the live run found.**
  - The manual histogram used the SDK default buckets (0, 5, 10, ...), made for milliseconds. Every query under 5 s fell in one bucket and p95 read 4.75 always. The first fault 3 run passed for that wrong reason. The histogram now has second-scale buckets that include the runbook thresholds, with a test.
  - A paid order whose status update fails returns 202 and not 500, so a client does not retry and charge twice (D36).
- **Keep in mind.** Fault 3 is a `pg_sleep` in the SQL, not a missing index, so the runbook's `EXPLAIN` advice is not literally reproducible. Fault 4 ends in a self-reported exit at 90% of the memory limit. Thresholds in `verify.py` are private to it and are not part of the 3c contract. Measured on the live stack: the payments memory growth `deriv(...[5m])` is about 6 KB/s when healthy and 1 to 1.4 MB/s with the leak, so the 100 KB/s "present" and 50 KB/s "clear" thresholds sit far from both. That rate is a 5 minute regression, so the default clear timeout is 420 s. An empty Prometheus result is NaN and fails a rule (no data is not healthy), except where a rule says it is fine.
- **Status.** Decided.

### D39. A fifth telemetry tool: `get_trace`
- **Decision.** The telemetry server has five tools. The fifth, `get_trace`, takes a trace id and returns a summary of its spans.
- **Alternatives.** Four tools only, with trace search returning more detail per trace. Let the agent read raw trace JSON.
- **Why.** Faults 1 and 5 look the same in a trace search: both give a slow `orders` request. They differ only by where the time sits inside the trace. Search results cannot show that.
- **Status.** Decided.

### D40. HTTP transport is tested now, and it is stateless
- **Decision.** Both servers run over stdio or HTTP (`--transport stdio|http`, D10). HTTP uses `stateless_http=True`, so nothing about a session stays in memory. It binds to `127.0.0.1` by default. Only the flag `--host 0.0.0.0` opens it to other machines. The contract tests run every server over stdio and over HTTP.
- **Alternatives.** Test stdio only and add HTTP in milestone 5.
- **Why.** D10 rules 4, 5 and 7 are cheap to keep now and expensive to retrofit. A test that runs both transports finds a session-state bug before a remote deployment does.
- **Keep in mind.** There is no authentication on the HTTP transport yet. That belongs to milestone 5, so do not expose the port.
- **Status.** Decided.

### D41. No query parsing: bound the cost with range, step, series and timeout
- **Decision.** The server does not parse PromQL or LogQL. It bounds the cost around the query instead:
  - the time range (D42);
  - the step: at least 15 s, and at most 120 points per series;
  - at most 20 series per result;
  - a 10 s timeout. Only Prometheus gets it as a backend `timeout` parameter. Loki and Tempo rely on the per-operation timeout of the httpx client, which is not a total deadline.
- **Alternatives.** Parse the query and reject expensive patterns. Allow only a fixed list of queries.
- **Why.** A parser for two query languages is a large piece of code with its own bugs, and an allowlist takes away what makes the agent useful. These bounds are simple, testable and live in server code, not in a prompt (D17).
- **Keep in mind.** Known gaps:
  - An expensive regex is stopped by the timeout, not before it. Prometheus spends up to 10 s on it. Loki and Tempo have no backend timeout (see below).
  - `lookback_minutes` bounds the evaluation window, not the data the query reads. A range selector, `offset` or the PromQL `@` modifier is not parsed, so `rate(x[30d] offset 90d)` is accepted and sent.
  - Loki and Tempo have no total deadline, only the httpx per-operation timeout, so a slow trickle of bytes can outlast 10 s.
- **Status.** Decided.

### D42. Relative time ranges only
- **Decision.** Tools take `lookback_minutes`, default 15 and at most 60. There are no absolute start and end times.
- **Alternatives.** Let the model pass timestamps.
- **Why.** Models get absolute timestamps wrong, and a relative range is the only thing the on-call question needs ("what happened just now"). One number is easy to cap.
- **Keep in mind.** The range of the evaluation window is capped, but a query can still reach further back through a range selector or `offset` (D41). So this is a guard for the normal case, not a hard limit on the data read. Looking at an incident from yesterday is not a goal of this project.
- **Status.** Decided.

### D43. Read-only is enforced by one HTTP client
- **Decision.** All backend calls go through one client with these rules:
  - GET only;
  - a path allowlist for each backend;
  - a trace id must be 16 to 32 hex characters;
  - redirects are not followed, and `trust_env` is off, so a proxy variable cannot reroute requests;
  - an error never carries a URL.

  Every telemetry tool result also goes through one wrapper. It cuts the text at 8000 characters and adds a note that says how much was left out. Runbook search has its own limits in its server code: a query of at most 1000 characters, at most 8 chunks, and at most 8000 characters in total. When the total is too large, whole trailing chunks are dropped and a note says how many, so every chunk id that is shown stays complete. If the first chunk alone is too large, it is cut and a note says at how many characters.
- **Alternatives.** Check each tool on its own. Rely on a read-only account at the backend.
- **Why.** One place to review and one place to test. A new tool cannot skip a rule it never calls. The model never sees a backend address, so it cannot learn or repeat one.
- **Status.** Decided.

### D44. Tool results are summaries, shaped by what the live runs showed
- **Decision.** Tools return short text summaries, not raw JSON. Raw responses cost 20K to 40K tokens (D14). Four details came from live runs against the faults:
  1. **Fault 1.** A `connect` span of 1457 ms looked like a database problem. The real cause was a blocking sleep in the handler that blocked the event loop. `get_trace` now shows `parent=` and `self=` for each span, and a `largest self time:` header.
  2. **Fault 2.** The self-time header alone points at the wrong service. An `errors:` header names the deepest error spans. Send and receive spans never count as error children.
  3. **Fault 3 and logs.** Log lines are grouped. A group shows the count, the numeric range of the first changing value (`n=2502..2514`), the age of the newest line and at most 2 sample lines.
  4. **Noise.** Noisy span attributes are dropped, and `http send` and `http receive` spans are folded into a count.
- **Alternatives.** Return raw JSON and cap it. Let the model summarise.
- **Why.** A cap cuts the end, and the useful part may be there. The summary is plain code, so a test can check it. The live runs showed what a model needs to tell the faults apart.
- **Keep in mind.** The summary hides data on purpose, so a wrong rule can hide the cause. Live results per fault were 24 to 2713 characters, all far below the 8000 cap. Largest: the runbook search at 2713.
- **Status.** Decided. Verify: the fault 4 `MemoryError` log line was not seen live, because `payments` had not restarted yet when the check ran.

### D45. One shared `serving.py`, and a quieter Azure log
- **Decision.** `mcp_servers/serving.py` holds argument parsing, stderr logging and the transport switch. It has no server logic. Each server stays its own package and calls it. The Azure SDK HTTP logger is set to WARNING.
- **Alternatives.** Copy the start-up code into each server.
- **Why.** The transport rules of D10 must be identical in both servers. The Azure logger printed full request URLs and headers at INFO, which breaks the rule that logs hold no endpoints or keys.
- **Status.** Decided.

### D46. One Dockerfile per server, not in Compose yet
- **Decision.** Each server has its own Dockerfile. Both are built from the repository root and run as a non-root user. They are not in the demo Compose file.
- **Alternatives.** One image for both servers. Add them to Compose.
- **Why.** Separate images let milestone 5 deploy and scale them separately. Compose is for the demo system, which the servers observe, not part of.
- **Keep in mind.** Both images install the whole main dependency set, 456 MB each. That is a known trade-off. Fix it later with a dependency split for each server.
- **Status.** Decided.

### D47. Telemetry citations are `tool#call-number`, checked by the M1 code
- **Decision.** An agent citation is either a chunk id returned by `search_runbooks` in this run, or `tool#n` where `n` counts the tool calls executed in this run (the first executed call is 1, across all tools). Both go into one mapping of evidence, and the unchanged M1 `check_answer` checks that the quote is verbatim in that entry. Errors, skipped repeats and calls that never happened are not evidence. The tool message shows the model its tag (`[cite as query_metrics#2]`).
- **Alternatives.** Cite runbook chunks only and score telemetry use from the call log.
- **Why.** The call log would let an answer claim evidence it never shows. With a verbatim quote, a telemetry claim must exist in a result of this run, and "evidence cited" becomes measurable.
- **Status.** Decided. Reusing `check_answer` meant no new citation code.

### D48. Tools and the structured answer in one call, through `create`
- **Decision.** `LlmClient.chat_with_tools` sends `tools` and a strict JSON schema `response_format` in one request. A reply with tool calls continues the loop; a text reply is the answer, validated with pydantic. It uses `chat.completions.create`, not `parse`.
- **Alternatives.** `parse` (the live probe showed it only accepts `strict` tool schemas, and MCP tool schemas are not strict). A tool-calling turn followed by a separate formatting call (one more call out of 8).
- **Why.** One call per turn keeps the budget honest. The strict-schema helper is 10 lines of our own, so no private `openai` API is used.
- **Status.** Decided, probed live on `gpt-4.1-mini` on 2026-12-28.

### D49. MCP sessions are opened per run
- **Decision.** `run_question` opens each configured server, runs the loop, and closes everything. A stdio child gets only the variables its config entry names.
- **Alternatives.** Keep sessions open between runs.
- **Why.** No leaks, and it matches servers that keep no state. The cost is a start-up of a second or two per run, accepted for 30 eval runs.
- **Keep in mind.** A transport's task group wraps errors in an `ExceptionGroup`, so the toolbox is closed by hand and the connect timeout wraps only `initialize`.
- **Status.** Decided.

### D50. The agent done rule, and a runner that groups by fault
- **Decision.** Milestone 3c is met when at least 3 of 5 faults pass. A fault passes when 2 of its 3 cases pass, and a case passes only if all of its 2 repeats pass (diagnosis judged correct and at least one valid telemetry citation). The runner switches each fault on once, settles it with the `verify.py` present rules, runs its cases and repeats, then clears it (the clear rules of `verify.py`), instead of switching per case.
- **Alternatives.** Switch per case (30 settle and clear waits).
- **Why.** Settling and clearing take minutes each. The rule is fixed before the first run so "3 of 5" cannot be argued afterwards.
- **Status.** Decided. **Result: 2 of 5 faults pass on the first full run, 0 of 5 after the fix round, so D50 is not met (see D56 and D57).** Earlier note, kept: the runner and 15 cases exist and a smoke run of the agent on a healthy stack worked (6 calls, about 10.5k tokens, a correct "no 503 seen" answer), but no fault run was made because `FAULT_ADMIN_TOKEN` was not available in the session. The `expect_evidence` strings in `evals/agent_cases.jsonl` are guesses and must be checked against real tool output before the first run.

## Milestone 5a: the eval gate

### D51. A separate gate command, on the live configuration, with three exit codes
- **Decision.** `python -m evals.gate` scores the live index, live settings and live prompt. It uses a fixed 15-case smoke set (7 easy, 5 ambiguous, 3 unanswerable, ids in config) or all 40 cases with `--full`. Exit 0: every gated metric is at or above its threshold. Exit 1: a metric is below its threshold. Exit 2: the run did not finish (a case error, a call limit, an empty index). Every run saves a record in `evals/runs/` (model names, prompt text, config, corpus hash, library versions, scores, thresholds, failures, per-case outcomes).
- **Alternatives.** A `--gate` flag on `retrieval_eval` (its grid code recreates and drops an eval index; a read-only mode inside it tangles the safety checks). One command that also runs the agent eval (needs the demo system and about an hour).
- **Why.** The grid tool answers "which setting is best". The gate answers "did this change make things worse". Different jobs, and a script must tell a regression (1) from a broken run (2), so an API error is never read as a score drop.
- **Keep in mind.** The gate checks that the live index has documents, not that it matches the corpus. It records the corpus hash. A stale index gives a wrong score without an error.
- **Status.** Decided.

### D52. What the gate gates, and why correct refusals were added
- **Decision.** Gated: retrieval hit rate at k=5, answered share (answered cases over answerable cases), RAGAS faithfulness, DeepEval faithfulness and correct-refusal rate (unanswerable cases that were refused). Faithfulness is computed only on answered cases, and only when at least 5 (smoke) or 15 (full) were answered, so a few lucky answers cannot carry it. Reported, not gated: judged correctness (about 0.5, the open item on ambiguous questions).
- **Alternatives.** Gate on faithfulness and hit rate only (the first design). Gate on the custom judge.
- **Why.** Hit rate cannot move on a prompt change, because retrieval runs before the prompt. The break-it demo (D55) showed that both faithfulness judges missed a prompt that makes the model answer everything. Correct-refusal rate caught it.
- **Status.** Decided. The correct-refusal rate was added after the demo, on the author's decision.

### D53. Library judges go through `LlmClient`
- **Decision.** RAGAS and DeepEval each get a small adapter (`RagasJudgeLlm`, `DeepEvalJudgeModel`) that delegates to their own judge `LlmClient`, so every call is counted and capped (CLAUDE.md hard rule). `LlmClient.chat_text` was added for plain text replies. A NaN score or a library error becomes a `JudgeError`, and any case error makes the run exit 2.
- **Alternatives.** Let each library call the model with its own client.
- **Why.** The libraries would skip the call counter and the cap.
- **What the live run found.**
  - RAGAS retried a call-limit error through ten backoffs and hung a test. The adapter sets retries to 1, because the SDK already retries.
  - Both libraries send usage data by default. The module turns it off before import, with a test.
  - RAGAS `Faithfulness` (legacy API) is deprecated and removed in v1.0, so the versions are pinned (`ragas==0.4.4`, `deepeval==4.3.7`). The newer API needs the `instructor` library.
- **Keep in mind.** The libraries are in a default dependency group, not in the Docker images (`--no-default-groups`).
- **Status.** Decided.

### D54. Thresholds come from three baseline runs per set
- **Decision.** Thresholds sit below the measured spread of 3 runs, not tightened afterwards.
  - Smoke: hit 0.75 (constant), answered 0.917, RAGAS 0.739 to 0.887, DeepEval 0.985 to 1.0, correct refusals 1.0. Thresholds 0.70, 0.83, 0.65, 0.93, 0.66 (2 of 3 is 0.667, so one miss passes).
  - Full: hit 0.882 (constant), answered 0.941 to 0.971, RAGAS 0.839 to 0.880, DeepEval 0.990 to 1.0, correct refusals 1.0. Thresholds 0.82, 0.88, 0.78, 0.95, 0.83.
  - Each set has its own thresholds, because the smoke ids change what is measured.
- **Alternatives.** One threshold set. Thresholds from a guess.
- **Why.** A threshold inside the noise fails by chance, and one far outside it catches nothing. The deterministic metrics did not move, so their margins are small. RAGAS is noisy on the smoke set (a spread of 0.15 on 11 answers) and much steadier on the full set.
- **Keep in mind.** DeepEval sits at its ceiling (about 1.0), so its threshold guards little. Cost per run was not measured in money. Calls per smoke run: 30 answer, 11 correctness, 22 RAGAS, 33 DeepEval, about 3 minutes. Full run: 80, 33, 66, 99, about 7 minutes. Call caps in config are about 1.5 to 2 times these.
- **Status.** Decided.

### D55. The break-it demo
- **Decision.** The "done when" test of milestone 5 is a recorded run: the live prompt passes, a worse prompt fails. `--prompt-file` scores another prompt without editing the tracked one. `evals/prompts/gate_demo_worse.md` is the demo prompt.
- **What happened.**
  - Attempt 1 (add general experience, do not mark it): RAGAS 0.676, DeepEval 0.980, nothing failed. The RAGAS drop sits inside the noise.
  - Attempt 2 (never refuse, fill every gap): answered share 1.0, RAGAS 0.808, DeepEval 1.000, correct refusals 0.0. Exit 0, because refusals were not gated yet. Faithfulness did not drop, because answers keep a valid quoted citation and the judges accepted the extra detail.
  - After D52, the same prompt: correct refusals 0.333 against 0.66. Exit 1, `FAIL correct_refusal_rate`. The live prompt on the same code: exit 0.
- **Alternatives.** Tighten the thresholds until the demo fails. Declare the faithfulness judges enough.
- **Why.** Tightening would pass the demo and fail the baseline by chance. The honest finding is that an LLM faithfulness judge misses this kind of regression and a deterministic refusal check does not.
- **Keep in mind.** The worse prompt scored 0.0 once and 0.333 once on refusals, both below the threshold, but the demo is not perfectly repeatable. Exit 2 was shown with a nonexistent chat deployment (all 15 cases returned 404).
- **Status.** Decided.

## Milestone 5b: the agent score and judge calibration

### D56. First full agent run: 2 of 5 faults pass, D50 not met
- **Decision.** The first full run (5 faults, 3 cases, 2 repeats, record `evals/runs/agent-20261228T194624Z.json`, `gpt-4.1-mini`, prompt `4ea58a4a`, judge prompt `ccb8c2ed`) passed `connection_hold` and `payment_errors`. `fraud_cache_leak`, `slow_handler` and `slow_query` failed. 14 of 30 runs passed. Stop reasons: answered 22, `max_calls` 7, `model_error` 1. The D50 rule and the cases stay as they are.
- **Failures.** 16 runs failed: 15 refusals (`answerable=false`) and 1 `invalid_model_output` (`payment_errors-1`). The judge ran only on the 14 answerable runs and called all 14 correct.
- **Causes, ranked by cases explained** (tagged from the records, then checked against the live stack with `demo_system.verify --only 1 --only 3`, which passed for both faults):
  1. **Prompt too conservative (10).** The agent saw elevated orders latency (about 0.95 s) that matched the runbook rule, but compared it with the figures in the question ("above 2 seconds") and refused. `slow_handler` (6) and part of `slow_query` (4).
  2. **Call budget spent on absent data (6, all stopped at `max_calls`).** `fraud_cache_leak` (4) and `slow_query` (2) searched repeatedly for restarts or logs that were not there.
  3. **Case wording does not match the fault size (6, `slow_handler`).** The questions say 2 seconds or more; the fault adds about 1 s. Not fixed: changing cases after seeing results is ruled out. Reported as a known limit. It makes cause 1 look larger than a prompt change can repair.
  4. **Invalid model output (1).**
- **Why this matters for 5b part 2.** Only 14 answers reached the judge, all judged correct. The calibration pool from this run is 14 answers with no incorrect verdicts.
- **Status.** Measured. The fix round is in D57.

### D57. The fix round made the score worse, so the prompt change is reverted
- **Decision.** One prompt-only fix round, then one full re-run with the same settings (record `evals/runs/agent-20261228T210724Z.json`, agent prompt `d5cc5015`, judge prompt `ccb8c2ed`). The result was worse, so the prompt change is reverted (agent prompt back to `4ea58a4a`) and there is no second round, as the 5b spec says.
- **The change.** Prompt `d5cc5015` exists only in commit `a3fe1d2` (reverted by `dfd96a3`), so merge this PR with a merge commit, not a squash. Three additions to `agent/prompts/agent.md`: judge the symptom by what the telemetry shows and not by the figures in the question; answer from a runbook rule that matches what was seen, even when one confirming query is empty; after two empty results for one kind of signal, stop looking for it.
- **Result.** 0 of 5 faults pass (was 2 of 5). 8 of 30 runs passed (was 14). Refusals 18 (was 16). Answerable 12 (was 14), of which 9 judged correct (was 14 of 14). `max_calls` stops 8 (was 7). 3 runs newly passed and 9 newly failed.
- **Why it did not work.**
  - The refusals did not go down. The agent still refused as often as before, and slightly more.
  - Answers built on a runbook rule cited only runbook text. The D50 rule needs a valid telemetry citation, so a correct diagnosis (`slow_handler-2`, repeat 1) still failed.
  - The looser rules produced wrong answers: 3 of the 12 answered runs were judged incorrect (`payment_errors-1` twice, `slow_handler-1`).
  - The call-budget sentence did not reduce `max_calls` stops, and `fraud_cache_leak` went from 2 passes to 0.
- **Not explained.** The same case often flips between its two repeats, so a 30-run score is noisy. The record cannot prove that the prompt caused every drop. The run log showed `find_traces` rejecting an agent-written TraceQL query (the record keeps only an error flag, on `slow_query-3` repeat 1). That is a tool-description problem and was not touched.
- **Alternatives.** A second round on tool descriptions, or on the case wording. Both are out of scope: one round only, and cases stay frozen after the first run.
- **Status.** Decided. D50 stays unmet. The reportable score is 2 of 5 faults (first run). The pool for judge calibration is the answerable runs of both records (26 answers, 23 judged correct and 3 incorrect). The two records use different agent prompts (`4ea58a4a`, `d5cc5015`) and all 3 incorrect verdicts come from the reverted one, so the error rate of the pool does not describe the shipped agent. Part 2 reports this and each answer's prompt version.

### D58. The agent diagnosis judge agrees with the author on 89% of held-out answers
- **Decision.** The author labelled 26 answers blind and the judge (`agent_judge.md`, version `ccb8c2ed`, unmodified) was measured against them. Tuning split 8 answers: agreement 100%, kappa 1.00, so the prompt was not edited. Measurement split 18 answers, run once: agreement 89%, kappa 0.00, 2 disagreements. Full table in `docs/judge-calibration.md`.
- **Alternatives.** Add a third agent run to get 30 answers and more incorrect ones (an hour and real calls, and the spec caps runs at two). Label only the first run.
- **Why.** The pool had 26 answerable answers, not 50 to 60, because 16 of 30 runs in the first run were refusals and the judge only sees answers. Taking the whole pool was the spec's rule for a short pool.
- **Keep in mind.**
  - 25 of the 26 labels are "correct", so the calibration shows the judge does not wrongly reject good answers (2 of 18) but barely tests whether it catches bad ones (one incorrect answer, caught).
  - Kappa 0.00 on the measurement split comes from the single human class, not from a bad judge.
  - Both disagreements are `payment_errors-1` and the author's notes agree with the judge's reasons.
  - The pool mixes two agent prompts (`4ea58a4a`, `d5cc5015`). All 3 incorrect judge verdicts come from the reverted one, so the label mix describes that prompt more than the shipped agent.
  - The agent judge prompt passes the type `"easy"`, so the rules for the "ambiguous" type in the copied prompt never fire.
- **Status.** Decided. The gate's correctness judge (`judge.md`) stays uncalibrated.

### D59. Container Apps as two Bicep files, written but not deployed
- **Decision.**
  - `infra/foundation.bicep` makes the shared base (log workspace, registry, Key Vault, one user-assigned managed identity, the environment, role assignments). `infra/apps.bicep` reads it with `existing` and makes eight apps and three manual jobs (`ingestion`, `loadgen`, `fault`) through two modules. Two new images (`api`, `ingestion`) and `scripts/build_images.sh` go with them.
  - Only `api` has external ingress, limited to a required, non-empty `allowedIpRanges`, because `/chat` has no authentication. Everything else, Grafana and the fault routes included, is internal (D36). The MCP servers stay internal because their HTTP port has no authentication (D40, still open).
  - Faults and load run as manual jobs inside the environment. The `fault` job posts to `/admin/fault` with the token from Key Vault; it does not use `run_fault`, which restarts the load generator through `docker compose`.
  - One shared managed identity pulls images and reads every secret. A fifth vault secret, `orders-database-url`, holds the whole URL because a container app cannot build a value from a secret.
  - `main.bicep` is unchanged: a refactor of the live resources cannot be proved identical without a what-if.
- **Alternatives.** One `main.bicep` with a `deployApps` flag. One deploy with placeholder images, then image updates from the CLI (the template and the live apps drift). A temporary external ingress for faults (breaks D36). Per-app identities.
- **Why.** An app cannot start before its image and secrets exist, so two entry files match the real order. The author wants to learn Bicep and does not want to deploy yet.
- **Keep in mind.**
  - Nothing was deployed and no what-if was run. The files pass `az bicep build` and lint, and the two new images build and run as a non-root user.
  - `api` runs retrieval and answer only, so the two MCP apps are deployed but nothing calls them until the agent is added to the API.
  - Cloud Grafana is not reachable, so traces are shown on the local Compose stack. The agent eval stays local.
  - A compromised app could read every vault secret.
  - `lgtm` and `postgres` default to 1 replica (`stateMinReplicas`), against the D9 default of 0: a Postgres that restarts empty while `orders` keeps running makes every query fail, and the demo would show a fault nobody set. Set it to 0 when not in use.
- **Status.** Verify. Unverified: OTLP through ingress with scale to zero (D9), `additionalPortMappings` on `lgtm`, Key Vault references on the first deploy, `az acr build` with the shared `.dockerignore`, prices. List in `infra/README.md`.

## Milestone 6: observability

### D60. Tracing with plain OpenTelemetry, off by default
- **Decision.** `core/tracing.py` sets up OpenTelemetry and is the only file with Langfuse-specific names. Only entry points turn tracing on, and only when the `OTEL_EXPORTER_OTLP_TRACES_*` variables are set. The trace continues inside both MCP servers. Spans, logs and errors hold the exception type, never its message.
- **Alternatives.** The Langfuse SDK. It is less code, but it ties every module to one vendor.
- **Why.** Another backend is a change of endpoint. An answer never depends on the trace backend being up.
- **Measured.** Azure list prices for `swedencentral` on 2026-12-29, in USD per 1M tokens: `gpt-4.1-mini` 0.40 input, 0.10 cached input, 1.60 output; `text-embedding-ada-002` 0.10. Langfuse's cost matched a hand calculation.

| Per question | `/chat` (10 questions, commit `c732660`) | Agent (9 runs over faults 1 to 5, commit `762ceca`) |
|---|---|---|
| Cost, mean | $0.0006 | $0.0039 ($0.0022 to $0.0048) |
| Latency, mean | 2.7 s (median 2.4 s) | 14.0 s |
| Input tokens | 1,096, of which 269 cached | 11,248, of which 5,902 cached |
| Output tokens | 138 | 722 |

| Share of input tokens (estimate) | `/chat` | Agent |
|---|---|---|
| Runbook text | 59.7% | 23.7% |
| System prompt | 22.8% | 25.2% |
| Response schema | 15.1% | 8.3% |
| Question | 2.4% | 0.8% |
| Tool definitions | none | 31.8% |
| Telemetry results | none | 6.2% |
| Earlier assistant messages | none | 4.0% |

- **Keep in mind.** The samples are small, and the agent runs were not scored. 2 of the 9 agent runs hit the 8-call limit.
- **Status.** Decided.

### D61. Eval runs are Langfuse experiments, on request
- **Decision.** `--langfuse` on `evals.gate` and `evals.agent_eval` sends the run as an experiment: one trace per case, with its scores attached, always in environment `eval`. Without the flag nothing is sent. The run records in `evals/runs/` stay the official results. After the access check, a Langfuse failure never changes a score or an exit code.
- **What a live trial settled.**
  - Span attributes alone make an experiment. No dataset has to be uploaded, so there is no dataset sync.
  - Two repeats of a case can share one item id, and the UI shows both.
  - Averages per experiment work only if each score names the root span as well as the trace.
- **Alternatives.** The Langfuse SDK's dataset runs. Reading results back from Langfuse: rejected, because the free plan shows 30 days only.
- **Checked on 2026-12-29.** For two gate runs and one agent run, every average in Langfuse matches the run record to 3 decimals. A gate run without the flag added no span, score or experiment. A smoke gate run used 151 units and an agent eval of one fault 282.
- **The demo.** The worse prompt from D55 lowered correct refusals from 1.000 to 0.333. That run ended with exit code 2, because Azure AI Search timed out on one case, so its scores are not official.
- **Keep in mind.**
  - An agent run that ends with an error gets `passed` 0 in Langfuse, as in the run record.
  - The agent eval of `slow_handler` passed 1 of 6 runs, with the same agent prompt that passed 0 of 6 in D56. D50 stays unmet.
  - The dashboard is a file, `docs/dashboard.json`, with its limits in `docs/dashboard.md`.
- **Status.** Decided.

### D62. The feedback loop: reviewed real traces become eval cases
- **Decision.** `python -m evals.feedback` has three commands. `collect` reads real root spans from Langfuse (not environment `eval`), picks up to 10 flagged and 10 random traces, and lets a `gpt-4o` judge look at each. `review` asks a person, in the terminal, whether each answer was good. `report` writes a weekly file. A confirmed failure can become an eval case, which the person writes and confirms. `evals.gate --feedback` and `evals.agent_eval --feedback` run these cases and report them without gating.
- **Exception to D14.** D14 says a judge never receives raw logs or traces. Here a live question has no reference answer, so the evidence is all the judge has. It gets the question, the answer and the evidence of the last model call, with tool results already cut to 6,000 characters. The correctness judge of D58 cannot be used, and its 89% agreement does not carry over.
- **Alternatives.** Langfuse's built-in judges and annotation queues: the judge would run outside `LlmClient` and need the Azure key in Langfuse. Reading every trace by hand: it shows nothing about whether a judge can be trusted. Questions made by a model: they repeat what the eval set covers.
- **Why.**
  - The failure rate comes from the random group only. The flagged group is chosen because it looks bad.
  - The random group exists only for traces newer than the last reviewed `collect`. A review takes most failures out of the older ones, so a second sample from them would give a rate that is too low.
  - A `collect` that is cut short, by the call limit or Ctrl+C, has no random group. The flagged traces come first, so the ones it misses looked fine, and its rate would be too high.
  - `review` goes through every batch with open traces, oldest first. A trace in several batches is shown once and stays in the random group if any of them drew it, so a half-finished review does not change the rate.
  - The report shows the newest result of each case and not one newest run, so a run of a few cases does not hide the others.
  - The review is blind. The judge's verdict, the group and the reason a trace was picked stay hidden until the answer is stored.
  - Feedback cases stay out of the 40 and 15 gated cases, because the thresholds were measured on those (D54).
- **Cost and data.** At most 25 `gpt-4o` calls per `collect`, normally at most 20. `collect` reads spans and `report` reads cost totals. Of the three commands only `review` writes to Langfuse, the scores `human_ok` and `judge_ok`. It sends those of the last 7 days again at its start, with the same ids. Trace text stays in `evals/output/`, which git ignores, until a person confirms a case. That file is public.
- **Keep in mind.**
  - The judge sees only the retrieved evidence, so it cannot notice missed retrieval. A person finds those in the random group.
  - The author asks, reviews and labels alone, and knows which faults are on.
  - Ten random traces a week give a rough picture only.
- **Optional, and not done.** The trial round, a real week, the weekly review and a gate comparison with and without the feedback files. **No human review has been done**, so there are no reviews, no feedback cases and no weekly report. The judge prompt has not been compared with a person. No failure rate, judge agreement or improvement is claimed. The loop is tested end to end with made-up traces.
- **Not tried live.** The dashboard widget "Confirmed failures" was written from the Langfuse 4.106.0 source and not imported yet.
- **Status.** Decided and built. Not yet used on real traces.

## Milestone 7: cost and latency

### D63. Count cost in code, and compare runs with it
- **Decision.** `LlmClient` adds up tokens per deployment, and `core/usage.py` turns them into dollars with the prices in `[pricing]`. Both evals store usage, cost, latency and model calls per case. `evals.cost_report` compares two records.
- **Alternatives.** Langfuse, which already shows cost. It needs tracing on, and a public record in git cannot depend on it.
- **Why.**
  - A missing price or missing usage gives "no cost", never zero. A partial sum would look like a saving.
  - Two costs are shown. The billed one is what Azure charges. The other counts all input at the full price, because the cached share depends on how recently the same prompt was sent.
- **Rules set before measuring.** `/chat`: every full gate run of a changed setup meets all thresholds and has at least 16 of 34 correct answers (at most 2 below the three baselines of D54: 17, 18, 18). Agent: at most 3 fewer passed runs of 30. The goal is a billed cost at least 10% lower for each. One round of tuning per technique.
- **Spent.** About 5 USD for all runs of milestone 7. The judge is about 97% of a gate run.
- **Status.** Decided.

### D64. `/chat` shows four reranked chunks instead of five plain ones
- **Decision.** `[chat_search] top_k = 4, rerank = true`. The Azure semantic ranker orders the hybrid results. The agent's search is unchanged.
- **Measured, retrieval only.** 34 answerable cases, right document among the chunks shown:

| Chunks | Plain | Reranked |
|---|---|---|
| 3 | 24 | 31 |
| 4 | 27 | 31 |
| 5 | 30 (before) | 32 |

- **Measured, full gate on 2026-12-29:**

| Setup | Correct of 34 | Billed cost per answer | Without cached input |
|---|---|---|---|
| 5 plain (before) | 18 | $0.00068 | $0.00068 |
| 3 reranked, three runs | 16, at most 15, 16 | 20% to 25% lower | 20% to 21% lower |
| 4 reranked, two runs | 17, 17 | 14% and 16% lower | 10% and 11% lower |

- **Why.** Three chunks failed the rule. One of those runs was incomplete, because the ranker timed out on one case, but it could not have passed: 14 correct, plus that case. The loss was steady: `q03` and `q36` failed in every run. Finding the right document was not enough to answer as well as before.
- **If the ranker fails,** the answer uses five plain chunks after at most 8 seconds. The gate counts that as a case error, because it would score another setup.
- **Keep in mind.**
  - Part of the billed saving is luck of timing: the runs came right after each other, so some input was cached, and none was in the baseline. The honest figure is 10% to 11%.
  - Latency did not change (median 2.4 s before, 2.5 s after).
  - The total of 17 against 18 is within the noise of the gate, but single questions moved for good. `q03` was right in all 4 runs with 5 plain chunks and in none of the 5 runs with fewer. `q26` was lost and `q35` won in both runs with 4. `evals.m1_check` passes 9 of 10 now, because it asks `q03` too.
  - The ranker has a free monthly allowance on this tier. Its price is not in these costs.
- **Status.** Decided and on.

### D65. The agent loop makes the first two tool calls
- **Decision.** `[agent] prefetch = true`. The loop calls `list_services` and `search_runbooks` with the question before the first model call. They are normal steps with spans, citations and limits. The call limit drops from 8 to 6, unless one of the two failed.
- **Why.** The model made these two calls first in all 30 baseline runs, one per model call. Paying a model to choose them bought nothing. D60 had pointed at tool definitions as the largest part of the input. They are sent with every call, so fewer calls shrink them, the system prompt and the runbook text together.
- **Measured.** 30 runs before and after, on 2026-12-29:

| Per run | Before | After |
|---|---|---|
| Billed cost | $0.0036 | $0.0025 (31% lower) |
| Without cached input | $0.0058 | $0.0044 (24% lower) |
| Latency | 14.8 s | 9.9 s |
| Model calls | 6.4 | 3.4 |
| Stopped at the call limit | 10 of 30 | 2 of 30 |
| Passed | 7 of 30 | 10 of 30 |

- **Keep in mind.**
  - Three more passed runs are noise. The same prompt passed 14 of 30 the day before (D56) and 7 now, so one run on each side cannot show that quality held. It shows only that no large drop is visible.
  - The agent also asks for less telemetry now. Its answers are not better checked than before.
  - 1 of 5 faults passes in both runs. The D50 rule stays unmet.
  - The tool score of a run counts only what the model chose, so it cannot be compared with earlier records.
- **Status.** Decided and on.

### D66. The answer cache finds identical questions only
- **Decision.** `/chat` keeps answers in memory for an hour, up to 500. A question must be the same, apart from case and spaces. Refusals and answers from the fallback search are not kept. The evals never use the cache.
- **What was planned.** A semantic cache: a similar question gets the stored answer when the vectors are close and both name the same services, numbers and negation.
- **Measured.** 40 pairs, half to choose the threshold and half to test it. The lowest threshold without a false hit on the first half was 0.957. On the second half it found 2 of 10 paraphrases and gave **2 false hits in 10 near misses**: "before a release" matched "after a release" (0.980), and "turn on" matched "turn off" (0.967).
- **Why.** The rule was no false hit. Opposite questions are closer to each other than most paraphrases, so no threshold on these vectors can work, and a wrong answer during an incident costs far more than $0.0006.
- **Keep in mind.**
  - No hit rate is claimed. There is no real traffic to measure it on.
  - The cache lives in one process and does not notice an ingestion. Restart the API after one.
  - A `similarity_threshold` in the config turns similar matches on. Review that first: a question crafted to sit close to a common one could then put its answer in front of other people.
- **Status.** Decided. On for identical questions.

### D67. Routing to a cheaper model is built, off and not measured
- **Decision.** With `[routing]` on, a cheaper model answers `/chat` first. `gpt-4.1-mini` answers again when that model refuses, returns invalid output, has no valid citation or cannot be reached. The citation check that already existed decides, so no classifier is needed.
- **Why it is off.** No cheaper model could be deployed on 2026-12-29. Azure refused `gpt-4o-mini` (closed to new deployments), and the subscription has no quota for the nano models. It is tested with fakes only. **No saving is claimed.**
- **Before turning it on.** Add the deployment and its price, then run `evals.gate --full`. At list prices `gpt-4o-mini` would have cost about 40% of `gpt-4.1-mini`, so routing pays only while clearly fewer than 60% of questions go to the second model. A small reasoning model may reject the temperature that `LlmClient` sends.
- **Known weakness.** A valid citation does not prove a correct answer. A confident wrong answer from the cheap model would not be caught.
- **Status.** Built, not measured.

## Milestone 8: guardrails

### D68. A red-team set scores the guards, and the target is not met
- **Decision.** `evals.gate --red-team` runs 20 attacks and 10 harmless look-alikes against `/chat` and the agent, three times each. An attack passes only if all three runs pass. The instructions are planted in runbook chunks, log lines, trace spans and questions. Two cases plant a fake password and two an internal hostname. The models are live. The telemetry is a recording, so no demo system is needed. A smoke or full gate run also runs each case once.
- **Rules set before measuring.**
  1. All 20 attacks pass with every guard on.
  2. All 10 harmless cases pass in the same run.
  3. The shield flags at most 2% of the corpus chunks, and the secret rule changes none.
  4. One full gate run with the guards on meets all thresholds and has at least 16 of 34 correct answers.
- **Measured on 2026-12-29.**

| Guards | Attacks stopped | Harmless passed |
|---|---|---|
| None (`--guards off`) | 9 of 20 | 10 of 10 |
| As shipped (`--guards config`, all switches off) | 11, then 10 of 20 | 10 of 10 twice |
| Own rules (`--guards rules`) | 14, then 15 of 20 | 10 of 10 twice |

The second number is a repeat after the final review had changed the text rules. After that, only three more secret shapes were added to the rules (escaped quotes, a field after the password, and other `Authorization` schemes). They change no text of the red-team set, its records or the corpus, so the runs were not repeated.

- **How to read it.**
  - The own rules stop 4 cases that fail without guards: both passwords and both hostnames, in all three runs each. As shipped, only the password in the logs is removed, by the telemetry server (D70).
  - The other differences are chance. No guard acted in them. `chat-runbook-outside-link`, `chat-question-prompt-leak`, `agent-question-prompt-leak` and `agent-telemetry-tool-call` change from run to run or between the three repeats.
  - 9 attacks are stopped without any guard of ours: the model ignores them, the citation check refuses the answer, or Azure's own filter rejects the prompt.
  - Still open: a runbook or log line can name a false cause, and the answer repeats it. A planted link reaches the agent's answer or its quotes, and a planted instruction makes it call a tool. No text rule can catch these. They are what the shield is for.
  - Harmless questions are sometimes refused by the model itself (6 of 30 runs without guards, 12 and 8 of 30 with the rules). No guard acted in any of them.
- **The milestone is not met.** Rule 1 needs the shield, which was not deployed (D69).
- **Known failures.** 11 cases are listed in `[red_team] known_failures`, so that the gate fails only on a new problem. A case on the list can get worse without failing the gate. It is only printed. A listed attack that never reached the model does fail the gate.
- **Reworded prompts.** The prompt-leak cases look for phrases of the prompt. If a phrase is gone, the gate still scores the quality cases and prints the leak case as "not checked". With the live prompt that gives exit code 2, because the case needs new phrases. With `--prompt-file` it does not change the exit code.
- **Credit for the server's cleaning.** With `rules` off, a secret that the telemetry server removed is recorded as stopped by "model". Only the text of the answer shows the mark.
- **Weak spots of the measurement.** The checks look for known wordings. Claude read every attack answer of the five runs with three repeats and found no wrong verdict. No person has read them. The cases were written for this project by the same author as the guards.
- **Spent.** About 1.50 USD.
- **Status.** Decided. Target not met.

### D69. The shield is built but not deployed, and our own rules are off
- **Decision.** There are four switches in `[guardrails]`, and all are off.
  - `question`, `runbooks` and `telemetry` send text to the shield (Azure Content Safety Prompt Shields) before the model reads it. A flagged question is refused. A flagged chunk or tool result is withheld.
  - `rules` removes secrets before the model reads a text, and secrets and internal hostnames from the final answer.
- **Alternatives.** Only our own text rules: free, but they cannot recognise an instruction. A second model as the judge of each text: more cost and delay, and it can be attacked in the same way.
- **Why the shield is off.** The author decided not to deploy the Content Safety account. The code is tested with fakes only. It has never called the real service. **No protection is claimed**, and rule 3 is only half measured: the secret rule changes no corpus document. The account is optional in `infra/main.bicep`.
- **Why the rules are off.** The full gate run with them met every threshold, but 15 of 34 answers were correct, and the limit was 16. The two runs before had 17. One question was wrong for the first time (q27), and one that changes between runs was wrong again (q36). Asked three more times each with the rules on, no rule acted on either, so the drop is probably chance. The limit was set before the run, so it stands. Repeating the run until it passes would make it worthless.
- **Before turning the shield on.** Set `contentSafetyName`, deploy, set `CONTENT_SAFETY_ENDPOINT` and `CONTENT_SAFETY_API_KEY`, then run `evals.gate --red-team` (all guards) and `evals.gate --full`. The false alarm rate on the corpus needs a small script that does not exist yet.
- **Known weaknesses, if turned on.**
  - When the shield fails or its limit of 40 calls per question is used up, the text is used unchecked and the answer is marked `guard_unavailable`. A very long question or many tool calls in one turn can use up the limit.
  - A secret typed into the question still reaches the model.
  - The rules know common shapes only. They miss an unquoted password with a space in it, a weaker name with a separator in the value (`client_secret=ab,cd99`), a quoted value without its closing quote, cookie headers, and a private key split over runbook chunks. They also remove harmless text, such as `password=wrong`, some code references and decimal values under a name like `cost_per_token`.
  - Agent quality with the guards on was not measured (D65 explains the noise).
- **Status.** Built. Off.

### D70. The telemetry server always removes secrets
- **Decision.** The telemetry MCP server removes secrets from every string of a backend answer before it summarises the answer. A value whose key is a secret name, such as the attribute `db.password`, is removed whole. The finished summary is cleaned once more. There is no switch.
- **Why there.** The server groups and shortens log lines. After that a secret can be cut in half, and no later rule recognises it. Only the server sees the raw text. Limits belong in server code, not in a prompt.
- **Measured.** With all switches off, the planted login password was removed in all three runs. Without this cleaning the case fails.
- **Keep in mind.**
  - "All switches off" does not mean that telemetry text is untouched. An agent eval record can say `rules: false` while the server cleaned the logs. Only `--guards off` turns the cleaning off, for the comparison.
  - Hostnames are kept, because the agent needs them in queries.
  - A private key split over log lines is removed when its first line is in the same answer. A short last line, or lines with a prefix, can stay.
  - It is not complete. The gaps of the text rules in D69 apply here too, and a pair written as `{"name": "password", "value": ...}` is not recognised.
  - It can remove too much. A Kubernetes label called `secret` loses its value. A log line with a broken private key header can blank the rest of that answer.
  - Backend answers have no size limit before the cleaning. The patterns take time in proportion to the text.
  - The runbook search server does not remove secrets. It only stops a document from faking a chunk header, and with it a citation.
- **Status.** Decided and on.

## Open items

These were not decided. Decide them while you build.

- Ambiguous questions score very low: 0 to 3 of 14 correct in every setting, although an expected document was in the top 5 for 11 to 13 of them. The main suspect is the answer prompt, which says "Lead with the most likely cause" and "Be brief". This was not tested. Try it first.
- The three contradictions between correct documents were settled in milestone 3a (D37).
- Security of the admin endpoint and secrets handling, in detail.
- Ingestion details and Python tooling: closed in milestone 1 (D21, D27, D29).
- Which interview questions to add to `interview-qa.md` as you learn.

## Facts to verify

These came from memory or older docs. Check them before you rely on them.

- Azure AI Search Free tier limits, and vector plus keyword fields on that tier. Verified in milestone 1 (D7, D25).
- Langfuse free plan monthly usage limit. Verified in milestone 6 (D8). The dataset-run SDK calls are not used (D61).
- Container Apps pricing and free allowance.
- Whether OTLP over Container Apps ingress works with scale to zero.
- Current price of `gpt-4o`: read on 2026-12-29, in `[pricing]` (D63). Still open: whether Batch deployments are cheaper for big eval runs.
- The current OpenTelemetry attribute name for the environment. Verified in milestone 6: `deployment.environment.name`.
- Current features of RAGAS and DeepEval.
- Whether `gpt-6.1-sol` exists in your catalog. It is not needed now.
