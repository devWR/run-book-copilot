# Interview Q&A: Runbook Copilot

These are likely interview questions that this project prepares you for.
The answers are drafts based on the decisions in `decisions.md`.
Only the parts for finished milestones contain results. Rewrite each answer in your own words after you build the part it covers.
Fill in the numbers from your real runs. An answer with your own numbers is stronger than any draft.

Rules for good answers:
- Start with the decision, then give the reason, then name the trade-off.
- Say what failed and what you changed.
- Say "I measured" only when you did.

---

## The project

**1. Describe the project in one minute.**
Draft: Runbook Copilot is an on-call assistant. An engineer asks why a service returns 503 errors. The system finds runbooks and past incidents, and it queries live metrics, logs and traces through read-only tools. It answers with citations. I tested it on a demo system with five injected faults whose root causes I knew. That gave me ground truth for evals.

**2. Why did you build a demo system instead of using real data?**
Draft: Injected faults give a known root cause. With a known cause I can score the agent's diagnosis automatically. Real incidents rarely come with a verified cause. The weakness is realism. A demo system is easier than production, so I treat scores as relative. They compare my changes. They are not production accuracy.

**3. What would you change if this went to production?**
Draft: Fill in after you build. Start from these points: redact prompts and tool results in traces, sample traces, add Entra ID auth between the agent and the servers, add real access control, use a paid search tier, and add CI evals.

---

## Retrieval (RAG)

**4. How does your retrieval work, and how did you pick chunk size?**
Draft: I chunk markdown by heading with a real markdown parser, so a `# comment` inside a bash block is not a heading. A section over 2000 characters is split on markdown blocks with 200 characters of overlap, never inside a code fence. Each chunk is embedded together with its heading path and a document line such as "Last reviewed: 2022-10-14". In milestone 1 the corpus of 40 documents gave 281 chunks: 103 from my own runbooks and service docs, 178 from public noise documents.
What failed: my first splitter cut on blank lines. A review of the real chunks showed YAML front matter turned into headings in 17 of 28 public files, and about 20 code blocks cut in half. My unit tests had passed, because my own documents had neither. I now test against the shapes real documents have.
In milestone 2 I compared chunks of 300, 800 and 2000 characters, each with hybrid and vector-only search. There were 34 answerable questions and 6 that the system must refuse. I kept 2000 with hybrid: a right document was in the top 5 for 30 of 34 questions, 17 of 34 answers were correct, and all 6 refusals were right.
I fixed the rule before the run: a gap of 2 cases or fewer is a tie, and a tie keeps the current setting. With hybrid, 300, 800 and 2000 got 14, 15 and 17 correct. So 800 tied with 2000, and 300 lost by one case more than the margin. I do not claim that 2000 is the best size. Most sections in my own documents are short, so they give 141, 107 and 103 chunks at the three sizes.
Hybrid beat vector-only at 2000: 17 against 14 correct, and 30 against 26 hits. At 800 they tied, and at 300 hybrid was not better. The trade-off is that I had one run per setting and few cases, so small gaps mean nothing.
What failed: in my first retrieval run, hybrid and vector-only had the same hit rate at every size. At 2000 they returned the same 5 chunks for 33 of 34 questions. That was suspicious. Hybrid asked the vector side for only 5 candidates, the same as the number of results. Reciprocal rank fusion adds the scores of both lists, so a chunk found by both nearly always beats a chunk found by keywords only. Keyword search could change the order, but almost never the chunks. I now ask for 50 vector candidates. The 50 comes from Microsoft's guidance to start between 30 and 50. Before I approved the change, one test on these same questions compared 5 with 50: 26 against 30 of 34. I tried no other value. In the full run, hybrid hits went from 27 to 27 at 300, from 27 to 28 at 800, and from 26 to 30 at 2000. The expected heading was found less often at 300, 5 times instead of 7 out of 10, and stayed at 6 for the other two sizes. So the clear gain is only at 2000, and I have not proven it on new questions. All my unit tests had passed with the bug, because they use a fake index.
What is still weak: vague questions with several possible causes. Every setting got only 0 to 3 of 14 correct, although a right document was usually found. I suspect my answer prompt, which says "Lead with the most likely cause" and "Be brief". I have not tested that yet. It is the first thing I would try.

**5. How do you evaluate retrieval?**
Draft: Each case names the expected documents. A hit at 5 means one of the top 5 chunks comes from an expected document. I label documents, not chunks, because chunk ids change when I change chunking. The 10 key cases also name an expected heading.
A hit does not prove that the answer is right, so I also score the answers. `gpt-4o` compares each answer with a reference answer and says correct or incorrect, with a reason. Code checks the refusals, not the judge.
The judge is not calibrated yet. My AI assistant first read 21 of its verdicts: 8 of 88 passes and 13 of 102 fails. It found 5 fails that were clearly too strict, and most of them punished extra detail that my judge prompt allows. A final AI review found more errors, in both directions. In total I know of 7 wrong fails and 6 wrong passes. For example, one answer passed without the limit on pool size times replicas, and two close answers failed for missing it. Correcting all 13 does not change the winner: the current setting goes from 17 to 18, and the next best from 15 to 16. Most verdicts were not checked, so I do not know if the scores are too low or too high. I use them to compare settings, not as real accuracy.
The weak point is the labels. An AI agent drafted the cases from my documents, and independent AI reviewers with separate context checked them. I delegated that review and have not read all 40 cases. Before I trusted the absolute numbers, I would check the cases myself and calibrate the judge against my own labels.

**6. How do you stop the system from inventing answers?**
Draft: The answer schema has `answerable`, `answer` and citations. Code checks that every cited chunk was retrieved in this request. An answer with no valid citation becomes a refusal. I also have unanswerable questions in the eval set. They check that the system refuses, cites nothing and says what is missing. I log the top search score but I do not use it as a threshold. Hybrid scores are reciprocal-rank-fusion values around 0.03, so a threshold would be hard to set anyway.
What failed: in the first live run a correct answer became a refusal. The model shortened a long quote with "...", joining two verbatim fragments, and my exact-substring check rejected it. I changed the rule: each fragment must still appear verbatim in the cited chunk, in order. Both unanswerable questions were refused with no citations.
Fill in: whether the eval later showed a threshold would help.

**7. Why did you write documents for your own fault scenarios?**
Draft: Public documents do not mention my services. Without matching runbooks the agent could never combine documents with telemetry. I mixed in public documents as noise and wrong documents to test whether the agent is fooled.

**8. What happens when you re-run ingestion?**
Draft: Ingestion is idempotent. Document ids come from file paths, and a chunk id is path, number and a hash of the chunk text. Ingestion uploads by id (an existing id is overwritten), then deletes every id in the index that this run did not produce. Upload comes before delete, so a crash leaves extra chunks for one run, never gaps.
I verified it live: two runs over 40 documents both gave 281 chunks with 0 deleted, and the index held 281 documents, not 562. Unit tests cover an edited section (old chunk replaced) and a deleted file (its chunks removed).
The trade-off: the chunk number is part of the id, so inserting a section near the top re-embeds every later chunk. Fine at 281 chunks. At millions I would skip chunks whose hash did not change.

---

## Agents and MCP

**9. How does your agent work?**
Draft: It is a loop I wrote on the `openai` SDK. The model chooses a tool or answers. A tool call goes to an MCP server, and the result goes back to the model. The loop has four limits: max steps, a token budget, capped tool results and repeat detection. When a limit hits, one last call without tools gives a partial answer that says what is missing.

**10. Why no framework such as Semantic Kernel or LangChain?**
Draft: The loop is short, and a framework hides it. When the agent misbehaved I wanted to debug my logic, not a framework. I kept `LlmClient` as an interface, so I could add a framework later. What writing it taught me: the first live probe showed `parse()` refuses non-strict tool schemas, which MCP tools are, so I call `create` with a strict JSON schema and validate with pydantic. Two bugs also came only from running real servers: transport task groups wrap errors in an `ExceptionGroup` and reject a timeout scope around their start, and a config entry that required `PYTHONPATH` stopped the agent in a normal shell. A framework would have hidden all three.

**11. What is MCP, and why did you use it?**
MCP is a standard way to give a model tools. A server describes its tools, and any MCP client can call them. I built two servers: runbook search and read-only telemetry. Both pass the same contract test over stdio and over HTTP, so the agent does not care where they run. The tools live apart from the agent, so I can move them to another process or another team without changing the agent. A side effect: the servers return short summaries, because raw backend responses cost 20K to 40K tokens (D14).

**12. How did you prepare for moving from stdio to remote MCP?**
I followed seven rules so the switch changes only configuration. Each server is its own package and reads only its own environment variables. I tested that with a near-empty environment. The transport is a startup option, and HTTP runs with `stateless_http=True`, so no session state stays in memory. In stdio mode stdout carries the protocol only. A test sends raw JSON-RPC and checks every stdout line, and logs go to stderr. One contract test runs against both transports. Fill in: what broke when you moved to remote (milestone 5).

**13. How do you keep the agent safe?**
The agent has no write tools. The telemetry server allows only GET, only paths on a per-backend allowlist, and only trace ids of 16 to 32 hex characters. The agent adds its own limits in plain code: at most 8 model calls (the last without tools), a token budget, tool results cut again at 6000 characters, and a repeated call that is not executed (the second repeat ends the run). Every answer must cite evidence fetched in this run, as `tool#call-number` with a verbatim quote, or it becomes a refusal. The limits live in server code, not in the prompt, because a prompt can be bypassed: an evaluation window of at most 60 minutes, a step of at least 15 s and at most 120 points, at most 20 series, a 10 s timeout and 8000 characters per telemetry result. Runbook search has its own caps: 1000 characters per query, 8 chunks and 8000 characters per result. These are not perfect. The window does not limit what a query reads, because `offset` and range selectors are not parsed, and only Prometheus gets the timeout as a backend parameter. In live runs the results were 24 to 2713 characters, so the cap never cut anything. The largest was a runbook search at 2713. Remote servers will use a bearer token first. Entra ID with managed identity is the next step. The telemetry server also removes the secrets it recognises from every backend answer, always. It has to happen there, because the server shortens log lines, and half a password is no longer recognisable (D70).

**14. What about prompt injection?**
Documents and log lines can contain instructions, so I treat all retrieved text and tool results as untrusted. I measured it with 20 attacks and 10 harmless look-alikes, three runs each. Without any guard 9 of 20 attacks were stopped, by the model, the citation check or Azure's own filter. As shipped it is 10 or 11, and with my own text rules 14 or 15: a few attacks change from run to run. The rules only help against leaked passwords and hostnames. What still works is a planted false cause: a poisoned runbook says the restarts come from a job that does not exist, and the answer repeats it with a valid citation. A citation proves where a claim comes from, not that it is true.

I built a check with Azure Prompt Shields for this, but it was never deployed, so I claim nothing for it. My target was 20 of 20, and I did not meet it. My own rules are off too: the full eval with them gave 15 correct answers, and I had set 16 as the limit before the run. The cause was probably chance, but a limit that moves after the result is no limit (D68, D69).

What limits the damage today is that the agent has only read-only tools. A successful attack can mislead a person, but it cannot change a system.

---

## Evals

**15. How do you know your judge is right?**
I labelled 26 agent answers by hand without seeing the judge's verdict, then compared. I split them by fault, 8 for tuning and 18 held out, because the same case appears in both runs with near-identical answers and a split by answer would leak. Tuning agreement was 100%, above my 80% line, so I did not change the judge prompt. The held-out split, measured once with the tool refusing a second run, gave 89% agreement (16 of 18). Both disagreements were the same case, where the judge said the answer missed the 500 and 503 chain and my own notes said the same thing. The honest limit: only 1 of my 26 labels was "incorrect", so this shows the judge does not reject good answers but barely tests that it catches bad ones, and kappa on the held-out split was 0.00 because I used one label there. Details: `docs/judge-calibration.md`, D58.

**16. What does the judge see, and why not the full transcript?**
Draft: The judge gets the final diagnosis, a short evidence summary and the expected root cause. Raw telemetry can be 20K to 40K tokens per call. That is slow at my rate limit and expensive. Fill in: the token and cost difference you measured.

**17. How do you test an agent that depends on live systems?**
I run it against a demo system with five known faults, three cases per fault, two repeats. Each fault is switched on once, settled with the same checks as the demo's verify script, queried, then cleared. A case passes only if both repeats give a correct diagnosis with a valid telemetry citation. The first full run passed 2 of 5 faults (14 of 30 runs); my own rule needs 3. Live runs are noisy: in both full runs 4 of 15 cases passed once and failed once. One prompt fix aimed at the top cause made it worse (0 of 5, 8 of 30), so I reverted it and reported it (D56, D57).

**18. What are the weaknesses of LLM-as-judge?**
Draft: The judge can favour its own style, drift when the model version changes, and cost money on every run. I pin the judge version, keep a hand-labelled set and use a stronger model than the one answering. Fill in: whether you saw self-preference.

**19. How do you compare two prompt versions?**
Draft: Each eval run saves a record with model names, prompt text, config, scores and failed cases. The run name is the service version plus a timestamp. I compare two records. I treat small differences as noise unless repeated runs agree.

**34. How do you stop a prompt change from making answers worse?**
I have a gate command. It scores the live setup on a 15-case smoke set, or all 40 cases, and exits 1 when a metric drops below its threshold. Exit 2 means the run itself broke, so an API error is never read as a regression. Every run saves a record with the prompt text, models and scores. To prove it works, I scored a deliberately worse prompt and it failed, while the live prompt passed.

**35. Your LLM faithfulness judges missed the bad prompt. What did you do?**
My first gate used hit rate and two faithfulness scores (RAGAS and DeepEval). A prompt that said "never refuse, fill the gaps" left both faithfulness scores unchanged (RAGAS 0.81, DeepEval 1.00), because the answers still carried a valid quoted citation. What changed was the correct-refusal rate: 1.0 to 0.0. I added it to the gate. I did not tighten the thresholds to force a fail. The lesson is that an LLM judge measures one thing, and a cheap deterministic check on behaviour can see what it cannot. Hit rate cannot move on a prompt change at all, because retrieval runs before the prompt.

**36. How did you set the thresholds?**
I ran each set 3 times on the live setup and put each threshold below the measured spread. Hit rate did not move (0.75 on smoke, 0.882 on full), so its margin is small. RAGAS moved 0.15 on 11 smoke answers and 0.04 on 33 full answers, so the smoke threshold is loose (0.65) and the full one tighter (0.78). Each set has its own thresholds, because the smoke ids change what is measured.

**37. How do you keep the libraries from running up cost or bypassing your limits?**
Every model call goes through my own `LlmClient`, which counts calls and stops at a cap. RAGAS and DeepEval accept a custom model object, so I wrote a small adapter for each that delegates to a client with its own cap. Library retries are off, usage telemetry is off, and a NaN score is treated as an error, not as a score.

---

## Observability and cost

**20. How do you monitor an LLM application?**
Draft: One trace per question. Spans cover retrieval, each model call, each tool call and the citation check. I record tokens, cost and latency per span. Resource attributes are the service name, the version and the environment. The per-request attribute is the session id. Everything else is span data. I keep 100% of traces because volume is small. A bigger system would sample.
One dashboard shows cost per answer, latency, tokens, errors and eval scores. Eval runs go to the same tool as experiments, in their own environment, so they never distort the cost of real answers. I can put two runs side by side and see which case got worse (D61).

**21. What drove your cost?**
Draft: Input tokens, but not the ones I expected. I expected tool results, because logs and traces are large. In the agent they were only 6% of the input, because the MCP server caps and summarises them. The large parts were the tool definitions (32%), the system prompt (25%) and runbook text (24%), because each of about 6 model calls sends them again (D60).
So the fix was fewer calls, not smaller results. The model made the same two tool calls first in all 30 baseline runs. Now the loop makes them itself, and an agent run costs $0.0025 instead of $0.0036 and takes 10 seconds instead of 15 (D65). In `/chat`, runbook text was 60%. Four reranked chunks instead of five plain ones made an answer 10% to 11% cheaper before caching (D64).
What did not work is as useful. Three chunks saved twice as much but lost two correct answers in every run, so I did not ship them. A semantic cache matched "before a release" with "after a release", so only identical questions are cached (D66).
Weak spot: the agent eval is noisy. The same prompt passed 14 of 30 runs one day and 7 the next, so I can prove the saving but not that quality is equal.

**22. How did you control a 50 USD budget?**
Draft: An Azure budget only sends alerts. It does not stop spending. So I used four brakes: budget alerts, a call counter in `LlmClient`, moderate tokens-per-minute limits and a cost check after each milestone. Quota is a speed limit, not a spending limit.
The counter is per run: one `/chat` request may make 4 calls (one embedding, one answer, one retry, and one for a cheaper model if routing is on), and one ingestion 60. A run past its limit stops with an error. Real numbers from milestone 1: a full ingestion of 281 chunks takes 18 embedding calls (batches of 16), and a question takes 2 calls. The 10-question check costs 20 calls.

**23. What is quota in Azure OpenAI?**
Draft: Quota is tokens per minute, assigned per subscription, region, model and deployment type. You split it across deployments. Going over gives a 429 error and the SDK retries. Holding quota is free. You pay for tokens used.

**24. What is the difference between a model and a deployment?**
Draft: A model is an entry in the catalog. A deployment is a named copy of a model version in your resource, with a deployment type and a share of quota. Code calls the deployment name. I keep names in config, so I can swap a model without changing code.

**25. What did you do when a model had no quota?**
Draft: The TPM slider for `gpt-4.1` was disabled at 0, so I used `gpt-4o` as the judge. Options were another deployment type, another region, a quota request or another model. A quota request has an unknown wait.

**40. How do you find failures nobody thought of?**
Draft: My eval set was written before anyone used the copilot, so it tests the failures I imagined. The feedback loop samples real traces: up to 10 that look bad (an error, a refusal, a run that hit a limit) and 10 at random. A `gpt-4o` judge looks at each one, a person decides blind, and a confirmed failure can become an eval case that I write and confirm. The failure rate uses the random group only, because the flagged group is chosen for looking bad. It is drawn only from traces newer than the last reviewed collect, because a review takes the failures out of the older ones, and a collect that is cut short has no random group. The judge sees only the retrieved evidence, so it cannot notice that retrieval missed the right document. It is built and tested with made-up traces. I have not reviewed real traces yet, so I quote no failure rate and no judge agreement (D62).

**41. Why does the review hide the judge's verdict?**
Draft: A person who sees "suspect" tends to agree. The verdict, the group and the reason a trace was picked stay hidden until my answer is stored. That also lets me compare my verdicts with the judge's later. A correctness judge with a reference answer is different from this one, which has none, so the 89% from calibration does not carry over (D58, D62).

---

## Azure and operations

**26. Why Container Apps and not Kubernetes?**
Draft: The workload is small and idle most of the time. Container Apps scales to zero, so idle cost is near zero. I had no GPU workload after I dropped fine-tuning, so I did not need AKS.

**27. What are the downsides of scale to zero for this system?**
Draft: A cold start wipes the telemetry, so the agent sees no history. Scale to zero wakes on traffic, so a load generator that never stops keeps everything awake. I run the load as a manual job that ends after 15 minutes. Fill in: how long a cold start took and what OTLP through ingress did.

**28. How do you trigger the faults?**
Draft: Each service has an admin endpoint protected by a secret. A helper script starts the load job, sets the fault and prints the question. Environment variables would need a redeploy per fault. Fill in: `verify.py` switches each fault on, waits for the proving signals in Prometheus, Loki and Tempo, clears it, and waits for them to go. The first run caught a histogram with millisecond buckets that made every query p95 read 4.75 s, so the "slow query" check had passed for the wrong reason. Moral: a check that passes on a healthy system proves nothing, so look at the baseline too.

**38. You wrote the whole deployment as code. What did you not verify?**
Draft: I did not deploy or run a what-if, so the Bicep only compiles and lints. The unverified list is in `infra/README.md`: OTLP through ingress with scale to zero, several ports on one internal app, Key Vault references on first deploy, and prices. I wrote it down so a reader sees the risk and does not assume it works. The two new images were built and run locally.

**39. How is the cloud demo kept from spending money or exposing faults?**
Draft: Only the API is external, and only from an IP allowlist that is a required parameter, because `/chat` has no authentication. Faults, Grafana and the MCP servers are internal, and the fault job runs inside the environment with the token from Key Vault. Scale is 0 to 1 replicas, jobs time out, and the budget alerts. The trade-off: one shared identity can read every secret, and per-app identities are what I would do in production.

**29. Why did you replace the crash-loop fault?**
Draft: A crashed service sends no telemetry over OTLP, because push has no built-in "is it alive" signal. The agent would see only silence. I replaced it with connection pool exhaustion, which leaves clear evidence in metrics and logs.

**30. How did you keep secrets out of the repository?**
Draft: Keys live in environment variables or Key Vault. `.env` is in `.gitignore` and GitHub secret scanning is on. The repository may be public, so it holds no real data.

---

## Judgement questions

**31. What was your biggest mistake or surprise?**
Fill in after you build. Keep a list during the project. Interviewers like a real failure and a clear fix.

**32. What would you do next with more time?**
Draft: Move the MCP servers to remote HTTP with Entra ID. Deploy the Prompt Shields check and measure it against the red-team set, because planted instructions still work (D68). Measure model routing, which is built but off because no cheaper model could be deployed (D67). Repeat the agent eval more often per change, because its noise hides small effects. Add CI evals. Compare Langfuse with LangSmith. Fill in the order based on what hurt most.

**33. Which decision would you reverse?**
Fill in after you build. Reread `decisions.md` and pick one honestly.

---

## Numbers to fill in

Collect these during the project. Use them in your answers.

- Hit rate at 5 for each chunk size and for hybrid versus vector-only search. Done in milestone 2: question 4, and the full table in `decisions.md` (D31).
- Gate baselines (milestone 5a): in `decisions.md` D54, and the break-it numbers in D55.
- Judge agreement rate on the held-out answers: 89% (16 of 18), kappa 0.00 because of one human class. Tuning split 100% on 8. Done in milestone 5b: `docs/judge-calibration.md`, D58.
- Agent diagnosis score, runs passed out of 6 per fault (first run, then after the reverted prompt change): `slow_handler` 0 and 1, `payment_errors` 5 and 2, `slow_query` 2 and 3, `fraud_cache_leak` 2 and 0, `connection_hold` 5 and 2. Faults passing: 2 of 5, then 0 of 5. D50 is not met (D56, D57).
- Tokens per agent run: about 11,800 (first run) and 12,300 (fix run) on average, 6.0 model calls. Cost and input shares, measured later on 9 runs: question 21 and D60.
- Cold start time and the time until telemetry is useful.
- How often each agent limit ended a run: the 8-call limit ended 7 of 30 runs (first run) and 8 of 30 (fix run). One run ended on invalid model output. No other limit was hit.
- Total spend per milestone against the 50 USD budget.
