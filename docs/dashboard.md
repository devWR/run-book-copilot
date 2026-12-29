# The Langfuse dashboard

One dashboard answers two questions: what does an answer cost, and did a change make the answers better or worse. `docs/dashboard.json` builds it. This page explains each widget and is enough to rebuild it by hand.

## Build it

1. In Langfuse, open **Dashboards**, select **New dashboard** and name it `Runbook Copilot`.
2. Drag `docs/dashboard.json` from a file window onto the open dashboard. Seven widgets appear.

The first six widgets were imported on 2026-12-29 into Langfuse Cloud 4.106.0. "Confirmed failures" was added later and not tried live. The file format is internal to Langfuse and can change. If the import fails, build the widgets from the table below.

Two limits of that version shaped the file:

- A fixed daily bucket is rejected, so the bar size follows the date range. Pick a longer range if the "per day" widgets show hours.
- A widget cannot be grouped by experiment name. "Eval scores" groups by code version, so runs on the same commit share a row. Compare single runs on the experiments page.

## Rules for every widget

- **"Answer" means every question**, refusals included, because a refusal also costs money.
- **Eval traffic is excluded.** Every widget except "Eval scores" filters out environment `eval`: "none of `eval`" or "does not contain `eval`". `dev` traces are included, because nothing runs in production.
- **The entry point is the trace name:** `chat_request` for `/chat`, `invoke_agent` for the agent. Traces made before 2026-12-29 have no trace name on their model calls, so their cost shows up without a name.
- Langfuse calculates cost from token counts and its own price list.
- The free plan shows 30 days. The run records in `evals/runs/` are the long-term record of eval scores.

## Widgets

| Widget | View | Value | Group by | Filter |
|---|---|---|---|---|
| Cost per answer | Observations | sum of total cost / unique trace ids (a formula) | trace name, per day | not `eval` |
| Answers per day | Observations | unique trace ids | trace name, per day | not `eval` |
| Latency per answer | Observations | p50 and p95 of latency | observation name | not `eval`; name is `chat_request` or `invoke_agent` |
| Tokens per day | Observations | sum of input tokens (cached ones included) and of output tokens | model, per day | not `eval` |
| Errors | Observations | count | observation name | not `eval`; level is error; name is `chat_request` or `invoke_agent` |
| Eval scores | Numeric scores | average value | trace version and score name | environment is `eval` |
| Confirmed failures | Numeric scores | count | none, per day | not `eval`; score name is `human_ok`; value is 0 |

The latency and error widgets look at root spans only, so they filter by the root spans' names.

## Confirmed failures

The widget counts the scores `human_ok` with value 0 that a person gave in `python -m evals.feedback review`. See "The feedback loop" in the README. The review is the only thing that writes these scores, and it gives them the environment of the reviewed trace, so the widget filters out `eval`.

- **It stays empty until a person has reviewed traces.** No review has been done yet.
- **It was not tried live.** The filter on the numeric value was written from the source of Langfuse 4.106.0 and not imported yet.
- **To get it, import the file again as a new dashboard.** Follow "Build it" with a new, empty dashboard. The widget has a full definition like the others, because the import may drop a filter on a score name that does not exist yet.
- The list of new eval cases is in the weekly report, because a dashboard cannot show it.

## Eval runs next to the dashboard

A run of `evals.gate` or `evals.agent_eval` with `--langfuse` is one experiment. Its name is in the output and in the run record, and the record holds the trace id of each case. Select two experiments in Langfuse to compare them case by case.

- Scores are 0 or 1, or a share between them. A value that does not apply to a case is not sent.
- A case that ended with an error has the text score `case_error`. An agent run with an error also gets `passed` 0, as in the run record. Its other scores are missing, so their averages leave it out.
- An agent case that never ran, for example because its fault did not settle, has no trace. It appears only in the run record, so Langfuse can show a higher pass rate. The record then has `experiment_complete: false`. The run record is the official result.
- **Runs with `--feedback --langfuse` lower "Eval scores".** They send the same score names with environment `eval`, and the widget averages by code version, so the feedback cases, which come from failures, are mixed with the normal cases of that commit. Add `--langfuse` to a feedback run only when that is acceptable. Without it, the run record still holds the result.
- A gate run stopped with Ctrl+C leaves an experiment in Langfuse without a run record.

## Not on the dashboard

Token shares by category (system prompt, tool definitions, runbooks, telemetry) are span metadata, and Langfuse cannot group by metadata. They are visible on each trace.
