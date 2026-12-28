# Agent diagnosis judge: calibration result

Judge prompt `evals/prompts/agent_judge.md`, version `ccb8c2ed` (an unmodified copy of `judge.md`). Judge model `gpt-4o`. Protocol (the design spec is not in the repository): the sample is split by fault, because the same case appears in both runs with near-identical answers. The tuning split may be measured repeatedly, and the prompt may be edited once if tuning agreement is below about 80%. The measurement split is measured exactly once per prompt version, which `evals/calibration/measure.py` enforces. When the pool is smaller than the target, the whole pool is used and the result says so.

## What was measured

The author labelled 26 agent answers by hand (correct or incorrect, an optional borderline flag and a note) with the blind labeler. The judge verdicts were not shown. The 26 answers are every answerable answer from the two full agent runs (`evals/runs/agent-20261228T194624Z.json` and `agent-20261228T210724Z.json`). The planned sample was 30 (10 + 20), but the pool had only 26, so the sample is the whole pool.

The split is by fault, seed 20261228: `slow_handler` and `slow_query` for tuning (8 answers), `payment_errors`, `connection_hold` and `fraud_cache_leak` for measurement (18 answers).

## Result

| | Tuning | Measurement |
|---|---|---|
| Answers | 8 | 18 |
| Human labels | 7 correct, 1 incorrect | 18 correct, 0 incorrect |
| Agreement | 100% | 89% (16 of 18) |
| Cohen's kappa | 1.00 | 0.00 |
| Borderline-flagged answers | 2, agreement 100% | 3, agreement 33% |

Tuning agreement was above 80%, so the judge prompt was not edited. The measurement split was run once, as the protocol requires. Result files: `evals/calibration/results/`.

## Disagreements (measurement)

Both are `payment_errors-1`, one per repeat. The author labelled the answer correct, the judge incorrect. The judge's reason: the answer never says that payments returns random 500 errors or that orders answers 503 after retrying. The author's own notes say "names payments; weak evidence" and "cites irrelevant runbook line; no 503 chain". The judge was stricter than the author, for reasons the author also wrote down.

## What this does and does not show

- The judge rarely rejects answers the author considers correct (2 of 18).
- Kappa 0.00 on the measurement split is a property of the labels: the author used only one class there, so kappa cannot be positive. Read the agreement and the two disagreements.
- Across all 26 labels only 1 is incorrect. The calibration therefore cannot show that the judge catches wrong answers. One incorrect answer, in the tuning split, was caught.
- Both runs are mixed in the pool. The 3 answers the judge called incorrect all come from the reverted prompt `d5cc5015` (D57), not from the shipped agent.
- With 8 and 18 answers one disagreement moves agreement by 5 to 12 points. The numbers are an indication, not a precise rate.

The gate's correctness judge (`judge.md`) is still uncalibrated: it judges a different task.
