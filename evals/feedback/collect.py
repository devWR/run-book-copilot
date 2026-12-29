"""Reads real traces from Langfuse, picks some and asks the judge about each one."""

import os
import random
from collections import Counter
from collections.abc import Sequence, Set
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from adapters.azure.llm_client import (
    CallLimitExceeded,
    LlmClient,
    build_sdk_client,
)
from agent.loop import prompt_version
from core.settings import FeedbackSettings, Settings, SettingsError, load_settings
from core.tracing import TracingConfigError
from evals import m1_check
from evals.agent_cases import load_agent_cases
from evals.cases import load_cases
from evals.feedback.batch import Batch, BatchItem, load_batches, save
from evals.feedback.reviews import REVIEWS, load_reviews
from evals.feedback.select import candidates, pick
from evals.feedback.traces import ROOT_NAMES, FeedbackTrace, rebuild, roots
from evals.feedback.triage import load_triage_prompt, triage
from evals.langfuse_api import EVAL_ENVIRONMENT, LangfuseApi, LangfuseError

OUTPUT_DIR = Path(__file__).parents[1] / "output" / "feedback"

# Far longer than any run may take, and it keeps the query small.
_LONGEST_TRACE = timedelta(hours=1)
_NO_RANDOM_GROUP = "this batch has no random group, so it does not count in the failure rate"


@dataclass(frozen=True)
class Collected:
    batch: Batch
    unread: Counter[str]  # by error, the traces that are left out of the batch
    stopped: str | None  # why it is cut short


def collect(
    api: LangfuseApi,
    llm: LlmClient,
    prompt: str,
    settings: FeedbackSettings,
    *,
    days: int,
    seed: int,
    reviewed: Set[str],
    known_questions: Set[str],
    out_dir: Path,
    now: datetime,
) -> Collected:
    """An empty batch is not saved. After an interrupt, what was collected before it is."""
    start = now - timedelta(days=days)
    spans = [s for name in ROOT_NAMES for s in api.list_spans(start=start, end=now, name=name)]
    listed = [t for t in roots(spans) if t.environment != EVAL_ENVIRONMENT]
    kept = candidates(listed, reviewed=reviewed, known_questions=known_questions)
    by_id = {t.trace_id: t for t in kept}
    random_after = _last_reviewed_collect(listed, reviewed, out_dir)
    if random_after is not None and random_after <= start:
        random_after = None
    items: list[BatchItem] = []
    unread: Counter[str] = Counter()
    stopped = None
    for picked in pick(
        listed,
        reviewed=reviewed,
        known_questions=known_questions,
        flagged_max=settings.flagged_max,
        random_size=settings.random_size,
        random_after=random_after,
        seed=seed,
    ):
        trace = by_id[picked.trace_id]
        verdict, error = None, None
        try:
            trace = _read(api, trace)
        except KeyboardInterrupt:
            stopped = "interrupted"
            break
        except Exception as exc:
            # Without its evidence a person could take a good answer for an unsupported one. The
            # text of a LangfuseError is safe, and it holds the status.
            unread[str(exc) if isinstance(exc, LangfuseError) else type(exc).__name__] += 1
            continue
        try:
            # The judge compares the answer with the evidence, so it needs both.
            if trace.question and trace.answer and trace.evidence:
                verdict = triage(trace, llm, prompt)
        except CallLimitExceeded:
            stopped = "stopped at the call limit"
            break
        except KeyboardInterrupt:
            stopped = "interrupted"
            break
        except Exception as exc:
            # Whatever one trace does, the verdicts before it are already paid for.
            error = type(exc).__name__
        items.append(BatchItem(trace=trace, picked=picked, triage=verdict, triage_error=error))
    if stopped:
        # The flagged traces come first, so the ones that a stop leaves out are the good ones.
        items = [
            i.model_copy(update={"picked": i.picked.model_copy(update={"random": False})})
            for i in items
        ]
        random_after = None
    batch = Batch(
        created_at=now,
        days=days,
        seed=seed,
        prompt_version=prompt_version(prompt),
        listed=len(listed),
        skipped=len(listed) - len(kept),
        random_after=random_after,
        items=tuple(items),
    )
    if items:
        save(batch, out_dir)
    return Collected(batch, unread, stopped)


def _last_reviewed_collect(
    listed: Sequence[FeedbackTrace], reviewed: Set[str], out_dir: Path
) -> datetime | None:
    collected = [
        b.created_at
        for b in load_batches(out_dir)[0]
        if any(i.trace.trace_id in reviewed for i in b.items)
    ]
    # Batches stay on one machine and can be deleted. The reviews are in git.
    started = [t.started_at for t in listed if t.trace_id in reviewed]
    return max([*collected, *started], default=None)


def _read(api: LangfuseApi, root: FeedbackTrace) -> FeedbackTrace:
    end = root.started_at + _LONGEST_TRACE
    return rebuild(root, api.list_spans(start=root.started_at, end=end, trace_id=root.trace_id))


def load_known_questions() -> set[str]:
    # Without the feedback cases: skipping questions that failed before would lower the failure
    # rate.
    return {
        *(c.question for c in load_cases()),
        *(c.question for c in load_agent_cases()),
        *(c["question"] for c in m1_check.load_cases()),
    }


def _now() -> datetime:
    return datetime.now(UTC)


def _judge(settings: Settings) -> LlmClient:
    oai = settings.azure_openai
    return LlmClient(
        build_sdk_client(oai),
        settings.eval.judge_deployment,
        oai.embedding_deployment,
        oai.embedding_dimensions,
        max_calls=settings.feedback.judge_max_calls,
        temperature=0.0,
    )


def main(days: int) -> int:
    try:
        api = LangfuseApi.from_env(os.environ)
    except TracingConfigError as exc:
        print(f"collect not run: {exc}")
        return 2
    except Exception as exc:
        # The text of a client error can hold the URL.
        print(f"collect not run: Langfuse setup failed with {type(exc).__name__}")
        return 2
    try:
        settings = load_settings()
        try:
            judge = _judge(settings)
        except Exception as exc:
            # The text can hold part of the endpoint.
            print(f"collect not run: judge setup failed with {type(exc).__name__}")
            return 2
        result = collect(
            api,
            judge,
            load_triage_prompt(),
            settings.feedback,
            days=days,
            seed=random.SystemRandom().randrange(2**32),
            reviewed=load_reviews(REVIEWS).keys(),
            known_questions=load_known_questions(),
            out_dir=OUTPUT_DIR,
            now=_now(),
        )
    except (SettingsError, LangfuseError) as exc:
        print(f"collect not run: {exc}")
        return 2
    except KeyboardInterrupt:
        print("interrupted: no batch saved")
        return 2
    finally:
        api.close()
    _print_summary(result)
    if result.batch.items:
        print(f"batch saved in {OUTPUT_DIR}")
        if result.stopped:
            print(f"{result.stopped}: the batch holds only what was collected before it")
            print(_NO_RANDOM_GROUP)
    elif result.stopped:
        print(f"{result.stopped}: no batch saved")
    elif result.unread:
        print("no batch saved: no trace could be read")
    else:
        print("no traces to review")
        return 0
    return 2 if result.stopped or not result.batch.items else 0


def _print_summary(result: Collected) -> None:
    """Totals only. `review` shows the trace ids, so a line per trace would give the judge's
    verdict and the group away before the person has answered."""
    batch = result.batch
    print(f"listed {batch.listed}, skipped {batch.skipped}, collected {len(batch.items)}")
    if batch.random_after is not None:
        after = batch.random_after.astimezone(UTC)
        print(f"random group: only traces that started after {after:%Y-%m-%d %H:%M:%S} UTC")
    for error, count in sorted(result.unread.items()):
        print(f"could not be read, {error}: {count}")
    if not batch.items:
        return
    errors = Counter(i.triage_error for i in batch.items if i.triage_error)
    judged = sum(i.triage is not None for i in batch.items)
    print(f"judged: {judged}")
    print(f"not judged, no evidence: {len(batch.items) - judged - errors.total()}")
    for error, count in sorted(errors.items()):
        print(f"failed, {error}: {count}")
