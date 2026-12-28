import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from evals.agent_cases import AgentCase
from evals.calibration.label import DEFAULT_LABELS, DEFAULT_SAMPLE, Label, load_labels
from evals.calibration.sample import Sample, SampleItem, load_sample
from evals.calibration.stats import agreement, kappa
from evals.judge import Verdict

RESULTS_DIR = Path(__file__).parent / "results"

JudgeFn = Callable[[SampleItem, AgentCase], Verdict]


class IncompleteLabels(RuntimeError):
    pass


class EmptySplit(RuntimeError):
    pass


class MeasurementAlreadyRun(RuntimeError):
    pass


@dataclass
class MeasureResult:
    split: str
    prompt_version: str
    seed: int
    n: int
    agreement: float
    kappa: float | None
    human_correct: int
    human_incorrect: int
    confusion: dict[str, int]
    borderline_n: int
    borderline_agreement: float | None
    disagreements: list[dict[str, Any]]


def _confusion(pairs: Sequence[tuple[bool, bool]]) -> dict[str, int]:
    return {
        "both_correct": sum(h and j for h, j in pairs),
        "both_incorrect": sum(not h and not j for h, j in pairs),
        "human_only_correct": sum(h and not j for h, j in pairs),
        "judge_only_correct": sum(j and not h for h, j in pairs),
    }


def run_measure(
    split: str,
    sample: Sample,
    labels: Mapping[str, Label],
    judge: JudgeFn,
    cases: Mapping[str, AgentCase],
    prompt_version: str,
    results_dir: Path,
) -> MeasureResult:
    items = [i for i in sample.items if i.split == split]
    if not items:
        raise EmptySplit(f"the sample has no {split} answers (pool too small or one fault only)")
    missing = [i.id for i in items if i.id not in labels]
    if missing:
        raise IncompleteLabels(f"{len(missing)} of {len(items)} {split} answers are not labeled")
    existing = sorted(results_dir.glob(f"{split}-{prompt_version}-*.json"))
    # Measuring the held-out split more than once per prompt would let it steer the tuning.
    if split == "measurement" and existing:
        raise MeasurementAlreadyRun(f"already measured with prompt {prompt_version}: {existing[0]}")

    pairs: list[tuple[bool, bool]] = []
    flagged: list[tuple[bool, bool]] = []
    disagreements = []
    for it in items:
        label = labels[it.id]
        verdict = judge(it, cases[it.case_id])
        pair = (label.correct, verdict.correct)
        pairs.append(pair)
        if label.borderline:
            flagged.append(pair)
        if label.correct != verdict.correct:
            disagreements.append(
                {
                    "case_id": it.case_id,
                    "id": it.id,
                    "human_correct": label.correct,
                    "judge_correct": verdict.correct,
                    "judge_reason": verdict.reason,
                    "note": label.note,
                }
            )
    result = MeasureResult(
        split=split,
        prompt_version=prompt_version,
        seed=sample.seed,
        n=len(items),
        agreement=agreement(pairs),
        kappa=kappa(pairs),
        human_correct=sum(h for h, _ in pairs),
        human_incorrect=sum(not h for h, _ in pairs),
        confusion=_confusion(pairs),
        borderline_n=len(flagged),
        borderline_agreement=agreement(flagged) if flagged else None,
        disagreements=disagreements,
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{split}-{prompt_version}-{len(existing) + 1}.json"
    path.write_text(json.dumps(asdict(result), indent=2) + "\n", encoding="utf-8")
    return result


def format_result(r: MeasureResult) -> str:
    kappa_text = "undefined (one class only)" if r.kappa is None else f"{r.kappa:.2f}"
    border = "none flagged" if r.borderline_agreement is None else f"{r.borderline_agreement:.0%}"
    lines = [
        f"split {r.split}, judge prompt {r.prompt_version}, {r.n} answers",
        f"agreement {r.agreement:.0%}, kappa {kappa_text}",
        f"human labels: {r.human_correct} correct, {r.human_incorrect} incorrect",
        f"confusion: {r.confusion}",
        f"borderline ({r.borderline_n}): {border}",
        f"disagreements ({len(r.disagreements)}):",
    ]
    for d in r.disagreements:
        human = "correct" if d["human_correct"] else "incorrect"
        lines.append(
            f"  {d['case_id']}: human {human}; judge: {d['judge_reason']}; note: {d['note']}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    from adapters.azure.llm_client import LlmClient, build_sdk_client
    from agent.loop import prompt_version
    from core.settings import load_settings
    from evals.agent_cases import load_agent_cases
    from evals.judge import judge_text, load_agent_judge_prompt

    parser = argparse.ArgumentParser(prog="python -m evals.calibration.measure")
    parser.add_argument("--split", choices=["tuning", "measurement"], required=True)
    parser.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)

    settings = load_settings()
    oai = settings.azure_openai
    llm = LlmClient(
        build_sdk_client(oai),
        settings.eval.judge_deployment,
        oai.embedding_deployment,
        oai.embedding_dimensions,
        max_calls=settings.eval.agent_judge_max_calls,
        temperature=0.0,
    )
    prompt = load_agent_judge_prompt()

    def judge(item: SampleItem, case: AgentCase) -> Verdict:
        return judge_text(case.question, "easy", case.expect_diagnosis, item.answer, llm, prompt)

    try:
        result = run_measure(
            args.split,
            load_sample(args.sample),
            load_labels(args.labels),
            judge,
            {c.id: c for c in load_agent_cases()},
            prompt_version(prompt),
            args.results_dir,
        )
    except (EmptySplit, IncompleteLabels, MeasurementAlreadyRun) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(format_result(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
