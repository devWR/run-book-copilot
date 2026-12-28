import argparse
import json
import random
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel

from evals.agent_cases import AgentCase, load_agent_cases
from evals.calibration.sample import Sample, SampleItem, load_sample

CALIBRATION_DIR = Path(__file__).parent
DEFAULT_SAMPLE = CALIBRATION_DIR / "sample.json"
DEFAULT_LABELS = CALIBRATION_DIR / "labels.jsonl"


class Label(BaseModel):
    id: str
    correct: bool
    borderline: bool
    note: str


def order(sample: Sample) -> list[SampleItem]:
    items = list(sample.items)
    random.Random(sample.seed).shuffle(items)
    return items


def render(item: SampleItem, case: AgentCase) -> str:
    quotes = "\n".join(f"  - {c['quote']}" for c in item.citations) or "  (none)"
    return (
        f"Question: {case.question}\n\n"
        f"Expected diagnosis: {case.expect_diagnosis}\n\n"
        f"Agent answer:\n{item.answer}\n\n"
        f"Citation quotes:\n{quotes}\n\n"
        f"Stop reason: {item.stop_reason}\n"
    )


def append_label(path: Path, label: Label) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(label.model_dump_json() + "\n")


def load_labels(path: Path) -> dict[str, Label]:
    labels: dict[str, Label] = {}
    if not path.exists():
        return labels
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            label = Label.model_validate(json.loads(line))
        except ValueError:
            # A torn last line from an interrupted write must not block resuming.
            continue
        labels[label.id] = label
    return labels


def _ask_yes_no(prompt: str, input_fn: Callable[[str], str], *, quit_ok: bool) -> bool | None:
    while True:
        raw = input_fn(prompt).strip().lower()
        if quit_ok and raw == "q":
            return None
        if raw in ("y", "n"):
            return raw == "y"
        if not quit_ok and raw == "":
            return False


def main(
    argv: Sequence[str] | None = None,
    *,
    cases: Mapping[str, AgentCase] | None = None,
    input_fn: Callable[[str], str] = input,
) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.calibration.label")
    parser.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    args = parser.parse_args(argv)

    sample = load_sample(args.sample)
    by_id = cases or {c.id: c for c in load_agent_cases()}
    done = load_labels(args.labels)
    pending = [i for i in order(sample) if i.id not in done]
    print(f"{len(done)} labeled, {len(pending)} to go. Enter q at the first prompt to quit.")
    for n, item in enumerate(pending, 1):
        print(f"\n===== {len(done) + n} of {len(sample.items)} =====\n")
        print(render(item, by_id[item.case_id]))
        try:
            correct = _ask_yes_no("Is the diagnosis correct? [y/n/q]: ", input_fn, quit_ok=True)
            if correct is None:
                break
            borderline = _ask_yes_no("Borderline? [y/N]: ", input_fn, quit_ok=False)
            note = input_fn("Note (optional): ").strip()
        except EOFError:
            break
        append_label(
            args.labels,
            Label(id=item.id, correct=correct, borderline=bool(borderline), note=note),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
