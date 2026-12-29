"""The file that `collect` writes and `review` reads. It holds trace text, so git ignores it."""

from datetime import UTC
from pathlib import Path

from pydantic import AwareDatetime, BaseModel, ConfigDict

from evals.feedback.select import Picked
from evals.feedback.traces import FeedbackTrace
from evals.feedback.triage import TriageVerdict
from evals.run_files import write_json


class BatchItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    trace: FeedbackTrace
    picked: Picked
    triage: TriageVerdict | None
    # An exception type. Both fields are None when there was nothing to judge.
    triage_error: str | None


class Batch(BaseModel):
    model_config = ConfigDict(frozen=True)

    created_at: AwareDatetime
    days: int
    seed: int
    prompt_version: str
    listed: int
    skipped: int
    # None if every listed trace could be drawn, if there is no random group because `collect` was
    # cut short, and in batches from before this field.
    random_after: AwareDatetime | None = None
    items: tuple[BatchItem, ...]


def save(batch: Batch, directory: Path) -> Path:
    path = directory / f"batch-{batch.created_at.astimezone(UTC):%Y%m%dT%H%M%SZ}.json"
    write_json(path, batch.model_dump(mode="json"))
    return path


def load_batches(directory: Path) -> tuple[list[Batch], list[str]]:
    """The batches, and the names of the files that cannot be read."""
    batches, unreadable = [], []
    for path in sorted(directory.glob("batch-*.json")):
        try:
            batches.append(Batch.model_validate_json(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            unreadable.append(path.name)
    return batches, unreadable
