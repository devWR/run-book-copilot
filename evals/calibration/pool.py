import json
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel


class PoolItem(BaseModel):
    run: str
    case_id: str
    fault: str
    repeat: int
    stop_reason: str
    answer: str
    citations: list[dict[str, str]]

    @property
    def id(self) -> str:
        return f"{self.run}:{self.case_id}:{self.repeat}"


def load_pool(run_paths: Sequence[Path]) -> list[PoolItem]:
    # Only answers the judge saw. Verdict fields are dropped here so none can leak downstream.
    pool = []
    for path in run_paths:
        for rec in json.loads(path.read_text(encoding="utf-8"))["records"]:
            # Baseline runs have no telemetry, so they are a different population.
            if rec.get("error") or rec.get("refusal_reason") is not None or rec.get("baseline"):
                continue
            pool.append(
                PoolItem(
                    run=path.stem,
                    case_id=rec["case_id"],
                    fault=rec["fault"],
                    repeat=rec["repeat"],
                    stop_reason=rec["stop_reason"],
                    answer=rec["answer"],
                    citations=rec["citations"],
                )
            )
    return pool
