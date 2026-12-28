import argparse
import json
import random
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from evals.calibration.pool import PoolItem, load_pool

Split = Literal["tuning", "measurement"]


class SampleItem(PoolItem):
    split: Split


class Sample(BaseModel):
    seed: int
    short: bool
    items: list[SampleItem]


def draw(
    pool: list[PoolItem],
    seed: int,
    tuning_faults: int = 2,
    tuning_n: int = 10,
    measurement_n: int = 20,
) -> Sample:
    rng = random.Random(seed)
    faults = sorted({p.fault for p in pool})
    chosen = set(rng.sample(faults, min(tuning_faults, max(len(faults) - 1, 0))))
    ordered = sorted(pool, key=lambda p: p.id)
    items: list[SampleItem] = []
    short = False
    for split, n, in_split in (
        ("tuning", tuning_n, [p for p in ordered if p.fault in chosen]),
        ("measurement", measurement_n, [p for p in ordered if p.fault not in chosen]),
    ):
        short = short or len(in_split) < n
        picked = rng.sample(in_split, min(n, len(in_split)))
        items += [SampleItem(**p.model_dump(), split=split) for p in picked]
    return Sample(seed=seed, short=short, items=items)


def save_sample(sample: Sample, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(sample.model_dump_json(indent=2) + "\n", encoding="utf-8")


def load_sample(path: Path) -> Sample:
    return Sample.model_validate(json.loads(path.read_text(encoding="utf-8")))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.calibration.sample")
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "sample.json")
    args = parser.parse_args(argv)
    if args.out.exists():
        print(f"{args.out} exists; delete it on purpose to draw again", file=sys.stderr)
        return 2
    sample = draw(load_pool(args.runs), args.seed)
    save_sample(sample, args.out)
    note = " (pool smaller than the target, took what exists)" if sample.short else ""
    print(f"wrote {len(sample.items)} answers to {args.out}{note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
