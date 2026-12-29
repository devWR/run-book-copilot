"""Finds a similarity threshold for the answer cache, and checks it on pairs it has not seen.

uv run --env-file .env python -m evals.cache_eval

Two embedding calls. "same" pairs should share an answer, "different" pairs must never do so.
"""

import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import openai
from pydantic import BaseModel, ConfigDict

from rag.cache import cosine, facts_of

PAIRS = Path(__file__).parent / "datasets" / "cache_pairs.jsonl"
_BATCH = 40


class Pair(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    kind: Literal["same", "different"]
    split: Literal["tuning", "measurement"]
    first: str
    second: str


@dataclass(frozen=True)
class Scored:
    pair: Pair
    similarity: float
    # The questions name the same things, numbers and negation, so the guard lets them match.
    guard: bool


def load_pairs(path: Path = PAIRS) -> list[Pair]:
    return [Pair(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()]


def score(
    pairs: Sequence[Pair], vectors: Mapping[str, Sequence[float]], names: Sequence[str]
) -> list[Scored]:
    known = frozenset(names)
    return [
        Scored(
            p,
            cosine(vectors[p.first], vectors[p.second]),
            facts_of(p.first, known) == facts_of(p.second, known),
        )
        for p in pairs
    ]


def rates(pairs: Sequence[Scored], threshold: float) -> tuple[int, int]:
    """Right hits among the same pairs, and false hits among the different ones."""
    hits = [s.pair.kind for s in pairs if s.guard and s.similarity >= threshold]
    return hits.count("same"), hits.count("different")


def choose_threshold(tuning: Sequence[Scored]) -> float | None:
    """Halfway between the closest near miss and the next paraphrase above it."""
    if any(s.pair.split != "tuning" for s in tuning):
        raise ValueError("the measurement half must not choose the threshold")
    allowed = [s for s in tuning if s.guard]
    closest = max((s.similarity for s in allowed if s.pair.kind == "different"), default=0.0)
    above = [s.similarity for s in allowed if s.pair.kind == "same" and s.similarity > closest]
    if not above:
        return None
    # Rounded up, so rounding cannot let the near miss in.
    return min(math.ceil((closest + min(above)) / 2 * 1000) / 1000, min(above))


def main() -> int:
    from adapters.azure.llm_client import LlmClient, build_sdk_client
    from core.settings import load_settings

    settings = load_settings()
    oai = settings.azure_openai
    pairs = load_pairs()
    texts = sorted({t for p in pairs for t in (p.first, p.second)})
    batches = [texts[i : i + _BATCH] for i in range(0, len(texts), _BATCH)]
    llm = LlmClient(
        build_sdk_client(oai),
        oai.chat_deployment,
        oai.embedding_deployment,
        oai.embedding_dimensions,
        max_calls=len(batches),
    )
    try:
        vectors = [v for batch in batches for v in llm.embed(batch)]
    except openai.APIError as e:
        print(f"cache eval stopped: {type(e).__name__}", file=sys.stderr)
        return 2
    results = score(pairs, dict(zip(texts, vectors, strict=True)), settings.answer_cache.names)
    for s in sorted(results, key=lambda s: -s.similarity):
        guard = "" if s.guard else "  kept apart by the guard"
        print(f"{s.pair.id}  {s.pair.kind:<9}  {s.pair.split:<11}  {s.similarity:.4f}{guard}")

    halves = {
        name: [s for s in results if s.pair.split == name] for name in ("tuning", "measurement")
    }
    threshold = choose_threshold(halves["tuning"])
    if threshold is None:
        print("\nno threshold works: use the cache for identical questions only")
        return 1
    print(f"\nthreshold from the tuning half: {threshold}")
    false_hits = 0
    for name, half in halves.items():
        right, wrong = rates(half, threshold)
        false_hits += wrong
        same = sum(s.pair.kind == "same" for s in half)
        print(
            f"{name}: {right} of {same} paraphrases hit, {wrong} of {len(half) - same} false hits"
        )
    if false_hits:
        print("a false hit: use the cache for identical questions only")
    return 1 if false_hits else 0


if __name__ == "__main__":
    raise SystemExit(main())
