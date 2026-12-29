"""Finds the fewest chunks `/chat` can show without losing a document it finds today.

uv run --env-file .env python -m evals.chat_search_eval

Retrieval only, on the live index: one embedding, one plain and one reranked search per answerable
case. The full gate decides whether answers stay good.
"""

import sys
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import fmean

import openai
from azure.core.exceptions import AzureError

from core.index import RerankError, VectorIndex
from core.models import SearchHit, SearchMode
from evals.cases import EvalCase, load_cases
from evals.scoring import document_hit
from rag.answering import chunk_text

SMALLER = (3, 4)


@dataclass(frozen=True)
class Option:
    top_k: int
    rerank: bool
    hits: int
    # What the model would read, as a stand-in for input tokens.
    mean_chars: float
    missed: tuple[str, ...]


def compare(
    cases: Sequence[EvalCase], llm, index: VectorIndex, mode: SearchMode, current_k: int
) -> list[Option]:
    found: dict[bool, list[list[SearchHit]]] = {False: [], True: []}
    for case in cases:
        [vector] = llm.embed([case.question])
        found[False].append(index.search(case.question, vector, current_k, mode))
        found[True].append(index.search_reranked(case.question, vector, current_k))
    options = []
    for rerank, results in found.items():
        # Fewer chunks are the start of the same ranking, so one search covers every count.
        for k in (*SMALLER, current_k):
            missed = tuple(
                c.id
                for c, hits in zip(cases, results, strict=True)
                if not document_hit(c, [h.chunk_id for h in hits[:k]])
            )
            chars = fmean(sum(len(chunk_text(h)) for h in hits[:k]) for hits in results)
            options.append(Option(k, rerank, len(cases) - len(missed), chars, missed))
    return options


def choose(options: Sequence[Option], current_k: int) -> Option:
    current = next(o for o in options if o.top_k == current_k and not o.rerank)
    good = [o for o in options if o.hits >= current.hits]
    best = min(good, key=lambda o: (o.top_k, -o.hits, o.rerank))
    # Reranking the same number of chunks saves nothing.
    return best if best.top_k < current_k else current


def main() -> int:
    from adapters.azure.llm_client import LlmClient, build_sdk_client
    from adapters.azure.vector_index import AzureVectorIndex
    from core.settings import load_settings

    settings = load_settings()
    oai = settings.azure_openai
    cases = [c for c in load_cases() if c.answerable]
    llm = LlmClient(
        build_sdk_client(oai),
        oai.chat_deployment,
        oai.embedding_deployment,
        oai.embedding_dimensions,
        max_calls=len(cases),
    )
    index = AzureVectorIndex(settings.search, oai.embedding_dimensions)
    current_k = settings.search.top_k
    try:
        options = compare(cases, llm, index, settings.search.mode, current_k)
    except (openai.APIError, AzureError, RerankError) as e:
        # A RerankError names the type of the error below it. Other messages can hold endpoints.
        detail = f" ({e})" if isinstance(e, RerankError) else ""
        print(f"comparison stopped: {type(e).__name__}{detail}", file=sys.stderr)
        return 2
    print("chunks  ranker  right document  characters  missed")
    for o in options:
        print(
            f"{o.top_k:>6}  {'yes' if o.rerank else 'no':<6}  {o.hits:>6} of {len(cases):<5}  "
            f"{o.mean_chars:>10.0f}  {' '.join(o.missed)}"
        )
    best = choose(options, current_k)
    print(f"\nchosen: top_k = {best.top_k}, rerank = {str(best.rerank).lower()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
