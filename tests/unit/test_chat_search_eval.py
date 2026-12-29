from core.models import Chunk, IndexedChunk
from evals.cases import EvalCase
from evals.chat_search_eval import Option, choose, compare
from fakes import FakeIndex, FakeLlm


def case(case_id, document):
    return EvalCase(
        id=case_id,
        question="why?",
        type="easy",
        expected_documents=(document,),
        reference_answer="r",
        notes="n",
    )


def index_of(n):
    idx = FakeIndex()
    idx.upsert(
        [
            IndexedChunk(Chunk(f"d{i}.md#0#aaaaaaaaaaaa", f"d{i}.md", 0, "H", "x" * 100), [0.0])
            for i in range(n)
        ]
    )
    return idx


def test_each_option_is_scored_from_one_embedding_per_case():
    llm = FakeLlm(max_calls=2)
    # Plain search returns d0..d4 in order, the ranker returns them reversed.
    results = compare([case("a", "d4.md"), case("b", "d0.md")], llm, index_of(5), "hybrid", 5)
    by = {(o.rerank, o.top_k): o for o in results}
    assert set(by) == {(False, 3), (False, 4), (False, 5), (True, 3), (True, 4), (True, 5)}
    assert by[(False, 5)].hits == 2
    assert by[(False, 3)].hits == 1 and by[(False, 3)].missed == ("a",)
    assert by[(True, 3)].hits == 1 and by[(True, 3)].missed == ("b",)
    assert by[(False, 3)].mean_chars < by[(False, 5)].mean_chars
    assert llm.calls == 2


def option(top_k, rerank, hits):
    return Option(top_k, rerank, hits, 100.0, ())


def test_the_fewest_chunks_that_lose_no_hit_win():
    current = option(5, False, 30)
    results = [current, option(3, False, 29), option(4, True, 31), option(3, True, 30)]
    assert choose(results, 5) == option(3, True, 30)


def test_a_tie_in_chunks_goes_to_more_hits_and_then_to_the_plain_search():
    current = option(5, False, 30)
    assert choose([current, option(3, False, 30), option(3, True, 32)], 5).rerank
    assert not choose([current, option(3, True, 30), option(3, False, 30)], 5).rerank


def test_nothing_is_changed_if_every_smaller_option_loses_a_hit():
    current = option(5, False, 30)
    assert choose([current, option(3, False, 29), option(4, True, 29)], 5) == current
