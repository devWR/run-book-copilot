import threading

import pytest

from rag.cache import AnswerCache, facts_of
from rag.models import ChatResult, CheckedAnswer, Citation

NAMES = ("frontend", "orders", "payments")
X, NEAR_X, Y = [1.0, 0.0], [0.99, 0.141], [0.0, 1.0]


def result(text="Restart."):
    answer = CheckedAnswer(
        answerable=True,
        answer=text,
        citations=[Citation(chunk_id="a#0", quote="restart the pod")],
        refusal_reason=None,
    )
    return ChatResult(answer=answer, retrieved_chunk_ids=["a#0"], top_score=1.0)


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def cache(clock=None, **changes):
    options = {"max_entries": 3, "ttl_s": 60, "threshold": 0.95, "names": NAMES} | changes
    return AnswerCache(clock=clock or Clock(), **options)


def test_the_same_question_is_found_whatever_its_case_and_spaces():
    c = cache()
    c.put("Why is  orders slow?", X, result())
    assert c.get_exact("why is orders SLOW? ") == result()
    assert c.get_exact("why is orders down?") is None


def test_a_similar_question_is_found_with_its_similarity():
    c = cache()
    c.put("Why is orders slow?", X, result())
    found = c.get_similar("What makes orders slow?", NEAR_X)
    assert found is not None
    assert found[0] == result() and found[1] == pytest.approx(0.99, abs=0.001)
    assert c.get_similar("What makes orders slow?", Y) is None


@pytest.mark.parametrize(
    ("stored", "asked"),
    [
        ("Why is orders slow?", "Why is payments slow?"),
        ("Why is orders slow?", "Why is it slow?"),
        ("Can the timeout be 1.5 seconds?", "Can the timeout be 3 seconds?"),
        ("Orders returns 503, why?", "Orders returns 500, why?"),
        ("Should I restart orders?", "Should I not restart orders?"),
        ("Orders is erroring, why?", "Orders isn't erroring, why?"),
        ("Orders is slow with errors", "Orders is slow without errors"),
        ("Orders calls payments and fails", "Orders fails"),
    ],
)
def test_a_different_service_number_or_negation_is_never_a_hit(stored, asked):
    c = cache()
    c.put(stored, X, result())
    # The vectors are identical, so only the guard can tell them apart.
    assert c.get_similar(asked, X) is None


def test_the_closest_allowed_entry_wins():
    c = cache()
    c.put("Why is orders slow today?", NEAR_X, result("near"))
    c.put("Why is orders slow?", X, result("same"))
    c.put("Why is payments slow?", X, result("other service"))
    assert c.get_similar("orders is slow, why", X)[0].answer.answer == "same"


def test_without_a_threshold_only_the_same_question_is_found():
    c = cache(threshold=None)
    c.put("Why is orders slow?", X, result())
    assert c.get_similar("orders is slow, why", X) is None
    assert c.get_exact("Why is orders slow?") is not None


def test_an_expired_entry_is_gone():
    clock = Clock()
    c = cache(clock)
    c.put("Why is orders slow?", X, result())
    clock.now = 60
    assert c.get_exact("Why is orders slow?") is None
    assert c.get_similar("orders is slow, why", X) is None


def test_the_oldest_entry_leaves_when_the_cache_is_full():
    c = cache(max_entries=2)
    for name in ("first", "second", "third"):
        c.put(name, X, result(name))
    assert c.get_exact("first") is None
    assert c.get_exact("second") is not None and c.get_exact("third") is not None


def test_a_refusal_is_not_stored():
    refused = result()
    refused.answer.answerable = False
    c = cache()
    c.put("q", X, refused)
    assert c.get_exact("q") is None


def test_changing_a_returned_result_does_not_change_the_cache():
    c = cache()
    c.put("q", X, result())
    c.get_exact("q").answer.answer = "changed"
    assert c.get_exact("q").answer.answer == "Restart."


def test_parallel_requests_do_not_break_it():
    c = cache(max_entries=5)
    errors = []

    def work(n):
        try:
            for i in range(200):
                c.put(f"{n} {i}", X, result())
                c.get_similar(f"{n} {i}", X)
                c.get_exact(f"{n} {i}")
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []


def test_a_possessive_service_name_is_still_a_name():
    names = frozenset({"frontend", "postgres"})
    assert facts_of("What is the frontend's latency?", names).names == {"frontend"}
    assert facts_of("What is the postgres’ latency?", names).names == {"postgres"}
