from rag.citations import check_answer, normalise, refusal
from rag.models import Citation, ModelAnswer

CID = "r.md#0#aaaaaaaaaaaa"
RET = {
    CID: (
        "Restart the **orders** pod with `kubectl rollout restart`.\n"
        "- Check [spans](http://x) first."
    )
}
NO_CITATION = "I can't answer this from the retrieved documents: the answer had no valid citation."


def _answer(*cites: tuple[str, str], answerable: bool = True, text: str = "x") -> ModelAnswer:
    return ModelAnswer(
        answerable=answerable,
        answer=text,
        citations=[Citation(chunk_id=c, quote=q) for c, q in cites],
    )


def test_valid_citation_kept():
    c = check_answer(_answer((CID, "restart the orders pod"), text="Restart it."), RET)
    assert c.answerable and c.refusal_reason is None and len(c.citations) == 1
    assert c.answer == "Restart it."


def test_markdown_and_smart_quotes_normalised():
    assert normalise("“Check  **spans**”\n- [first](u)") == '"check spans" first'


def test_quote_with_link_text_matches_chunk_with_link():
    assert check_answer(_answer((CID, "Check spans first.")), RET).answerable


def test_unknown_chunk_id_dropped_then_refused():
    c = check_answer(_answer(("other.md#0#bbbbbbbbbbbb", "restart")), RET)
    assert not c.answerable and c.citations == [] and c.refusal_reason == "no_valid_citation"
    assert c.answer == NO_CITATION


def test_quote_not_in_chunk_dropped():
    c = check_answer(_answer((CID, "restart the orders pod"), (CID, "delete the database")), RET)
    assert len(c.citations) == 1 and c.citations[0].quote == "restart the orders pod"


def test_empty_quote_invalid():
    assert check_answer(_answer((CID, "  ")), RET).refusal_reason == "no_valid_citation"


def test_answerable_true_without_citations_refused():
    assert check_answer(_answer(), RET).refusal_reason == "no_valid_citation"


def test_model_refusal_keeps_text_and_clears_citations():
    a = _answer((CID, "restart"), answerable=False, text="The docs do not cover payments.")
    c = check_answer(a, RET)
    assert c.answer == "The docs do not cover payments."
    assert c.citations == [] and c.refusal_reason == "model_refused" and not c.answerable


def test_padded_and_duplicate_ids():
    q = "restart the orders pod"
    c = check_answer(_answer((" " + CID + " ", q), (CID, q.upper())), RET)
    assert [x.chunk_id for x in c.citations] == [CID]


def test_refusal_texts():
    assert refusal("no_documents").answer == (
        "I can't answer this: no documents were retrieved for the question."
    )
    assert refusal("invalid_model_output").answer == (
        "I can't answer this: the model returned an invalid response twice."
    )
    r = refusal("no_valid_citation")
    assert r.answer == NO_CITATION and not r.answerable and r.citations == []


def test_elided_quote_matches_when_each_fragment_is_in_chunk_in_order():
    q = "Restart the **orders** pod...Check spans first."
    assert check_answer(_answer((CID, q)), RET).answerable
    assert check_answer(_answer((CID, "restart the orders pod … check spans")), RET).answerable


def test_elided_quote_rejected_when_a_fragment_is_missing_or_out_of_order():
    assert not check_answer(_answer((CID, "restart the orders pod...delete it")), RET).answerable
    assert not check_answer(_answer((CID, "check spans...restart the orders pod")), RET).answerable
    assert not check_answer(_answer((CID, "...")), RET).answerable


def test_very_short_quote_is_invalid():
    assert check_answer(_answer((CID, "the")), RET).refusal_reason == "no_valid_citation"


def test_elided_quote_of_single_words_is_invalid():
    assert check_answer(_answer((CID, "restart ... first")), RET).refusal_reason == (
        "no_valid_citation"
    )
