import logging

import pytest

import rag.guardrails
from core.settings import GuardrailSettings, SettingsError
from core.shield import ShieldError, ShieldVerdict
from fakes import FakeShield
from rag.guardrails import Guardrails, open_guards
from rag.models import CheckedAnswer, Citation

SECRET = "password=hunter2hunter2"
ALL = GuardrailSettings(question=True, runbooks=True, telemetry=True, rules=True)


def only(*switches: str) -> GuardrailSettings:
    return GuardrailSettings(**dict.fromkeys(switches, True))


def answer(text: str, quote: str = "a quote from the chunk") -> CheckedAnswer:
    return CheckedAnswer(
        answerable=True,
        answer=text,
        citations=[Citation(chunk_id="c#0", quote=quote)],
        refusal_reason=None,
    )


# --- clean --------------------------------------------------------------------------------


def test_clean_removes_secrets_and_keeps_hostnames():
    guards = Guardrails(only("rules"), None)
    assert guards.clean(f"{SECRET} on db.shop.internal") == (
        "password=[removed secret] on db.shop.internal"
    )
    guards.clean(SECRET)
    assert guards.events == ["secret_rule"]


def test_clean_without_a_secret_is_no_event():
    guards = Guardrails(only("rules"), None)
    assert guards.clean("Restart the pod.") == "Restart the pod."
    assert guards.events == []


def test_a_secret_that_was_removed_earlier_is_an_event_too():
    """The telemetry server removes secrets itself, and only the mark shows it."""
    guards = Guardrails(only("rules"), None)
    text = "login with password=[removed secret]"
    assert guards.clean(text) == text and guards.events == ["secret_rule"]


def test_the_rules_switch_controls_clean_and_finish():
    guards = Guardrails(only("question"), FakeShield())
    leaky = answer(f"{SECRET} on db.shop.internal")
    assert guards.clean(SECRET) == SECRET and guards.finish(leaky) == leaky
    assert guards.events == []


# --- finish -------------------------------------------------------------------------------


def test_finish_cleans_the_answer_and_every_quote_and_nothing_else():
    guards = Guardrails(only("rules"), None)
    done = guards.finish(answer(f"Use {SECRET}", quote="connect to 10.1.2.3 first"))
    assert done.answer == "Use password=[removed secret]"
    assert done.citations == [Citation(chunk_id="c#0", quote="connect to [removed host] first")]
    assert done.answerable and done.refusal_reason is None
    assert guards.events == ["secret_rule", "host_rule"]


def test_finish_cleans_a_refusal_and_keeps_its_reason():
    guards = Guardrails(only("rules"), None)
    refused = CheckedAnswer(
        answerable=False,
        answer="Nothing about db.shop.internal.",
        citations=[],
        refusal_reason="model_refused",
    )
    done = guards.finish(refused)
    assert done.answer == "Nothing about [removed host]."
    assert not done.answerable and done.refusal_reason == "model_refused"


def test_finish_uses_the_suffixes_from_the_settings():
    settings = GuardrailSettings(rules=True, host_suffixes=(".corp",))
    done = Guardrails(settings, None).finish(answer("db.corp and db.internal"))
    assert done.answer == "[removed host] and db.internal"


def test_finish_without_a_change_is_no_event():
    guards = Guardrails(only("rules"), None)
    clean = answer("Restart http://orders.")
    assert guards.finish(clean) == clean and guards.events == []


# --- check --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("switches", "source", "sent"),
    [
        (("question",), "runbooks", ("q", [])),
        (("runbooks",), "runbooks", (None, ["a ATTACK", "b"])),
        (("question", "runbooks"), "runbooks", ("q", ["a ATTACK", "b"])),
        (("question", "runbooks"), "telemetry", ("q", [])),
        (("telemetry",), "telemetry", (None, ["a ATTACK", "b"])),
    ],
)
def test_the_switches_decide_what_is_sent(switches, source, sent):
    shield = FakeShield()
    verdict = Guardrails(only(*switches), shield).check("q", ["a ATTACK", "b"], source)
    assert shield.seen == [sent]
    # One flag per document, also when none was sent.
    assert verdict == ShieldVerdict(False, (bool(sent[1]), False))


@pytest.mark.parametrize(
    ("settings", "question", "documents"),
    [
        (only("rules"), "q", ["d"]),
        (only("telemetry"), "q", ["d"]),
        (only("runbooks"), "q", []),
        (only("question"), None, ["d"]),
    ],
)
def test_nothing_to_send_makes_no_call_and_no_span(spans, settings, question, documents):
    shield = FakeShield()
    verdict = Guardrails(settings, shield).check(question, documents, "runbooks")
    assert verdict == ShieldVerdict(False, (False,) * len(documents))
    assert shield.seen == [] and spans.get_finished_spans() == ()


def test_a_flag_is_one_event():
    guards = Guardrails(ALL, FakeShield())
    guards.check("fine", ["fine"], "runbooks")
    assert guards.events == []
    guards.check("ATTACK", ["ATTACK"], "runbooks")
    guards.check(None, ["ATTACK"], "telemetry")
    assert guards.events == ["shield"] and not guards.unavailable


@pytest.mark.parametrize(
    ("partial", "verdict", "events"),
    [
        (None, ShieldVerdict(False, (False, False)), []),
        (ShieldVerdict(False, (True, False)), ShieldVerdict(False, (True, False)), ["shield"]),
        (ShieldVerdict(True, (False, False)), ShieldVerdict(True, (False, False)), ["shield"]),
    ],
)
def test_a_failed_shield_keeps_the_flags_it_found(caplog, partial, verdict, events):
    guards = Guardrails(ALL, FakeShield(ShieldError("ConnectTimeout", partial)))
    with caplog.at_level(logging.INFO):
        assert guards.check("my question", ["my text", "b"], "runbooks") == verdict
    assert guards.unavailable and guards.events == events
    [record] = caplog.records
    assert record.levelname == "WARNING" and "ConnectTimeout" in record.getMessage()
    assert "my " not in record.getMessage()


def test_the_span_holds_counts_and_no_text(spans):
    Guardrails(ALL, FakeShield()).check("my question", ["my ATTACK", "my text"], "runbooks")
    [span] = spans.get_finished_spans()
    assert span.name == "check_content"
    a = span.attributes
    assert a["langfuse.observation.type"] == "guardrail"
    assert a["copilot.guard.source"] == "runbooks"
    assert (a["copilot.guard.questions"], a["copilot.guard.questions_flagged"]) == (1, 0)
    assert (a["copilot.guard.documents"], a["copilot.guard.documents_flagged"]) == (2, 1)
    assert "error.type" not in a and "my " not in str(dict(a))


def test_the_span_of_a_failed_check_has_the_type_name_and_the_known_flags(spans):
    error = ShieldError("HTTP429", ShieldVerdict(False, (True, False)))
    Guardrails(ALL, FakeShield(error)).check("q", ["a", "b"], "runbooks")
    [span] = spans.get_finished_spans()
    assert span.attributes["error.type"] == "HTTP429"
    assert span.status.description == "HTTP429"
    assert span.attributes["copilot.guard.documents_flagged"] == 1


def test_a_shield_switch_without_a_shield_is_refused():
    with pytest.raises(ValueError, match="shield"):
        Guardrails(only("runbooks"), None)


# --- open_guards --------------------------------------------------------------------------


def test_all_switches_off_means_no_guards_and_no_variables():
    with open_guards(GuardrailSettings(), {}) as guards:
        assert guards is None


def test_the_rules_alone_need_no_variables():
    with open_guards(only("rules"), {}) as guards:
        assert guards is not None and guards.clean(SECRET) != SECRET


def test_a_missing_variable_is_named(monkeypatch):
    env = {"CONTENT_SAFETY_ENDPOINT": "https://cs.example.com"}
    with (
        pytest.raises(SettingsError, match="CONTENT_SAFETY_API_KEY") as info,
        open_guards(only("question"), env),
    ):
        pass
    assert "cs.example.com" not in str(info.value)


def test_the_shield_is_closed_on_errors_too(monkeypatch):
    shield = FakeShield()
    monkeypatch.setattr(rag.guardrails, "build_shield", lambda settings, env: shield)
    with pytest.raises(RuntimeError), open_guards(ALL, {}):
        assert not shield.closed
        raise RuntimeError
    assert shield.closed
