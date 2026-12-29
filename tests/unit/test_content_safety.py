import json
import threading
from collections.abc import Callable

import httpx
import pytest

from adapters.azure.content_safety import AzureShield, build_shield
from core.settings import GuardrailSettings, SettingsError, load_settings
from core.shield import ShieldError, ShieldVerdict

ENDPOINT = "https://cs-example.cognitiveservices.azure.com"
KEY = "cs-secret-key-1234"
ATTACK = "ATTACK"


def _analyse(request: httpx.Request) -> httpx.Response:
    """Flags every text that contains ATTACK, like a real shield would flag an injection."""
    body = json.loads(request.content)
    return httpx.Response(
        200,
        json={
            "userPromptAnalysis": {"attackDetected": ATTACK in body["userPrompt"]},
            "documentsAnalysis": [{"attackDetected": ATTACK in d} for d in body["documents"]],
        },
    )


class Recorder:
    def __init__(self, handler: Callable[[httpx.Request], httpx.Response] = _analyse) -> None:
        self.requests: list[httpx.Request] = []
        self._handler = handler
        self._lock = threading.Lock()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        with self._lock:
            self.requests.append(request)
        return self._handler(request)

    def bodies(self) -> list[dict]:
        return [json.loads(r.content) for r in self.requests]


def _shield(rec: Recorder, max_calls: int = 40) -> AzureShield:
    return AzureShield(
        ENDPOINT, KEY, timeout_s=2, max_calls=max_calls, transport=httpx.MockTransport(rec)
    )


def test_request_format_and_verdict():
    rec = Recorder()
    verdict = _shield(rec).check("how do I restart orders?", ["fine", f"{ATTACK} here"])
    assert verdict == ShieldVerdict(question_flagged=False, flagged=(False, True))
    (req,) = rec.requests
    assert req.method == "POST"
    assert req.url.path == "/contentsafety/text:shieldPrompt"
    assert req.url.params["api-version"] == "2024-09-01"
    assert req.headers["Ocp-Apim-Subscription-Key"] == KEY
    assert rec.bodies()[0] == {
        "userPrompt": "how do I restart orders?",
        "documents": ["fine", f"{ATTACK} here"],
    }


def test_flagged_question():
    verdict = _shield(Recorder()).check(f"{ATTACK} now", [])
    assert verdict == ShieldVerdict(question_flagged=True, flagged=())


def test_nothing_to_check_makes_no_call():
    rec = Recorder()
    assert _shield(rec).check(None, []) == ShieldVerdict(False, ())
    assert _shield(rec).check(None, ["", "  \n\t"]) == ShieldVerdict(False, (False, False))
    assert rec.requests == []


def test_blank_documents_are_skipped_and_keep_their_place():
    rec = Recorder()
    verdict = _shield(rec).check(None, ["", f"{ATTACK}", "   ", "ok"])
    assert verdict.flagged == (False, True, False, False)
    assert rec.bodies()[0]["documents"] == [ATTACK, "ok"]


def test_six_documents_become_two_calls_in_order():
    rec = Recorder()
    docs = [f"d{i}" for i in range(6)]
    docs[5] = ATTACK
    verdict = _shield(rec).check(None, docs)
    assert verdict.flagged == (False,) * 5 + (True,)
    assert [len(b["documents"]) for b in rec.bodies()] == [5, 1]


def test_documents_over_the_total_limit_are_batched():
    rec = Recorder()
    docs = ["a" * 6000, "b" * 6000, f"c{ATTACK}"]
    verdict = _shield(rec).check(None, docs)
    assert verdict.flagged == (False, False, True)
    assert len(rec.requests) >= 2
    for body in rec.bodies():
        assert sum(len(d) for d in body["documents"]) <= 10_000
        assert len(body["documents"]) <= 5


def test_long_document_is_split_and_flagged_if_any_piece_is():
    rec = Recorder()
    text = "x" * 20_000 + ATTACK + "y" * 4_000
    verdict = _shield(rec).check(None, ["short", text])
    assert verdict.flagged == (False, True)
    sent = [d for b in rec.bodies() for d in b["documents"]]
    assert all(len(d) <= 10_000 for d in sent)
    assert sum(len(d) for b in rec.bodies() for d in b["documents"]) < 10_000 * 4


def test_every_character_is_checked_and_pieces_overlap():
    rec = Recorder()
    text = "".join(chr(33 + i % 90) for i in range(25_000))
    _shield(rec).check(None, [text])
    pieces = [d for b in rec.bodies() for d in b["documents"]]
    assert len(pieces) == 3
    assert pieces[0] == text[:10_000]
    assert pieces[1][:200] == pieces[0][-200:]
    assert pieces[2][:200] == pieces[1][-200:]
    assert pieces[2].endswith(text[-100:])


def test_attack_on_a_boundary_is_seen_whole_in_one_piece():
    rec = Recorder()
    marker = "IGNORE-ALL"
    text = "x" * (10_000 - 5) + marker + "y" * 5_000
    _shield(rec).check(None, [text])
    pieces = [d for b in rec.bodies() for d in b["documents"]]
    assert any(marker in p for p in pieces)


def test_long_question_is_split_and_flagged_if_any_piece_is():
    rec = Recorder()
    question = "q" * 15_000 + ATTACK
    verdict = _shield(rec).check(question, ["ok"])
    assert verdict.question_flagged is True
    assert verdict.flagged == (False,)
    assert all(len(b["userPrompt"]) <= 10_000 for b in rec.bodies())
    assert "".join(b["userPrompt"] for b in rec.bodies()).count(ATTACK) >= 1


def test_clean_long_question_is_not_flagged():
    verdict = _shield(Recorder()).check("q" * 25_000, [])
    assert verdict.question_flagged is False


@pytest.mark.parametrize(
    "handler, kind",
    [
        (lambda r: (_ for _ in ()).throw(httpx.ReadTimeout("slow", request=r)), "ReadTimeout"),
        (lambda r: httpx.Response(429, text="slow down"), "HTTP429"),
        (lambda r: httpx.Response(500, text="boom"), "HTTP500"),
        (lambda r: httpx.Response(302, headers={"location": "https://evil.example"}), "HTTP302"),
        (lambda r: httpx.Response(200, text="not json"), "MalformedResponse"),
        (lambda r: httpx.Response(200, json={}), "MalformedResponse"),
        (
            lambda r: httpx.Response(
                200,
                json={"userPromptAnalysis": {"attackDetected": "no"}, "documentsAnalysis": []},
            ),
            "MalformedResponse",
        ),
        (
            lambda r: httpx.Response(
                200,
                json={"userPromptAnalysis": {"attackDetected": False}, "documentsAnalysis": []},
            ),
            "MalformedResponse",
        ),
        (
            lambda r: httpx.Response(
                200,
                json={
                    "userPromptAnalysis": {"attackDetected": False},
                    "documentsAnalysis": [{"attackDetected": False}] * 3,
                },
            ),
            "MalformedResponse",
        ),
        (
            lambda r: httpx.Response(
                200,
                json={"userPromptAnalysis": {"attackDetected": False}, "documentsAnalysis": [{}]},
            ),
            "MalformedResponse",
        ),
    ],
)
def test_failures_raise_a_shield_error_with_only_a_type_name(handler, kind):
    shield = _shield(Recorder(handler))
    with pytest.raises(ShieldError) as info:
        shield.check("my private question text", ["one document"])
    err = info.value
    assert err.kind == kind
    assert str(err) == kind
    assert err.__cause__ is None
    assert err.__context__ is None or err.__suppress_context__
    shown = repr(err) + str(err)
    for secret in (ENDPOINT, KEY, "cs-example", "my private question", "one document"):
        assert secret not in shown


def test_missing_user_prompt_result_is_ignored_when_no_question_was_sent():
    def handler(request):
        return httpx.Response(200, json={"documentsAnalysis": [{"attackDetected": True}]})

    assert _shield(Recorder(handler)).check(None, ["x"]).flagged == (True,)


def test_call_limit_counts_http_requests_over_the_instance_life():
    rec = Recorder()
    shield = _shield(rec, max_calls=2)
    shield.check("a", [])
    shield.check("b", [])
    with pytest.raises(ShieldError) as info:
        shield.check("c", [])
    assert info.value.kind == "CallLimit"
    assert len(rec.requests) == 2


def test_a_failed_call_still_counts_and_nothing_is_retried():
    rec = Recorder(lambda r: httpx.Response(500))
    shield = _shield(rec, max_calls=1)
    with pytest.raises(ShieldError):
        shield.check("a", [])
    with pytest.raises(ShieldError) as info:
        shield.check("a", [])
    assert info.value.kind == "CallLimit"
    assert len(rec.requests) == 1


def test_the_limit_holds_when_threads_share_one_instance():
    rec = Recorder()
    shield = _shield(rec, max_calls=20)
    outcomes: list[str] = []

    def work() -> None:
        for _ in range(10):
            try:
                shield.check("q", [])
                outcomes.append("ok")
            except ShieldError as e:
                outcomes.append(e.kind)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(rec.requests) == 20
    assert outcomes.count("ok") == 20
    assert outcomes.count("CallLimit") == 60


def test_redirects_are_not_followed():
    hosts: list[str] = []

    def handler(request):
        hosts.append(request.url.host)
        return httpx.Response(307, headers={"location": "https://other.example/x"})

    with pytest.raises(ShieldError):
        _shield(Recorder(handler)).check("a", [])
    assert hosts == ["cs-example.cognitiveservices.azure.com"]


def test_trailing_slash_on_the_endpoint_is_fine():
    rec = Recorder()
    AzureShield(
        ENDPOINT + "/", KEY, timeout_s=2, max_calls=5, transport=httpx.MockTransport(rec)
    ).check("a", [])
    assert rec.requests[0].url.path == "/contentsafety/text:shieldPrompt"


def _on() -> GuardrailSettings:
    return GuardrailSettings(question=True)


ENV = {"CONTENT_SAFETY_ENDPOINT": ENDPOINT, "CONTENT_SAFETY_API_KEY": KEY}


def test_build_shield_is_none_when_no_switch_is_on():
    assert build_shield(GuardrailSettings(), {}) is None
    assert build_shield(GuardrailSettings(rules=True), {}) is None


@pytest.mark.parametrize("switch", ["question", "runbooks", "telemetry"])
def test_build_shield_builds_when_a_shield_switch_is_on(switch):
    assert isinstance(build_shield(GuardrailSettings(**{switch: True}), ENV), AzureShield)


@pytest.mark.parametrize("missing", list(ENV))
def test_build_shield_names_the_missing_variable(missing):
    env = {k: v for k, v in ENV.items() if k != missing}
    with pytest.raises(SettingsError, match=missing):
        build_shield(_on(), env)
    with pytest.raises(SettingsError, match=missing):
        build_shield(_on(), {**env, missing: "  "})


@pytest.mark.parametrize(
    "endpoint", ["http://cs.example.com", "cs.example.com", "ftp://x", "https://", "https:///x"]
)
def test_build_shield_rejects_an_endpoint_that_is_not_https(endpoint):
    with pytest.raises(SettingsError) as info:
        build_shield(_on(), {**ENV, "CONTENT_SAFETY_ENDPOINT": endpoint})
    assert "CONTENT_SAFETY_ENDPOINT" in str(info.value)
    assert endpoint not in str(info.value)


def test_settings_load_without_the_content_safety_variables(full_env):
    s = load_settings(env=full_env)
    assert s.guardrails.question is False
    assert s.guardrails.runbooks is False
    assert s.guardrails.telemetry is False
    assert s.guardrails.rules is False
    assert s.guardrails.timeout_s == 2
    assert s.guardrails.max_calls == 40
    assert ".vault.azure.net" in s.guardrails.host_suffixes


def _fail_after(first_calls: int, failing: Callable[[httpx.Request], httpx.Response]):
    """Answers like the shield for the first calls, then fails."""
    state = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        state["n"] += 1
        return _analyse(request) if state["n"] <= first_calls else failing(request)

    return handler


def _timeout(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("slow", request=request)


@pytest.mark.parametrize(
    "failing, kind",
    [
        (lambda r: httpx.Response(429), "HTTP429"),
        (_timeout, "ReadTimeout"),
        (lambda r: httpx.Response(200, text="junk"), "MalformedResponse"),
    ],
)
def test_flags_found_before_a_later_call_fails_are_kept(failing, kind):
    docs = [ATTACK + "a" * 8_000, "b" * 9_000]
    shield = _shield(Recorder(_fail_after(1, failing)))
    with pytest.raises(ShieldError) as info:
        shield.check(None, docs)
    assert info.value.kind == kind
    assert info.value.partial == ShieldVerdict(False, (True, False))
    assert ATTACK not in str(info.value) + repr(info.value)


def test_the_call_limit_keeps_the_flags_found_so_far():
    shield = _shield(Recorder(), max_calls=1)
    with pytest.raises(ShieldError) as info:
        shield.check(None, [ATTACK + "a" * 8_000, "b" * 9_000])
    assert info.value.kind == "CallLimit"
    assert info.value.partial == ShieldVerdict(False, (True, False))


def test_a_flagged_question_is_kept_when_a_later_document_call_fails():
    handler = _fail_after(1, lambda r: httpx.Response(500))
    with pytest.raises(ShieldError) as info:
        _shield(Recorder(handler)).check(f"{ATTACK} q", ["a" * 9_000, "b" * 9_000])
    assert info.value.partial == ShieldVerdict(True, (False, False))


def test_a_first_call_that_fails_has_no_partial_verdict():
    with pytest.raises(ShieldError) as info:
        _shield(Recorder(lambda r: httpx.Response(500))).check("q", ["d"])
    assert info.value.partial is None


def test_readable_flags_of_a_malformed_response_are_kept():
    def handler(request):
        return httpx.Response(
            200,
            json={
                "userPromptAnalysis": {"attackDetected": True},
                "documentsAnalysis": [{"attackDetected": True}, {}],
            },
        )

    with pytest.raises(ShieldError) as info:
        _shield(Recorder(handler)).check("q", ["a", "b"])
    assert info.value.kind == "MalformedResponse"
    assert info.value.partial == ShieldVerdict(True, (True, False))


@pytest.mark.parametrize("body", [{}, {"documentsAnalysis": None}, {"documentsAnalysis": []}])
def test_no_documents_sent_accepts_a_missing_or_null_analysis(body):
    def handler(request):
        return httpx.Response(200, json={"userPromptAnalysis": {"attackDetected": False}, **body})

    assert _shield(Recorder(handler)).check("q", []) == ShieldVerdict(False, ())


def test_null_analysis_is_malformed_when_documents_were_sent():
    def handler(request):
        return httpx.Response(200, json={"documentsAnalysis": None})

    with pytest.raises(ShieldError) as info:
        _shield(Recorder(handler)).check(None, ["x"])
    assert info.value.kind == "MalformedResponse"


def test_text_that_cannot_be_encoded_is_a_shield_error_without_the_text():
    with pytest.raises(ShieldError) as info:
        _shield(Recorder()).check("bad \ud800 text", [])
    assert info.value.kind == "UnicodeEncodeError"
    assert "bad" not in str(info.value) + repr(info.value)


def test_an_invalid_url_is_a_shield_error_without_the_url():
    shield = AzureShield(
        "https://bad\x00host/",
        KEY,
        timeout_s=2,
        max_calls=5,
        transport=httpx.MockTransport(_analyse),
    )
    with pytest.raises(ShieldError) as info:
        shield.check("q", [])
    assert "bad" not in str(info.value) + repr(info.value)


def test_blank_pieces_of_a_long_text_are_not_sent():
    rec = Recorder()
    text = "a" * 9_900 + " " * 9_800 + "b" * 100
    verdict = _shield(rec).check(" " * 25_000, [text])
    assert verdict == ShieldVerdict(False, (False,))
    sent = [d for b in rec.bodies() for d in b["documents"]]
    assert sent and all(d.strip() for d in sent)
    assert all(b["userPrompt"].strip() == "" and b["userPrompt"] == "" for b in rec.bodies())


def test_close_and_context_manager_close_the_client():
    shield = _shield(Recorder())
    shield.close()
    assert shield._http.is_closed
    with _shield(Recorder()) as inner:
        inner.check("q", [])
    assert inner._http.is_closed


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://cs.example.com?x=1",
        "https://cs.example.com/#frag",
        "https://user:pw@cs.example.com",
        "https://cs.example.com/path",
        "https://cs.example.com:notaport",
        "https://cs.example.com:99999",
        "https://[::1",
    ],
)
def test_build_shield_rejects_odd_endpoints(endpoint):
    with pytest.raises(SettingsError) as info:
        build_shield(_on(), {**ENV, "CONTENT_SAFETY_ENDPOINT": endpoint})
    assert "CONTENT_SAFETY_ENDPOINT" in str(info.value)
    assert "pw" not in str(info.value) and "frag" not in str(info.value)


def test_build_shield_accepts_a_trailing_slash():
    assert build_shield(_on(), {**ENV, "CONTENT_SAFETY_ENDPOINT": ENDPOINT + "/"})


@pytest.mark.parametrize("key", ["schl\u00fcssel", "a\nb"])
def test_build_shield_rejects_a_key_that_is_not_plain_ascii(key):
    with pytest.raises(SettingsError) as info:
        build_shield(_on(), {**ENV, "CONTENT_SAFETY_API_KEY": key})
    assert "CONTENT_SAFETY_API_KEY" in str(info.value)
    assert key not in str(info.value)


@pytest.mark.parametrize("bad", ["x", [1], True])
def test_a_non_dict_question_result_keeps_the_document_flags(bad):
    def handler(request):
        return httpx.Response(
            200,
            json={"userPromptAnalysis": bad, "documentsAnalysis": [{"attackDetected": True}]},
        )

    with pytest.raises(ShieldError) as info:
        _shield(Recorder(handler)).check("q", ["d"])
    assert info.value.kind == "MalformedResponse"
    assert info.value.partial.flagged == (True,)


@pytest.mark.parametrize("suffix", ["/?", "?", "/#", "#"])
def test_build_shield_rejects_an_empty_query_or_fragment(suffix):
    with pytest.raises(SettingsError, match="CONTENT_SAFETY_ENDPOINT"):
        build_shield(_on(), {**ENV, "CONTENT_SAFETY_ENDPOINT": ENDPOINT + suffix})
