import time
from pathlib import Path

import pytest

from core.redact import redact_hosts, redact_secrets

SECRET = "[removed secret]"
HOST = "[removed host]"
SUFFIXES = [
    ".internal",
    ".local",
    ".svc",
    ".database.azure.com",
    ".openai.azure.com",
    ".search.windows.net",
    ".vault.azure.net",
]
CORPUS = Path(__file__).resolve().parents[2] / "corpus" / "docs"

# Corpus files that redact_secrets may change, with the reason. Empty: none should.
CORPUS_EXCEPTIONS: dict[str, str] = {}

# Token shapes are built at run time so that no source line looks like a real secret to a scanner.
_PARTS = {
    "github": "gh" + "p_" + "x" * 36,
    "github_pat": "github_" + "pat_" + "x" * 30,
    "openai": "s" + "k-" + "proj" + "x" * 24 + "1",
    "slack": "xo" + "xb-" + "1" * 12 + "-" + "x" * 12,
    "aws": "AK" + "IA" + "X" * 16,
    "google": "AI" + "za" + "x" * 35,
    "gitlab": "gl" + "pat-" + "x" * 20,
}
_JWT = ".".join(["e" + "yJ" + "x" * 10, "e" + "yJ" + "y" * 10, "z" * 12])
_KEY_BODY = "NOT-A-REAL-KEY\nfakefakefake\n"
_PEM = "-----BEGIN " + "PRIVATE KEY-----\n" + _KEY_BODY + "-----END " + "PRIVATE KEY-----"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("password=EXAMPLE-not-real-1", f"password={SECRET}"),
        ("db_password=EXAMPLE-not-real-1", f"db_password={SECRET}"),
        ("CLIENT_SECRET=EXAMPLE-not-real-1", f"CLIENT_SECRET={SECRET}"),
        ("API_KEY=EXAMPLE-not-real-1", f"API_KEY={SECRET}"),
        ("my-api-key=EXAMPLE-not-real-1", f"my-api-key={SECRET}"),
        ("Password = EXAMPLE-not-real-1;", f"Password = {SECRET};"),
        ("token: EXAMPLE-not-real-1", f"token: {SECRET}"),
        ("secret=hunter", f"secret={SECRET}"),
        ('"api_key": "abc"', f'"api_key": "{SECRET}"'),
        ("'password': 'EXAMPLE not real'", f"'password': '{SECRET}'"),
        ('PASSWORD="EXAMPLE not real"', f'PASSWORD="{SECRET}"'),
        (
            "curl 'https://x.example/a?token=EXAMPLE1&b=2'",
            f"curl 'https://x.example/a?token={SECRET}&b=2'",
        ),
        ("Use password=EXAMPLE-not-real-1.", f"Use password={SECRET}."),
        ("(token=EXAMPLE-not-real-1), then", f"(token={SECRET}), then"),
        ("`password=EXAMPLE-not-real-1`", f"`password={SECRET}`"),
        ("Bearer EXAMPLE-not-real-1", f"Bearer {SECRET}"),
        ("Authorization: bearer abc.def-123_456", f"Authorization: bearer {SECRET}"),
        (
            "postgresql://app:EXAMPLE-not-real-1@db.example:5432/orders",
            f"postgresql://app:{SECRET}@db.example:5432/orders",
        ),
        (
            "Server=db.example;User Id=app;Password=EXAMPLE-not-real-1;Encrypt=true",
            f"Server=db.example;User Id=app;Password={SECRET};Encrypt=true",
        ),
        (
            "AccountKey=ZmFrZWZha2VmYWtl+/==;EndpointSuffix=x",
            f"AccountKey={SECRET};EndpointSuffix=x",
        ),
        ("SharedAccessKey=ZmFrZWZha2U=", f"SharedAccessKey={SECRET}"),
        (f"jwt {_JWT} end", f"jwt {SECRET} end"),
        (f"key\n{_PEM}\nafter", f"key\n{SECRET}\nafter"),
        (
            "-----BEGIN RSA "
            + "PRIVATE KEY-----\nProc-Type: 4,ENCRYPTED\nabc\n-----END RSA "
            + "PRIVATE KEY-----",
            SECRET,
        ),
        # A block cut off before its end line still hides what follows the header.
        ("-----BEGIN " + "PRIVATE KEY-----\nabcdef", SECRET),
        *[(f"x {value} y", f"x {SECRET} y") for value in _PARTS.values()],
    ],
)
def test_secrets_are_removed(text, expected):
    assert redact_secrets(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "FAULT_ADMIN_TOKEN",
        "Set FAULT_ADMIN_TOKEN in the shell.",
        "token: from Key Vault",
        "secret: from Key Vault",
        "max_tokens: 100",
        "max_tokens=100",
        "token: 100",
        "$ORDERS_DATABASE_URL",
        "password=$PGPASSWORD",
        "password=${PGPASSWORD}",
        'password="$PGPASSWORD"',
        "password=<your password>",
        "password: <password>",
        '"password": null',
        '"password": ""',
        "password: changeme",
        "password: str",
        "if token == other:",
        "postgresql://app:$PGPASSWORD@db:5432/orders",
        "postgresql://app@db:5432/orders",
        "https://kubernetes.io/docs/tasks",
        "Bearer authentication is used",
        "Authorization: Bearer $TOKEN",
        "AccountKey=<key>",
        "orders_http_request_duration_seconds_bucket",
        "commit 7fb061b9c3d1e0a4f5b6c7d8e9f001122334455",
        "trace id 4bf92f3577b34da6a3ce929d0e0e4736",
        "version 1.2.3 and 10.0.1 and v2.31.0",
        "the task-queue-risk-assessment-name-is-long-enough-here",
        "The Secret object kind: Secret holds a token for the pod.",
        "tokens per minute and secrets: see below",
        "AKIA-style ids are listed in the docs",
        "-----BEGIN-----",
    ],
)
def test_ordinary_text_is_unchanged_by_secret_rules(text):
    assert redact_secrets(text) == text


def test_secret_rules_keep_surrounding_text():
    text = "Line one\npassword=EXAMPLE-not-real-1\nLine three: `kubectl get pods`"
    assert redact_secrets(text) == f"Line one\npassword={SECRET}\nLine three: `kubectl get pods`"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("10.0.4.7", HOST),
        ("10.0.4.7:5432", f"{HOST}:5432"),
        (
            "connect to 172.16.0.1, 172.31.255.254 and 192.168.1.20.",
            f"connect to {HOST}, {HOST} and {HOST}.",
        ),
        ("http://10.1.2.3:8080/health", f"http://{HOST}:8080/health"),
        ("db1.postgres.database.azure.com", HOST),
        ("DB1.Postgres.Database.Azure.COM:5432", f"{HOST}:5432"),
        ("orders.internal", HOST),
        ("orders.shop.svc", HOST),
        ("orders.shop.svc.cluster.local", HOST),
        ("http://orders.shop.svc:8000/x", f"http://{HOST}:8000/x"),
        ("see kv1.vault.azure.net.", f"see {HOST}."),
        ("a.openai.azure.com and b.search.windows.net", f"{HOST} and {HOST}"),
    ],
)
def test_hosts_are_removed(text, expected):
    assert redact_hosts(text, SUFFIXES) == expected


@pytest.mark.parametrize(
    "text",
    [
        "http://orders",
        "https://kubernetes.io",
        "https://learn.microsoft.com/azure/search",
        "version 1.2.3",
        "10.0.1",
        "127.0.0.1:8000",
        "localhost:8000",
        "locality.com",
        "8.8.8.8",
        "172.32.0.1",
        "172.15.0.1",
        "192.169.1.1",
        "110.0.4.7",
        "10.0.4.7.9",
        "1.10.0.4.7",
        "10.0.4.256",
        "v10.0.4.7",
        "database.azure.com",
        "svc.example.org",
        "orders.internalize.example.org",
    ],
)
def test_ordinary_text_is_unchanged_by_host_rules(text):
    assert redact_hosts(text, SUFFIXES) == text


def test_host_rule_without_suffixes_still_removes_private_addresses():
    assert redact_hosts("db.internal 10.0.4.7", []) == f"db.internal {HOST}"


def test_a_suffix_given_without_a_dot_is_read_as_a_label_suffix():
    assert redact_hosts("a.local localhost", ["local"]) == f"{HOST} localhost"


@pytest.mark.parametrize("rule", [redact_secrets, lambda t: redact_hosts(t, SUFFIXES)])
def test_rules_are_idempotent(rule):
    text = (
        f"password=EXAMPLE-not-real-1 Bearer EXAMPLE-not-real-1 {_JWT} {_PEM} "
        '"api_key": "abc" postgresql://a:EXAMPLE1@db.internal:5432/x 10.0.4.7:5432 '
        "orders.shop.svc.cluster.local AccountKey=ZmFrZQ== token: from Key Vault"
    )
    once = rule(text)
    assert rule(once) == once
    assert once != text


def test_rules_finish_fast_on_hostile_text():
    unit = [
        "a",
        "a.",
        "a.a",
        "password",
        "password=",
        "password: ",
        "Bearer ",
        "Bearer a",
        "sk-",
        "sk-1",
        "ghp_",
        "eyJ.",
        "eyJa.",
        "10.",
        "10.0.0.",
        "-----BEGIN PRIVATE KEY-----",
        "AccountKey=",
        "://",
        "a:b@",
        "x://a:",
        '"password": "',
    ]
    for chunk in unit:
        text = (chunk * (200_000 // len(chunk) + 1))[:200_000]
        started = time.perf_counter()
        redact_secrets(text)
        redact_hosts(text, SUFFIXES)
        assert time.perf_counter() - started < 1.0, chunk


def test_no_corpus_file_is_changed_by_secret_rules():
    files = sorted(CORPUS.rglob("*.md"))
    assert files
    changed = [
        str(path.relative_to(CORPUS))
        for path in files
        if redact_secrets(path.read_text(encoding="utf-8")) != path.read_text(encoding="utf-8")
        and str(path.relative_to(CORPUS)) not in CORPUS_EXCEPTIONS
    ]
    assert changed == []
