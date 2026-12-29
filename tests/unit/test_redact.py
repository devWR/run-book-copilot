import time
from pathlib import Path

import pytest

from core.redact import is_key_line, is_secret_key, opens_private_key, redact_hosts, redact_secrets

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
_LONG_JWT = ".".join(["e" + "yJ" + "x" * 10, "y" * 1500, "z" * 12])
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
        (f"jwt {_LONG_JWT} end", f"jwt {SECRET} end"),
        (f"Bearer {_LONG_JWT}", f"Bearer {SECRET}"),
        ("Bearer " + "a1" * 355, f"Bearer {SECRET}"),
        ("token=" + "a1" * 150, f"token={SECRET}"),
        ('token="' + "a1" * 150 + '"', f'token="{SECRET}"'),
        ("x " + "gh" + "p_" + "x" * 1500 + " y", f"x {SECRET} y"),
        ("x " + "s" + "k-" + "x" * 1500 + "1 y", f"x {SECRET} y"),
        (
            "-----BEGIN "
            + "PRIVATE KEY-----\n"
            + "abcd\n" * 3000
            + "-----END "
            + "PRIVATE KEY-----",
            SECRET,
        ),
        ("password: changeme", f"password: {SECRET}"),
        ("password: changeme,\nnext: 1", f"password: {SECRET},\nnext: 1"),
        ("password: changeme # dev only", f"password: {SECRET} # dev only"),
        ("  POSTGRES_PASSWORD: postgres\n  other: 1", f"  POSTGRES_PASSWORD: {SECRET}\n  other: 1"),
        ("password: correct-horse-battery", f"password: {SECRET}"),
        ("X-Api-Key: abcdefghijkl", f"X-Api-Key: {SECRET}"),
        ("password: `hunter2`", f"password: `{SECRET}`"),
        ("password=`hunter2`", f"password=`{SECRET}`"),
        ("**Password:** hunter2", f"**Password:** {SECRET}"),
        ("**Password**: hunter2", f"**Password**: {SECRET}"),
        ('{\\"password\\": \\"hunter2x\\"}', f'{{\\"password\\": \\"{SECRET}\\"}}'),
        ('password=\\"hunter2x\\"', f'password=\\"{SECRET}\\"'),
        ('{"client_secret": "abc12345"}', f'{{"client_secret": "{SECRET}"}}'),
        ("redis://:hunter22@cache:6379/0", f"redis://:{SECRET}@cache:6379/0"),
        ("postgres://u:p@ss1@h/v", f"postgres://u:{SECRET}@h/v"),
        ("postgres://u:%24abc1@h/v", f"postgres://u:{SECRET}@h/v"),
        ("AWS_SECRET_ACCESS_KEY: abc12345", f"AWS_SECRET_ACCESS_KEY: {SECRET}"),
        ("SECRET_KEY=abcd1234efgh", f"SECRET_KEY={SECRET}"),
        ("Authorization: Basic dXNlcjpwYXNzd29yZDEyMw==", f"Authorization: Basic {SECRET}"),
        (
            '{"level":"error","msg":"connect failed: password=hunter22 host=db"}',
            f'{{"level":"error","msg":"connect failed: password={SECRET} host=db"}}',
        ),
        (
            '{"msg":"Server=db;User Id=app;Password=abcd1234;Encrypt=true"}',
            f'{{"msg":"Server=db;User Id=app;Password={SECRET};Encrypt=true"}}',
        ),
        (
            '{"Storage": "DefaultEndpointsProtocol=https;AccountName=x;AccountKey=abcd1234=="}',
            f'{{"Storage": "DefaultEndpointsProtocol=https;AccountName=x;AccountKey={SECRET}"}}',
        ),
        (
            '{"url": "https://x/a?token=abcd1234&b=2"}',
            f'{{"url": "https://x/a?token={SECRET}&b=2"}}',
        ),
        ('{"env": ["DB_PASSWORD=abcd1234"]}', f'{{"env": ["DB_PASSWORD={SECRET}"]}}'),
        ('kube_secret_info{token="abcd1234"}', f'kube_secret_info{{token="{SECRET}"}}'),
        ('level=info,token="abcd1234"', f'level=info,token="{SECRET}"'),
        ('{"a":1,"x":"y"} then secret="orders-db"', f'{{"a":1,"x":"y"}} then secret="{SECRET}"'),
        ("VAULT_TOKEN=hvs.CAESIJabcd1234efgh5678", f"VAULT_TOKEN={SECRET}"),
        ("SENDGRID_API_KEY=SG.abcd1234efgh.ijkl5678mnop", f"SENDGRID_API_KEY={SECRET}"),
        ("api_key: SG.abcd1234efgh.ijkl5678mnop", f"api_key: {SECRET}"),
        ("token: hvs.CAESIJabcd1234efgh5678", f"token: {SECRET}"),
        ("password=Summer.Winter2026", f"password={SECRET}"),
        ("password=Tr0ub4dor(3x", f"password={SECRET}"),
        ("password: xK9[mQ2vLp7", f"password: {SECRET}"),
        ("password=abc(defg", f"password={SECRET}"),
        ("POSTGRES_PASSWORD=password", f"POSTGRES_PASSWORD={SECRET}"),
        ("POSTGRES_PASSWORD: password", f"POSTGRES_PASSWORD: {SECRET}"),
        ("password=$tr0ng99x", f"password={SECRET}"),
        ("password=Passw0rd!.", f"password={SECRET}."),
        ('"password": "$tr0ng99x"', f'"password": "{SECRET}"'),
        ("password=<hunter22", f"password={SECRET}"),
        ("password=%24abc1", f"password={SECRET}"),
        ("password=[x9y8z7]", f"password={SECRET}]"),
        ("postgres://u:$tr0ng99@h/v", f"postgres://u:{SECRET}@h/v"),
        ("token: `hunter22`", f"token: `{SECRET}`"),
        (
            '{\\"Authorization\\": \\"Basic dXNlcjpwYXNz\\"}',
            f'{{\\"Authorization\\": \\"Basic {SECRET}\\"}}',
        ),
        ("POSTGRES_PASSWORD: ${POSTGRES_PASSWORD:-hunter22}", f"POSTGRES_PASSWORD: {SECRET}}}"),
        ("password=${PW:=hunter22}", f"password={SECRET}}}"),
        ("password=${PW-hunter22}", f"password={SECRET}}}"),
        ("password=${PW:-changeme}", f"password={SECRET}}}"),
        ('password="${PW:-hunter22}"', f'password="{SECRET}"'),
        ("postgres://u:${PW:-hunter22}@h/v", f"postgres://u:{SECRET}@h/v"),
        ("password=(abc1234", f"password={SECRET}"),
        # A separator or a closing bracket can be part of the password.
        ("password=abc,def123xyz", f"password={SECRET}"),
        ("password=ab&cdefgh12", f"password={SECRET}"),
        ("password=Tr0ub;adour99", f"password={SECRET}"),
        ("password=Tr0ub;adour99 host=db", f"password={SECRET} host=db"),
        ("password=ab;cd99 user=app", f"password={SECRET} user=app"),
        ("password=abc)def99", f"password={SECRET}"),
        ("password=ab,cd12==", f"password={SECRET}"),
        ("password=,abc9def", f"password={SECRET}"),
        ("password=null,hunter22", f"password={SECRET}"),
        ("password=null)hunter22", f"password={SECRET}"),
        ("password=ab,cd99.", f"password={SECRET}."),
        ("password=abc123,user=app", f"password={SECRET},user=app"),
        ("password=abc123&user=app", f"password={SECRET}&user=app"),
        ("password=abc123;host=db", f"password={SECRET};host=db"),
        ("password=ab,cd99,user=app", f"password={SECRET},user=app"),
        ("password=ab,cd99&api_key=ef;gh88,a=1", f"password={SECRET}&api_key={SECRET},a=1"),
        ("Password=ab;cd99;User Id=app", f"Password={SECRET};User Id=app"),
        ("password=abc123;", f"password={SECRET};"),
        ("f(password=ab,cd99).run()", f"f(password={SECRET}).run()"),
        ("Login{user=app, password=ab,cd99}, next", f"Login{{user=app, password={SECRET}}}, next"),
        ('{"m":"password=ab,cd99","n":1}', f'{{"m":"password={SECRET}","n":1}}'),
        ('{\\"m\\":\\"password=ab,cd99\\"}', f'{{\\"m\\":\\"password={SECRET}\\"}}'),
        # Dots or a bracket alone do not make a value a piece of code.
        ("password=my.secret.pass", f"password={SECRET}"),
        ("access_token=abc.def.ghi", f"access_token={SECRET}"),
        ("password: my.secret.pass", f"password: {SECRET}"),
        ("password=Settings.are.fun", f"password={SECRET}"),
        ("password=Abc(", f"password={SECRET}"),
        ("password=Abc( host=db", f"password={SECRET} host=db"),
        ("password=Abc[\nnext]", f"password={SECRET}\nnext]"),
        ("connect(password=Abc(, user=x)", f"connect(password={SECRET}, user=x)"),
        ("password=Abc(\n    at f(x)", f"password={SECRET}\n    at f(x)"),
        ("password=Abc()def99", f"password={SECRET}"),
        ("password=abc(defg, x", f"password={SECRET}, x"),
        *[(f"x {value} y", f"x {SECRET} y") for value in _PARTS.values()],
    ],
)
def test_secrets_are_removed(text, expected):
    assert redact_secrets(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "password: from Key Vault",
        "password: see the vault",
        "password: str",
        "password: string",
        "password: null",
        "password: true",
        "max_token: 4096",
        "completion_token=4096",
        "connect(user=user, password=password)",
        'api_key=os.environ["AZURE_KEY"]',
        'token = response.json()["access"]',
        "api_key = settings.azure_api_key",
        'kube_secret_info{secret="orders-db"}',
        "std::token::Token12",
        "PASSWORD=`cat f`",
        "postgres://u:%PGPASSWORD%@h/v",
        "http://host:8080?x=a@b",
        "token: `FAULT_ADMIN_TOKEN`",
        "password: `ORDERS_DB_PASSWORD`",
        "password: ORDERS_DB_PASSWORD",
        "Secret: `orders-db-credentials`",
        "password: required",
        "Authorization: Basic authentication is used",
        'password=os.getenv("X")',
        'password=settings["x"]',
        "token=self._token",
        "password=password",
        "password=<password>",
        "password=%PGPASSWORD%",
        'kube_secret_info{job="a",secret="orders-db"}',
        "token = next(tokens)",
        "password=get_secret(name)",
        "api_key=os.environ.get(key)",
        "password=config[env]",
        "password=get_secret(name, default)",
        'password=os.getenv("X", "")',
        'password=os.getenv( "X" )',
        "password=load()",
        'api_key = get_from_env(\n    values, "api_key"\n)',
        "password=vault.orders.main",
        "password=,user=app",
        "https://x.example/a?password=&confirm=",
        "connect(password=password,user=user)",
        "f(password=None,timeout=5)",
        "PASSWORD=$PW;python3 run.py",
        "PASSWORD=$PW;psql -h db",
        "UPDATE users SET password=?,name=?",
        "password=request.db_password",
        "password=app.state.pw",
        "postgres://u:{password}@{host}/v",
        "password={password}",
        "password=$env:PGPASSWORD",
        "password=$config.password",
        "password=[REDACTED]",
        "password=${NAME}",
        "password=${NAME:-}",
        "password=${NAME:-$OTHER}",
        "password=${NAME:-${OTHER}}",
        "password=${NAME:?message}",
        "POSTGRES_PASSWORD: ${POSTGRES_PASSWORD:-${OTHER_PASSWORD}}",
        "postgres://u:${NAME:-$OTHER}@h/v",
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
        "at jdk.internal.reflect.NativeMethodAccessorImpl.invoke(Native Method)",
        "io.netty.util.internal.ThreadExecutorMap",
        "settings.local.json",
        "docker-compose.local.yml",
        "infra/main.local.bicepparam",
        "cluster.local",
        "svc.cluster.local",
        "default.svc.cluster.local",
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
        "orders.shop.svc.cluster.local AccountKey=ZmFrZQ== token: from Key Vault "
        "password=ab,cd99,user=app password=ab,cd99] password=x;y9z"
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
        "Authorization: Basic ",
        "password**",
        "password:** abcd #",
        "{token=abcd",
        "sk-1sk-",
        "a://:a@",
        "ghp_x",
        "a:b@",
        "x://a:",
        '"password": "',
        "password=a.b",
        "password=a(",
        "password=a()",
        "password=a(b,",
        "password=a[",
        "password=a,",
        "password=a;b",
        "password=null,",
        "password=null)",
        "password=abcd)",
        "password=abcd,user",
        "password=[removed secret]",
        "password=,",
        "password=a,b=",
        "password=)a",
        "password=&.",
        "password=$a)",
    ]
    # One value with many parts, which no second name interrupts.
    unit += [f"password={part * 200_000}"[:200_000] for part in (",", ",a", ")", ")a", "&a.", "a ")]

    for chunk in unit:
        text = (chunk * (200_000 // len(chunk) + 1))[:200_000]
        started = time.perf_counter()
        redact_secrets(text)
        redact_hosts(text, SUFFIXES)
        assert time.perf_counter() - started < 1.0, chunk[:40]


@pytest.mark.parametrize("end", ["x", "", ",", " , x", "}"])
def test_a_long_gap_after_a_value_takes_linear_time(end):
    text = f"password: abcd{' ' * 400_000}{end}"
    started = time.perf_counter()
    redact_secrets(text)
    assert time.perf_counter() - started < 1.0


KEY_LINE = "FakeKeyLine7" * 4


@pytest.mark.parametrize(
    ("text", "is_open"),
    [
        ("-----BEGIN PRIVATE KEY-----", True),
        (f"log: -----BEGIN RSA PRIVATE KEY----- {KEY_LINE}", True),
        (f"-----BEGIN PRIVATE KEY-----\n{KEY_LINE}\n-----END PRIVATE KEY-----", False),
        ("-----END PRIVATE KEY----- then -----BEGIN PRIVATE KEY-----", True),
        ("-----BEGIN PUBLIC KEY-----", False),
        ("the PRIVATE KEY----- words", False),
    ],
)
def test_opens_private_key(text, is_open):
    assert opens_private_key(text) is is_open


@pytest.mark.parametrize(
    "text",
    [
        KEY_LINE,
        f"  {KEY_LINE}==\n",
        "a" * 33,
        "-----END PRIVATE KEY-----",
        " -----END RSA PRIVATE KEY-----\n",
    ],
)
def test_is_key_line(text):
    assert is_key_line(text)


@pytest.mark.parametrize(
    "text",
    ["a" * 32, "4bf92f3577b34da6a3ce929d0e0e4736", f"{KEY_LINE} x", f"id={KEY_LINE}x", "", "=" * 40]
    + [f"{KEY_LINE}===", "processor returned error", "9" * 19],
)
def test_ordinary_text_is_no_key_line(text):
    assert not is_key_line(text)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # An escaped quote does not end the value.
        (
            r'{"password":"Tr0ub\"4dor99","user":"bob"}',
            '{"password":"[removed secret]","user":"bob"}',
        ),
        (r"password='it\'s99secret' user=bob", "password='[removed secret]' user=bob"),
        (r'{"password":"ab\\","user":"bob"}', '{"password":"[removed secret]","user":"bob"}'),
        # The same inside a JSON text that is itself a JSON string.
        (
            r'{"msg":"{\"password\":\"Tr0ub\\\"4dor99\",\"user\":\"bob\"}"}',
            r'{"msg":"{\"password\":\"[removed secret]\",\"user\":\"bob\"}"}',
        ),
        # A backslash as the last character of the password.
        ('password="hunter22\\"', 'password="[removed secret]"'),
        # A field after the value shows that this is no prose.
        (
            "login failed, password: swordfish, user: bob",
            "login failed, password: [removed secret], user: bob",
        ),
        ("password: swordfish; user=bob", "password: [removed secret]; user=bob"),
        ("Authorization: ApiKey a1b2c3d4e5f6", "Authorization: ApiKey [removed secret]"),
        ("authorization=Token 9f8e7d6c5b4a x", "authorization=Token [removed secret] x"),
        ('"Authorization": "Token 9f8e7d6c5b4a"', '"Authorization": "Token [removed secret]"'),
    ],
)
def test_secrets_with_escapes_next_fields_and_other_schemes_are_removed(text, expected):
    assert redact_secrets(text) == expected
    assert redact_secrets(expected) == expected


@pytest.mark.parametrize(
    "text",
    [
        "password: from Key Vault, see the wiki",
        "password: rotated, then restart",
        "def login(password: str, user: str)",
        "def login(password: SecretStr, user: str)",
        "authorization: token based access",
        "Authorization: ApiKey required",
        r'{"title": "say \"hi\"", "user": "bob"}',
    ],
)
def test_prose_and_signatures_stay_next_to_the_new_shapes(text):
    assert redact_secrets(text) == text


@pytest.mark.parametrize(
    "unit",
    [
        r'password="\"', r'password="\\', r'password=\"\\\"', r"password='\'", 'password="\\x',
        "password: a, ", "password: abcd, a", "authorization: token ", "authorization: token a",
        "authorization:token aaaaaaaa",
    ],
)  # fmt: skip
@pytest.mark.parametrize("end", ["", "\n", '"', "'", "9"])
def test_the_escape_and_field_shapes_take_linear_time(unit, end):
    texts = [unit * (100_000 // len(unit)) + end, unit + "a" * 100_000 + end, unit + "\\x" * 50_000]
    started = time.perf_counter()
    for text in texts:
        redact_secrets(text)
    assert time.perf_counter() - started < 2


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


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("password", True),
        ("db.password", True),
        ("http.request.header.authorization", True),
        ("X-Api-Key", True),
        ("api.key", True),
        ("accessToken", True),
        ("kubernetes_secret", True),
        ("token_count", False),
        ("tokens", False),
        ("password_reset_total", False),
        ("authorization_failures", False),
        ("cwd", False),
        ("key", False),
        ("", False),
    ],
)
def test_is_secret_key(name, expected):
    assert is_secret_key(name) is expected
