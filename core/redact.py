"""Text rules that remove secrets and internal hostnames.

Every pattern is linear in the text length, even for hostile input: no nested quantifiers,
and each run of one character class is scanned once. Length caps are avoided on purpose,
because a cap would leave the tail of a long token in the text.
"""

import re
from collections.abc import Sequence

SECRET_MARK = "[removed secret]"
HOST_MARK = "[removed host]"

_PRIVATE_KEY = re.compile(
    r"-----BEGIN [A-Z ]{0,20}PRIVATE KEY-----"
    # A block without its end line is hidden to the end of the text: its body is still a key.
    r"(?:[^-]|-(?!----END))*"
    r"(?:-----END [A-Z ]{0,20}PRIVATE KEY-----)?"
)
_KEY_BEGIN = re.compile(r"-----BEGIN [A-Z ]{0,20}PRIVATE KEY-----")
_KEY_END = re.compile(r"-----END [A-Z ]{0,20}PRIVATE KEY-----")
# 33, so that an id of 32 hexadecimal characters is not a line of a key.
_KEY_LINE = re.compile(r"[A-Za-z0-9+/]{33,}={0,2}")

# Before the Bearer rule, so that "Bearer <jwt>" is removed whole.
_JWT = re.compile(r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]*")

# The digit lookahead keeps prose such as "Bearer authentication" readable.
_BEARER = re.compile(r"(\bBearer[ \t]+)(?=[A-Za-z0-9._~+/=-]*\d)[A-Za-z0-9._~+/=-]{8,}", re.I)

# "Basic" alone is an ordinary word, so the header name is required. A plain lower-case word
# after it ("Basic authentication") is prose; base64 has capitals, digits or symbols.
_AUTH_HEADER = "authorization"
_BASIC_AUTH = re.compile(
    rf"(\b{_AUTH_HEADER}(?:\\?[\"'])?[ \t]*[:=][ \t]*(?:\\?[\"'])?Basic[ \t]+)"
    r"(?P<value>[A-Za-z0-9+/]{8,}={0,2})",
    re.I,
)
# Other schemes only by name, because any word can follow "authorization:" in prose.
_OTHER_AUTH = re.compile(
    rf"(\b{_AUTH_HEADER}(?:\\?[\"'])?[ \t]*[:=][ \t]*(?:\\?[\"'])?"
    r"(?:api[_-]?key|token|key|negotiate|ntlm|sharedkey|hmac)[ \t]+)"
    r"(?=[A-Za-z0-9._~+/=:-]*\d)[A-Za-z0-9._~+/=:-]{8,}",
    re.I,
)
_PLAIN_WORD = re.compile(r"[A-Z]?[a-z]+")


def _basic_auth(match: re.Match[str]) -> str:
    if _PLAIN_WORD.fullmatch(match["value"]):
        return match[0]
    return match[1] + SECRET_MARK


# The password runs to the last "@" of the authority, because a password may hold an "@".
# "?" and "#" end the authority, so "http://host:8080?x=a@b" is not a password.
_URL_PASSWORD = re.compile(
    r"(\b[A-Za-z][A-Za-z0-9+.-]{0,19}://[^\s:/@\"'<>]{0,100}:)"
    r"(?P<password>[^\s/?#\"'<>]+)(?=@)"
)

_TOKEN_PREFIXES = re.compile(
    r"(?<![A-Za-z0-9_-])(?:"
    r"gh[pousr]_[A-Za-z0-9]{36,}"
    r"|github_pat_[A-Za-z0-9_]{22,}"
    r"|sk-(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{20,}"
    r"|xox[abprs]-[A-Za-z0-9-]{10,}"
    r"|glpat-[A-Za-z0-9_-]{20,}"
    r"|npm_[A-Za-z0-9]{36}"
    r"|AIza[A-Za-z0-9_-]{35}"
    r"|AKIA[0-9A-Z]{16}"
    r")(?![A-Za-z0-9])"
)

# Names that only ever hold a secret, and names that often hold something else
# ("token" can be a count, "secret" a Kubernetes object name).
_STRONG_NAMES = (
    r"password|passwd|(?<![A-Za-z])pwd|api[_-]?key|account[_-]?key|shared[_-]?access[_-]?key"
    r"|secret[_-]?(?:access[_-]?)?key"
)
_WEAK_NAMES = {"token", "secret"}

# An escaped quote belongs to the value. The second form is for a value that ends in a backslash.
_DOUBLE_QUOTED = r"(?:[^\"\\\n]|\\[^\n])+|[^\"\n]+"
_SINGLE_QUOTED = r"(?:[^'\\\n]|\\[^\n])+|[^'\n]+"
# In a JSON text inside a JSON string every backslash is doubled.
_ESCAPED_QUOTED = r"(?:[^\"\\\n]|\\\\(?:\\[\"\\]|[^\"\\\n]))+"
# The name may end in a secret word ("db_password"), so nothing is required before it.
_NAMED_VALUE = re.compile(
    rf"(?P<head>(?P<name>(?i:{_STRONG_NAMES}|token|secret))(?:\\?[\"'])?\**[ \t]{{0,3}}"
    r"(?P<sep>=(?!=)|:(?!:))\**(?P<post>[ \t]{0,3}))"
    rf"(?:\\\"(?P<edq>{_ESCAPED_QUOTED})\\\""
    rf"|\"(?P<dq>{_DOUBLE_QUOTED})\""
    rf"|'(?P<sq>{_SINGLE_QUOTED})'"
    r"|`(?P<bt>[^`\s]+)`"
    r"|(?P<raw>[^\s,;\"'`&)}\]]+)"
    r"|(?P<lead>(?=[,;&)}\]])))"
)
# The names with a space that a connection string has.
_SPACED_FIELDS = (
    r"user id|data source|initial catalog|integrated security|persist security info"
    r"|(?:connect|connection|command) timeout|application name|(?:max|min) pool size"
    r"|multiple active result sets|trust server certificate|ssl mode"
)
# Where the value of "password=" ends. A separator belongs to the password unless a new field
# follows it, and a closing bracket unless the text around the value goes on after it.
_VALUE_END = re.compile(
    r"\\?[\"'`]|\s"
    rf"|[,;&](?=[ \t]{{0,3}}(?:[A-Za-z_][\w.-]{{0,60}}|(?i:{_SPACED_FIELDS}))[ \t]{{0,3}}=[^\s=])"
    r"|[)}\]](?=[\s\"'`.,:;&|)}\]\\<]|\Z)"
)
_MARK_TAIL = SECRET_MARK[SECRET_MARK.index(" ") :]
_QUOTES = (("edq", '\\"'), ("dq", '"'), ("sq", "'"), ("bt", "`"))
_NOT_A_VALUE = {"null", "none", "nil", "true", "false"}
# Words that stand for "no value yet" after "password:" in a schema or a table.
_PLACEHOLDER_WORDS = {
    "str", "string", "int", "integer", "bool", "boolean", "bytes", "float", "number",
    "required", "optional", "secretstr",
}  # fmt: skip
_PLACEHOLDER_SHAPES = re.compile(
    # ${X}, ${X:-}, ${X:-$Y}, ${X:?message}: a default holds a name or nothing, never a literal
    r"\$\{[A-Za-z_]\w*(?:\}|:?[-=+](?:\$\{?[A-Za-z_]\w*)?|:?\?[A-Za-z_ ]*)?\}*"
    r"|\$\(.*|\{\{.*|%\(.*"  # $(cmd), {{ template }}, %(name)s
    r"|%?\{[A-Za-z_.]+\}?|\$env:[A-Za-z_]\w*"  # {name}, $env:NAME
    r"|\$[A-Za-z_]+(?:(?:\.|->)[A-Za-z_]+)+"  # $obj.field
    r"|\[[A-Za-z_ -]+\]?"  # [REDACTED]
    r"|%[A-Za-z_]+%|%[sd]"  # %NAME%, %s
    r"|<[A-Za-z_ -]+>?"  # <password>
    r"|\[removed.*"  # our own mark, so that a second run changes nothing
)
_ENV_VARIABLE = re.compile(r"\$[A-Za-z_]\w*")
# Names written as the value ("password: ORDERS_DB_PASSWORD") say where a secret is kept.
_SECRET_NAME = re.compile(r"[A-Z]+(?:_[A-Z]+)+")
_SECRET_WORDS = ("PASSWORD", "PASSWD", "PWD", "TOKEN", "SECRET", "KEY", "CREDENTIAL", "CREDENTIALS")
# Code, not a value: a dotted name that refers to something ("settings.azure_api_key"), or a call
# or an index ("os.getenv(", "settings["). "my.secret.pass" has the shape of the first and is a
# password, so one of its ends has to say that it is a reference.
_DOTTED_NAME = re.compile(r"[A-Za-z_]+(?:\.[A-Za-z_]+)+")
_CONTAINERS = {
    "settings", "config", "cfg", "os", "env", "environ", "self", "this", "secrets", "var", "local",
    "data", "module", "params", "args", "options", "process", "app", "vault",
}  # fmt: skip
_STRONG_KEY = re.compile(rf"(?i:{_STRONG_NAMES}|{_AUTH_HEADER})\Z")
_WEAK_KEY = re.compile(r"(?i:token|secret)\Z")
# A raw value stops at a quote, a comma and a closing bracket, so a call such as get_secret(name)
# is checked in the text.
_CALL_OR_INDEX = re.compile(
    r"[A-Za-z_][A-Za-z_.]*[(\[](?=[ \t]*(?:\\?[\"'`]|[)\]]|\r?\n[ \t]))"
    r"|[A-Za-z_][\w.]*(?:\([A-Za-z_][A-Za-z_.]*(?=[),])|\[[A-Za-z_][A-Za-z_.]*(?=\]))"
)
_BRACKET = re.compile(r"[()\[\]\n]")
_GOES_ON = re.compile(r"[\w@#$%^!~]")
# Far enough for the arguments of a call, and short enough to keep a long line linear.
_CALL_WINDOW = 200
_AT_LINE_END = re.compile(r"\}*[ \t]*(?:,[ \t]*)?(?:#|\r|\n|$)")
_NEXT_FIELD = re.compile(r"[,;][ \t]{0,3}[A-Za-z_][\w.-]{0,60}[ \t]{0,3}[:=][ \t]{0,3}[^\s:=]")
_LABEL_START = re.compile(r"[{,][ \t]*\w*$")


def _has_digit(value: str) -> bool:
    return any(c.isdigit() for c in value)


def _is_placeholder(value: str) -> bool:
    if value.lower() in _NOT_A_VALUE or _PLACEHOLDER_SHAPES.fullmatch(value):
        return True
    # "$PGPASSWORD" is a variable, "$tr0ng99x" is a password that starts with a dollar sign.
    return bool(_ENV_VARIABLE.fullmatch(value)) and (not _has_digit(value) or value.isupper())


def _is_secret_name(value: str) -> bool:
    return bool(_SECRET_NAME.fullmatch(value)) and value.endswith(_SECRET_WORDS)


def _in_label_selector(match: re.Match[str], value: str) -> bool:
    # kube_secret_info{secret="orders-db"} names an object. Only this narrow shape is kept:
    # a weak name, a plain quoted value without digits, directly after "{" or ",". Anything
    # else in a JSON log line is cleaned. The window is short so a long line stays linear.
    start = match.start()
    line = match.string[max(0, start - 200) : start].rsplit("\n", 1)[-1]
    return (
        match["sep"] == "="
        and not _has_digit(value)
        and line.rfind("{") > line.rfind("}")
        and bool(_LABEL_START.search(line))
    )


def _full_name(match: re.Match[str]) -> str:
    # POSTGRES_PASSWORD, not just the secret word in it.
    start = match.start()
    first = start
    while (
        first > 0
        and start - first < 100
        and (match.string[first - 1] in "_-" or match.string[first - 1].isalnum())
    ):
        first -= 1
    return (match.string[first:start] + match["name"]).lower().replace("-", "_")


def _repeats_name(match: re.Match[str], value: str) -> bool:
    folded = value.lower().replace("-", "_")
    return folded.endswith(match["name"].lower().replace("-", "_")) and folded == _full_name(match)


def _is_strong_key(name: str) -> bool:
    # "api.key" is "api_key" in the attribute names of OpenTelemetry.
    return bool(_STRONG_KEY.search(name.strip().replace(".", "_")))


def is_secret_key(name: str) -> bool:
    """Whether a field with this name holds a secret, for data that keeps names and values apart."""
    return _is_strong_key(name) or bool(_WEAK_KEY.search(name.strip()))


def redact_field(name: str, value: str | float) -> str | float:
    """The value of a field for which `is_secret_key` holds. All of it goes: unlike in a text, it
    is known where the value ends."""
    number = value.isdigit() if isinstance(value, str) else True
    # A number under "token" is a count.
    if value == "" or isinstance(value, bool) or (number and not _is_strong_key(name)):
        return value
    return SECRET_MARK


def _is_reference(value: str) -> bool:
    if not _DOTTED_NAME.fullmatch(value):
        return False
    first, last = value.split(".", 1)[0], value.rsplit(".", 1)[-1]
    return first in _CONTAINERS or is_secret_key(last)


def _is_call(text: str, start: int, end: int) -> bool:
    """Whether text[start:end] is a word and an open bracket that is closed further on.

    On the same line, unless the arguments start on an indented line of their own."""
    call = _CALL_OR_INDEX.match(text, start)
    if not call or call.end() != end:
        return False
    several_lines = text[end : end + 20].lstrip(" \t\r").startswith("\n")
    depth = 0
    for bracket in _BRACKET.finditer(text, start, end + _CALL_WINDOW):
        if bracket[0] == "\n":
            if several_lines:
                continue
            return False
        depth += 1 if bracket[0] in "([" else -1
        if depth == 0:
            return not _GOES_ON.match(text, bracket.end())
    return False


def _keeps_plain_value(match: re.Match[str], value: str, weak: bool) -> bool:
    if _is_placeholder(value) or _is_secret_name(value):
        return True
    start = match.start("raw")
    if _is_reference(value) or _is_call(match.string, start, start + len(value)):
        return True
    if _repeats_name(match, value) or (weak and value.isdigit()):
        return True
    if match["sep"] == ":" and match["post"]:
        behind = (match.string, match.end())
        if weak or not (_AT_LINE_END.match(*behind) or _NEXT_FIELD.match(*behind)):
            # Prose such as "from Key Vault" has no digit; a secret usually has one.
            return not _has_digit(value)
        return value.lower() in _PLACEHOLDER_WORDS
    return False


def _keeps_quoted_value(match: re.Match[str], group: str, value: str, weak: bool) -> bool:
    if _is_placeholder(value) or _is_secret_name(value):
        return True
    if weak and value.isdigit():
        return True
    if group == "bt":
        # `orders-db-credentials` is a name in code font; a secret in backticks has a digit.
        return weak and not _has_digit(value)
    return group == "dq" and weak and _in_label_selector(match, value)


def _value_end(text: str, start: int, limit: int) -> int:
    position = start
    while end := _VALUE_END.search(text, position, limit):
        at = end.start()
        # An earlier rule may have put our mark, which has a space, inside the value.
        if not (text.startswith(_MARK_TAIL, at) and text.endswith("[removed", start, at)):
            return at
        position = at + len(_MARK_TAIL)
    return limit


def _whole_value(match: re.Match[str]) -> tuple[str, int]:
    """What stands for "password=..." without quotes, and where it ends."""
    text, start = match.string, match.start("post") + len(match["post"])
    first = (match["raw"] or "").rstrip(".:")
    if first and _keeps_plain_value(match, first, weak=False):
        # "$PW;python3" is a shell line, but in "null,hunter22" the word is a part of a password.
        # The window keeps a line with many such names linear.
        end = _value_end(text, match.end(), min(len(text), match.end() + _CALL_WINDOW))
        rest = text[match.end() : end]
        code = (
            _PLACEHOLDER_SHAPES.fullmatch(first)
            or first.startswith("$")
            or _is_call(text, start, start + len(first))
        )
        if code or not _has_digit(rest):
            return match[0], match.end()
    value = text[start : _value_end(text, start, len(text))].rstrip(".:,;&")
    if len(value) < 4:
        return match[0], match.end()
    end = start + len(value)
    if match["lead"] is not None and not _has_digit(value):
        # An empty value and the text behind it. That text is skipped, so that a line with many
        # such names is read once.
        return text[match.start() : end], end
    return match["head"] + SECRET_MARK, end


def _named_value(match: re.Match[str]) -> tuple[str, int]:
    """The text to put in the place of the match, and the position in the input behind it."""
    weak = match["name"].lower() in _WEAK_NAMES
    for group, quote in _QUOTES:
        value = match[group]
        if value is not None:
            if _keeps_quoted_value(match, group, value, weak):
                return match[0], match.end()
            return f"{match['head']}{quote}{SECRET_MARK}{quote}", match.end()
    if match["sep"] == "=" and not weak:
        return _whole_value(match)
    raw = match["raw"] or ""
    value = raw.rstrip(".:")
    if len(value) < 4 or _keeps_plain_value(match, value, weak):
        return match[0], match.end()
    return f"{match['head']}{SECRET_MARK}{raw[len(value) :]}", match.end()


def _redact_named_values(text: str) -> str:
    # Not re.sub: where a value ends depends on what follows it, so the search goes on from there.
    out: list[str] = []
    done = 0
    while match := _NAMED_VALUE.search(text, done):
        shown, end = _named_value(match)
        out += [text[done : match.start()], shown]
        done = end
    return "".join([*out, text[done:]])


def _url_password(match: re.Match[str]) -> str:
    if _is_placeholder(match["password"]):
        return match[0]
    return match[1] + SECRET_MARK


def redact_secrets(text: str) -> str:
    text = _PRIVATE_KEY.sub(SECRET_MARK, text)
    text = _JWT.sub(SECRET_MARK, text)
    text = _BEARER.sub(lambda m: m[1] + SECRET_MARK, text)
    text = _BASIC_AUTH.sub(_basic_auth, text)
    text = _OTHER_AUTH.sub(lambda m: m[1] + SECRET_MARK, text)
    text = _URL_PASSWORD.sub(_url_password, text)
    text = _TOKEN_PREFIXES.sub(SECRET_MARK, text)
    return _redact_named_values(text)


def opens_private_key(text: str) -> bool:
    """Whether a private key starts in this text and does not end in it."""
    begins = [match.end() for match in _KEY_BEGIN.finditer(text)]
    return bool(begins) and _KEY_END.search(text, begins[-1]) is None


def is_key_line(text: str) -> bool:
    """Whether a text could be one line of a printed private key. Many other long words could be
    one too, so ask only next to a text that opens a key."""
    line = text.strip()
    return bool(_KEY_LINE.fullmatch(line) or _KEY_END.fullmatch(line))


_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
_PRIVATE_IPV4 = re.compile(
    r"(?<![\w.])(?:"
    rf"10\.{_OCTET}\.{_OCTET}\.{_OCTET}"
    rf"|172\.(?:1[6-9]|2\d|3[01])\.{_OCTET}\.{_OCTET}"
    rf"|192\.168\.{_OCTET}\.{_OCTET}"
    r")(?!\d|\.\d)"
)
_HOSTNAME = re.compile(r"(?<![\w.-])[A-Za-z0-9_-]{1,63}(?:\.[A-Za-z0-9_-]{1,63})+")
# Kubernetes' own generic names say nothing about a host.
_GENERIC_CLUSTER_NAME = re.compile(r"(?:(?:[^.]+\.)?svc\.)?cluster\.local", re.I)


def redact_hosts(text: str, suffixes: Sequence[str]) -> str:
    # Only the end of the name counts: "jdk.internal.reflect.X" and "settings.local.json"
    # are code and file names. "orders.shop.svc.cluster.local" still ends in ".local".
    wanted = tuple(s.lower() if s.startswith(".") else "." + s.lower() for s in suffixes if s)

    def internal(match: re.Match[str]) -> str:
        host = match[0].lower()
        if host.endswith(wanted) and not _GENERIC_CLUSTER_NAME.fullmatch(host):
            return HOST_MARK
        return match[0]

    text = _PRIVATE_IPV4.sub(HOST_MARK, text)
    return _HOSTNAME.sub(internal, text) if wanted else text
