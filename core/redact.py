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

# Before the Bearer rule, so that "Bearer <jwt>" is removed whole.
_JWT = re.compile(r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]*")

# The digit lookahead keeps prose such as "Bearer authentication" readable.
_BEARER = re.compile(r"(\bBearer[ \t]+)(?=[A-Za-z0-9._~+/=-]*\d)[A-Za-z0-9._~+/=-]{8,}", re.I)

# "Basic" alone is an ordinary word, so the header name is required.
_BASIC_AUTH = re.compile(
    r"(\bAuthorization[\"']?[ \t]*[:=][ \t]*[\"']?Basic[ \t]+)[A-Za-z0-9+/]{8,}={0,2}", re.I
)

# The password runs to the last "@" of the authority, because a password may hold an "@".
# "?" and "#" end the authority, so "http://host:8080?x=a@b" is not a password.
_URL_PASSWORD = re.compile(
    r"(\b[A-Za-z][A-Za-z0-9+.-]{0,19}://[^\s:/@\"'<>]{0,100}:)"
    r"(?![$<{\[]|%[A-Za-z_]+%|%s)[^\s/?#\"'<>]+(?=@)"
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

# The name may end in a secret word ("db_password"), so nothing is required before it.
_NAMED_VALUE = re.compile(
    rf"(?P<head>(?P<name>(?i:{_STRONG_NAMES}|token|secret))(?:\\?[\"'])?\**[ \t]{{0,3}}"
    r"(?P<sep>=(?!=)|:(?!:))\**(?P<post>[ \t]{0,3}))"
    r"(?:\\\"(?P<edq>[^\"\\\n]+)\\\""
    r"|\"(?P<dq>[^\"\n]+)\""
    r"|'(?P<sq>[^'\n]+)'"
    r"|`(?P<bt>[^`\s]+)`"
    r"|(?P<raw>[^\s,;\"'`&)}\]]+))"
)
_QUOTES = (("edq", '\\"'), ("dq", '"'), ("sq", "'"), ("bt", "`"))
_NOT_A_VALUE_START = "$<{%[=("
_NOT_A_VALUE = {"null", "none", "nil", "true", "false"}
_TYPE_NAMES = {"str", "string", "int", "integer", "bool", "boolean", "bytes", "float", "number"}
_DOTTED_NAME = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+")
_AT_LINE_END = re.compile(r"[ \t]*,?[ \t]*(?:#|\r|\n|$)")


def _is_literal(value: str) -> bool:
    return value[0] not in _NOT_A_VALUE_START and value.lower() not in _NOT_A_VALUE


def _in_label_selector(text: str, start: int) -> bool:
    # A Prometheus selector such as kube_secret_info{secret="orders-db"} names an object.
    # The window is short so that many matches on one long line stay linear.
    line = text[max(0, start - 200) : start].rsplit("\n", 1)[-1]
    return line.rfind("{") > line.rfind("}")


def _keeps_plain_value(match: re.Match[str], value: str, weak: bool) -> bool:
    name = match["name"].lower().replace("-", "_")
    if len(value) < 4 or not _is_literal(value):
        return True
    if "(" in value or "[" in value or _DOTTED_NAME.fullmatch(value):
        return True
    if value.lower().replace("-", "_") == name:
        return True
    if weak and value.isdigit():
        return True
    if match["sep"] == ":" and match["post"]:
        if weak or not _AT_LINE_END.match(match.string, match.end()):
            # Prose such as "from Key Vault" has no digit; a secret usually has one.
            return not any(c.isdigit() for c in value)
        return value.lower() in _TYPE_NAMES
    return False


def _named_value(match: re.Match[str]) -> str:
    if match["sep"] == "=" and _in_label_selector(match.string, match.start()):
        return match[0]
    weak = match["name"].lower() in _WEAK_NAMES
    for group, quote in _QUOTES:
        value = match[group]
        if value is not None:
            if not _is_literal(value) or (weak and value.isdigit()):
                return match[0]
            return f"{match['head']}{quote}{SECRET_MARK}{quote}"
    raw = match["raw"]
    value = raw.rstrip(".:!?")
    if _keeps_plain_value(match, value, weak):
        return match[0]
    return f"{match['head']}{SECRET_MARK}{raw[len(value) :]}"


def redact_secrets(text: str) -> str:
    text = _PRIVATE_KEY.sub(SECRET_MARK, text)
    text = _JWT.sub(SECRET_MARK, text)
    text = _BEARER.sub(lambda m: m[1] + SECRET_MARK, text)
    text = _BASIC_AUTH.sub(lambda m: m[1] + SECRET_MARK, text)
    text = _URL_PASSWORD.sub(lambda m: m[1] + SECRET_MARK, text)
    text = _TOKEN_PREFIXES.sub(SECRET_MARK, text)
    return _NAMED_VALUE.sub(_named_value, text)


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
