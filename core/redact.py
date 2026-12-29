"""Text rules that remove secrets and internal hostnames.

Every quantifier is bounded or applies to one character class, so run time stays linear
in the text length even for hostile input.
"""

import re
from collections.abc import Sequence

SECRET_MARK = "[removed secret]"
HOST_MARK = "[removed host]"

_PRIVATE_KEY = re.compile(
    r"-----BEGIN [A-Z ]{0,20}PRIVATE KEY-----"
    # A block without its end line is still hidden to the end of the text, up to a limit.
    r"(?:[^-]|-(?!----END))"
    r"{0,8000}"
    r"(?:-----END [A-Z ]{0,20}PRIVATE KEY-----)?"
)

_BEARER = re.compile(
    r"(\bBearer[ \t]+)(?=[A-Za-z0-9._~+/=-]{0,200}\d)[A-Za-z0-9._~+/=-]{8,200}", re.I
)

_URL_PASSWORD = re.compile(
    r"(\b[A-Za-z][A-Za-z0-9+.-]{0,19}://[^\s:/@\"'<>]{1,100}:)"
    r"(?![$<{%\[])[^\s/@\"'<>]{1,200}(?=@)"
)

_JWT = re.compile(
    r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{5,500}\.[A-Za-z0-9_-]{5,500}\.[A-Za-z0-9_-]{0,500}"
)

_TOKEN_PREFIXES = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"gh[pousr]_[A-Za-z0-9]{36,255}"
    r"|github_pat_[A-Za-z0-9_]{22,255}"
    r"|sk-(?=[A-Za-z0-9_-]{0,200}\d)[A-Za-z0-9_-]{20,200}"
    r"|xox[abprs]-[A-Za-z0-9-]{10,200}"
    r"|glpat-[A-Za-z0-9_-]{20,100}"
    r"|npm_[A-Za-z0-9]{36}"
    r"|AIza[A-Za-z0-9_-]{35}"
    r"|AKIA[0-9A-Z]{16}"
    r")(?![A-Za-z0-9])"
)

# The name may end in a secret word ("db_password"), so nothing is required before it.
_NAMED_VALUE = re.compile(
    r"(?P<head>(?i:password|passwd|(?<![A-Za-z])pwd|token|secret|api[_-]?key"
    r"|account[_-]?key|shared[_-]?access[_-]?key)[\"']?"
    r"[ \t]{0,3}(?P<sep>[=:])(?P<post>[ \t]{0,3}))"
    r"(?:\"(?P<dq>[^\"\n]{1,200})\"|'(?P<sq>[^'\n]{1,200})'"
    r"|(?P<raw>[^\s,;\"'`&)}\]]{4,200}))"
)
_NOT_A_VALUE_START = "$<{%[=("
_NOT_A_VALUE = {"null", "none", "nil", "true", "false"}


def _is_literal(value: str) -> bool:
    return value[0] not in _NOT_A_VALUE_START and value.lower() not in _NOT_A_VALUE


def _named_value(match: re.Match[str]) -> str:
    head = match["head"]
    for quote, group in (('"', "dq"), ("'", "sq")):
        value = match[group]
        if value is not None:
            if not _is_literal(value):
                return match[0]
            return f"{head}{quote}{SECRET_MARK}{quote}"
    raw = match["raw"]
    value = raw.rstrip(".:!?")
    # After "name: " plain words such as "from Key Vault" are prose, not a value.
    prose_like = match["sep"] == ":" and match["post"] and not any(c.isdigit() for c in value)
    if len(value) < 4 or not _is_literal(value) or prose_like:
        return match[0]
    return f"{head}{SECRET_MARK}{raw[len(value) :]}"


def redact_secrets(text: str) -> str:
    text = _PRIVATE_KEY.sub(SECRET_MARK, text)
    text = _BEARER.sub(lambda m: m[1] + SECRET_MARK, text)
    text = _URL_PASSWORD.sub(lambda m: m[1] + SECRET_MARK, text)
    text = _JWT.sub(SECRET_MARK, text)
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


def redact_hosts(text: str, suffixes: Sequence[str]) -> str:
    # A suffix counts at a label boundary, also when more labels follow it: ".svc" covers
    # "orders.shop.svc.cluster.local".
    wanted = [s.lower() if s.startswith(".") else "." + s.lower() for s in suffixes if s]

    def internal(match: re.Match[str]) -> str:
        host = "." + match[0].lower() + "."
        if any(f"{s}." in host[1:] for s in wanted):
            return HOST_MARK
        return match[0]

    text = _PRIVATE_IPV4.sub(HOST_MARK, text)
    return _HOSTNAME.sub(internal, text) if wanted else text
