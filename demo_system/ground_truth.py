import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FAULTS_PATH = Path(__file__).with_name("faults.json")
SERVICES = frozenset({"frontend", "orders", "payments"})
LOAD_PROFILES = frozenset({"normal", "peak"})
QUERY_KINDS = frozenset({"promql", "logql", "traceql"})


class GroundTruthError(ValueError):
    pass


@dataclass(frozen=True)
class RootCause:
    service: str
    cause: str


@dataclass(frozen=True)
class Signal:
    name: str
    kind: str
    query: str


@dataclass(frozen=True)
class Fault:
    id: int
    switch: str
    service: str
    load_profile: str
    symptom_question: str
    root_cause: RootCause
    proving_signals: tuple[Signal, ...]
    distractors: tuple[str, ...]


def _service(value: str, where: str) -> str:
    if value not in SERVICES:
        raise GroundTruthError(f"{where}: unknown service {value!r}")
    return value


def _strings(value: Any, where: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise GroundTruthError(f"{where}: distractors must be a list of strings")
    return tuple(value)


def _signal(raw: dict[str, Any], where: str) -> Signal:
    kind = raw["kind"]
    if kind not in QUERY_KINDS:
        raise GroundTruthError(f"{where}: unknown query kind {kind!r}")
    if not raw["query"].strip():
        raise GroundTruthError(f"{where}: empty query")
    return Signal(name=raw["name"], kind=kind, query=raw["query"])


def _signals(raw: Any, where: str) -> tuple[Signal, ...]:
    signals = tuple(_signal(s, where) for s in raw)
    names = [s.name for s in signals]
    if len(set(names)) != len(names):
        raise GroundTruthError(f"{where}: signal names must be unique")
    return signals


def _fault(raw: Any) -> Fault:
    if not isinstance(raw, dict):
        raise GroundTruthError(f"fault entry must be an object, got {type(raw).__name__}")
    where = f"fault {raw.get('id')}"
    try:
        if not isinstance(raw["id"], int) or not isinstance(raw["switch"], str):
            raise GroundTruthError(f"{where}: id must be an integer and switch a string")
        if raw["load_profile"] not in LOAD_PROFILES:
            raise GroundTruthError(f"{where}: unknown load profile {raw['load_profile']!r}")
        if not raw["symptom_question"].strip():
            raise GroundTruthError(f"{where}: empty symptom question")
        if not raw["proving_signals"]:
            raise GroundTruthError(f"{where}: no proving signals")
        return Fault(
            id=raw["id"],
            switch=raw["switch"],
            service=_service(raw["service"], where),
            load_profile=raw["load_profile"],
            symptom_question=raw["symptom_question"],
            root_cause=RootCause(
                service=_service(raw["root_cause"]["service"], where),
                cause=raw["root_cause"]["cause"],
            ),
            proving_signals=_signals(raw["proving_signals"], where),
            distractors=_strings(raw["distractors"], where),
        )
    except KeyError as missing:
        raise GroundTruthError(f"{where}: missing key {missing}") from None
    except (AttributeError, TypeError) as wrong:
        raise GroundTruthError(f"{where}: wrong type in entry ({wrong})") from None


def parse_faults(raw: list[dict[str, Any]]) -> list[Fault]:
    faults = [_fault(entry) for entry in raw]
    ids = [f.id for f in faults]
    if len(set(ids)) != len(ids):
        raise GroundTruthError("fault ids must be unique")
    return faults


def load_faults(path: Path = FAULTS_PATH) -> list[Fault]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise GroundTruthError(f"{path.name}: not valid JSON ({error})") from None
    if not isinstance(raw, dict) or not isinstance(raw.get("faults"), list):
        raise GroundTruthError(f'{path.name}: expected an object with a "faults" list')
    return parse_faults(raw["faults"])
