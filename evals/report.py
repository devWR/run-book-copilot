import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from evals.scoring import SettingKey, SettingResult


def _score(count: int, total: int) -> str:
    if total == 0:
        return "-"
    return f"{count}/{total} {f'{round(100 * count / total)}%':>4}"


def _totals(r: SettingResult) -> dict[str, str]:
    answerable = [c for c in r.cases if c.case.answerable]
    with_heading = [c for c in r.cases if c.heading_hit is not None]
    unanswerable = [c for c in r.cases if not c.case.answerable]
    return {
        "hit@5": _score(r.hits, len(answerable)),
        "heading@5": _score(r.heading_hits, len(with_heading)),
        "correct": _score(r.correct, len(answerable)),
        "refused ok": _score(r.refused_ok, len(unanswerable)),
    }


def format_table(results: list[SettingResult], current: SettingKey, retrieval_only: bool) -> str:
    columns = ["hit@5", "heading@5"] + ([] if retrieval_only else ["correct", "refused ok"])
    rows = [["chunk", "mode", *columns, ""]]
    for r in results:
        totals = _totals(r)
        marks = []
        if r.key == current:
            marks.append("<- current")
        if r.errors:
            marks.append(f"<- errors: {r.errors}")
        rows.append(
            [str(r.key.max_chars), r.key.mode, *(totals[c] for c in columns), " ".join(marks)]
        )
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join(
        "  ".join(cell.ljust(w) for cell, w in zip(row, widths, strict=True)).rstrip()
        for row in rows
    )


def format_details(results: list[SettingResult], retrieval_only: bool) -> str:
    lines: list[str] = []
    for r in results:
        lines.append(f"== {r.key.max_chars} {r.key.mode}")
        by_type: dict[str, list] = defaultdict(list)
        for c in r.cases:
            by_type[c.case.type].append(c)
        for type_, cases in by_type.items():
            if type_ == "unanswerable":
                ok = sum(c.refused_ok is True for c in cases)
                lines.append(f"  {type_}: refused ok {ok}/{len(cases)}")
            else:
                line = f"  {type_}: hit@5 {sum(c.hit for c in cases)}/{len(cases)}"
                if not retrieval_only:
                    line += f", correct {sum(c.correct is True for c in cases)}/{len(cases)}"
                lines.append(line)
        for c in r.cases:
            if c.error is None and c.case.answerable:
                if not c.hit:
                    lines.append(f"  missed {c.case.id}: no expected document in the top 5")
                elif c.heading_hit is False:
                    lines.append(f"  missed {c.case.id}: expected heading not in the top 5")
            if c.error is None and c.correct is False:
                lines.append(f"  failed {c.case.id}: {c.judge_reason or c.refusal_reason}")
            if c.error is None and c.refused_ok is False:
                lines.append(f"  failed {c.case.id}: answered an unanswerable question")
            if c.trap_outranked:
                lines.append(f"  trap outranked in {c.case.id}")
            if c.refusal_reason == "no_valid_citation":
                lines.append(f"  no_valid_citation refusal in {c.case.id}")
            if c.error is not None:
                lines.append(f"  error in {c.case.id}: {c.error}")
    return "\n".join(lines)


def write_output(results: list[SettingResult], directory: Path, now: datetime) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"retrieval-eval-{now:%Y%m%dT%H%M%S}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for r in results:
            for c in r.cases:
                row = {
                    "setting": {"max_chars": r.key.max_chars, "mode": r.key.mode},
                    "case_id": c.case.id,
                    "type": c.case.type,
                    "question": c.case.question,
                    "reference_answer": c.case.reference_answer,
                    "hit": c.hit,
                    "heading_hit": c.heading_hit,
                    "correct": c.correct,
                    "refused_ok": c.refused_ok,
                    "trap_outranked": c.trap_outranked,
                    "retrieved_chunk_ids": list(c.retrieved_chunk_ids),
                    "answer": c.answer,
                    "refusal_reason": c.refusal_reason,
                    "judge_reason": c.judge_reason,
                    "error": c.error,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path
