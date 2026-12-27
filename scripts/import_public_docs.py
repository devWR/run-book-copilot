"""Copy the approved public documents into corpus/docs/public/, pinned and attributed.

Each file is fetched at the latest commit that touched it, cleaned of site-generator markup
that would otherwise end up in chunks, and given front matter with title, source, license,
author and the list of changes (CC BY and Apache-2.0 both ask for that). The run also
rewrites the public table in corpus/MANIFEST.md and corpus/THIRD_PARTY_NOTICES.md.

Run: uv run python -m scripts.import_public_docs
"""

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

OUT_DIR = Path("corpus/docs/public")
MANIFEST = Path("corpus/MANIFEST.md")
NOTICES = Path("corpus/THIRD_PARTY_NOTICES.md")
_MANIFEST_START = "<!-- public-sources:start -->"
_MANIFEST_END = "<!-- public-sources:end -->"
_USER_AGENT = "runbook-copilot-import"

APACHE = "Apache-2.0"
CC_BY = "CC BY 4.0"
_LICENSE_URLS = {
    APACHE: "https://www.apache.org/licenses/LICENSE-2.0",
    CC_BY: "https://creativecommons.org/licenses/by/4.0/",
}


@dataclass(frozen=True)
class Source:
    slug: str
    repo: str
    branch: str
    path: str
    title: str
    license_name: str
    author: str
    truncate_at: str | None = None


SOURCES = [
    Source(
        "pagerduty-during-an-incident",
        "PagerDuty/incident-response-docs",
        "master",
        "docs/during/during_an_incident.md",
        "PagerDuty: During an Incident",
        APACHE,
        "PagerDuty, Inc.",
    ),
    Source(
        "pagerduty-postmortem-process",
        "PagerDuty/incident-response-docs",
        "master",
        "docs/after/post_mortem_process.md",
        "PagerDuty: Post-mortem Process",
        APACHE,
        "PagerDuty, Inc.",
    ),
    Source(
        "k8s-prow-flakiness-postmortem-2019-05-30",
        "kubernetes/test-infra",
        "master",
        "docs/post-mortems/2019-05-30.md",
        "Kubernetes Prow flakiness postmortem (2019-05-30)",
        APACHE,
        "The Kubernetes Authors",
        truncate_at="Appendinx",
    ),
    Source(
        "k8s-boskos-outage-postmortem-2019-03-26",
        "kubernetes/test-infra",
        "master",
        "docs/post-mortems/2019-03-26.md",
        "Kubernetes Boskos outage postmortem (2019-03-26)",
        APACHE,
        "The Kubernetes Authors",
        truncate_at="Apendix",
    ),
    Source(
        "k8s-debug-pods",
        "kubernetes/website",
        "main",
        "content/en/docs/tasks/debug/debug-application/debug-pods.md",
        "Kubernetes: Debug Pods",
        CC_BY,
        "The Kubernetes Authors",
    ),
    Source(
        "k8s-debug-services",
        "kubernetes/website",
        "main",
        "content/en/docs/tasks/debug/debug-application/debug-service.md",
        "Kubernetes: Debug Services",
        CC_BY,
        "The Kubernetes Authors",
    ),
    Source(
        "prometheus-runbook-kube-pod-crash-looping",
        "prometheus-operator/runbooks",
        "main",
        "content/runbooks/kubernetes/KubePodCrashLooping.md",
        "Runbook: KubePodCrashLooping",
        APACHE,
        "The prometheus-operator authors",
    ),
    Source(
        "prometheus-runbook-cpu-throttling-high",
        "prometheus-operator/runbooks",
        "main",
        "content/runbooks/kubernetes/CPUThrottlingHigh.md",
        "Runbook: CPUThrottlingHigh",
        APACHE,
        "The prometheus-operator authors",
    ),
    Source(
        "prometheus-runbook-kube-memory-overcommit",
        "prometheus-operator/runbooks",
        "main",
        "content/runbooks/kubernetes/KubeMemoryOvercommit.md",
        "Runbook: KubeMemoryOvercommit",
        APACHE,
        "The prometheus-operator authors",
    ),
    Source(
        "prometheus-runbook-target-down",
        "prometheus-operator/runbooks",
        "main",
        "content/runbooks/general/TargetDown.md",
        "Runbook: TargetDown",
        APACHE,
        "The prometheus-operator authors",
    ),
    Source(
        "otel-collector-troubleshooting",
        "open-telemetry/opentelemetry.io",
        "main",
        "content/en/docs/collector/troubleshooting.md",
        "OpenTelemetry Collector: Troubleshooting",
        CC_BY,
        "The OpenTelemetry Authors",
    ),
    Source(
        "jaeger-troubleshooting",
        "jaegertracing/documentation",
        "main",
        "content/docs/v2/2.23/operations/troubleshooting.md",
        "Jaeger: Troubleshooting",
        APACHE,
        "The Jaeger Authors",
    ),
    Source(
        "prometheus-alerting-practices",
        "prometheus/docs",
        "main",
        "docs/practices/alerting.md",
        "Prometheus: Alerting",
        APACHE,
        "The Prometheus Authors",
    ),
    Source(
        "prometheus-histograms-and-summaries",
        "prometheus/docs",
        "main",
        "docs/practices/histograms.md",
        "Prometheus: Histograms and summaries",
        APACHE,
        "The Prometheus Authors",
    ),
    Source(
        "prometheus-instrumentation",
        "prometheus/docs",
        "main",
        "docs/practices/instrumentation.md",
        "Prometheus: Instrumentation",
        APACHE,
        "The Prometheus Authors",
    ),
]

_FRONT_MATTER = re.compile(r"\A---[ \t]*\n.*?\n(?:---|\.\.\.)[ \t]*(?:\n|\Z)", re.DOTALL)
_COMMENT = re.compile(r"[ \t]*<!--.*?-->[ \t]*", re.DOTALL)
_TABLE = re.compile(r"[ \t]*<table\b.*?</table>[ \t]*", re.DOTALL | re.IGNORECASE)
_HEADING_SHORTCODE = re.compile(r'\{\{%\s*heading\s+"([^"]+)"\s*%\}\}')
_SHORTCODE = re.compile(r"\{\{[<%].*?[%>]\}\}")
_ANCHOR = re.compile(r"^(#+ .*?)\s*\{#[^}]*\}[ \t]*$", re.MULTILINE)
_ADMONITION = re.compile(r'^!!!\s+(\w+)(?:\s+"([^"]*)")?\s*$')
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_HEADING_NAMES = {"whatsnext": "What's next", "prerequisites": "Before you begin"}


def _unwrap_admonitions(text: str) -> str:
    out: list[str] = []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        match = _ADMONITION.match(lines[i])
        if not match:
            out.append(lines[i])
            i += 1
            continue
        kind, title = match.group(1).capitalize(), match.group(2)
        out.append(f"**{kind}: {title}**" if title else f"**{kind}**")
        out.append("")
        i += 1
        while i < len(lines) and (lines[i].startswith("    ") or not lines[i].strip()):
            out.append(lines[i][4:])
            i += 1
    return "\n".join(out)


def normalise_markdown(text: str) -> str:
    text = _COMMENT.sub("", text)
    text = _TABLE.sub("", text)
    text = _HEADING_SHORTCODE.sub(lambda m: _HEADING_NAMES.get(m.group(1), m.group(1)), text)
    text = _SHORTCODE.sub("", text)
    text = _ANCHOR.sub(r"\1", text)
    text = _unwrap_admonitions(text)
    text = _EMAIL.sub("[email removed]", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def truncate_at_heading(text: str, heading: str) -> str:
    match = re.search(rf"^#+\s+{re.escape(heading)}\s*$", text, re.MULTILINE)
    return text[: match.start()].rstrip() if match else text


def build_document(
    title: str, source_url: str, license_name: str, author: str, changes: list[str], body: str
) -> str:
    def q(value: str) -> str:
        return json.dumps(value, ensure_ascii=False)

    front = [
        f"title: {q(title)}",
        f"source: {q(source_url)}",
        f"license: {q(license_name)}",
        f"author: {q(author)}",
        f"changes: {q('; '.join(changes))}",
    ]
    return "---\n" + "\n".join(front) + "\n---\n\n" + body.strip() + "\n"


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read()


def _notice(repo: str, sha: str) -> str | None:
    # Apache-2.0 section 4(d): a NOTICE file shipped by the project must travel with copies.
    try:
        return _get(f"https://raw.githubusercontent.com/{repo}/{sha}/NOTICE").decode("utf-8")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def _pinned_sha(source: Source) -> str:
    query = urllib.parse.urlencode({"path": source.path, "sha": source.branch, "per_page": 1})
    commits = json.loads(_get(f"https://api.github.com/repos/{source.repo}/commits?{query}"))
    return commits[0]["sha"]


def _import(source: Source) -> tuple[str, str]:
    sha = _pinned_sha(source)
    raw = _get(f"https://raw.githubusercontent.com/{source.repo}/{sha}/{source.path}")
    text = raw.decode("utf-8")
    changes = []
    if _FRONT_MATTER.match(text):
        text = _FRONT_MATTER.sub("", text, count=1)
        changes.append("original front matter replaced by this attribution")
    if source.truncate_at:
        text = truncate_at_heading(text, source.truncate_at)
        changes.append(f"sections from '{source.truncate_at}' to the end removed (chat log)")
    cleaned = normalise_markdown(text)
    if cleaned != text.strip():
        changes.append("site markup removed (comments, shortcodes, admonitions, tables, anchors)")
    url = f"https://github.com/{source.repo}/blob/{sha}/{source.path}"
    doc = build_document(source.title, url, source.license_name, source.author, changes, cleaned)
    (OUT_DIR / f"{source.slug}.md").write_text(doc, encoding="utf-8")
    return sha, url


def _replace_between(text: str, start: str, end: str, block: str) -> str:
    head, _, rest = text.partition(start)
    _, _, tail = rest.partition(end)
    return f"{head}{start}\n{block}\n{end}{tail}"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = ["| File | Title | Source (pinned) | License | Author |", "|---|---|---|---|---|"]
    repos: dict[str, tuple[str, str, list[str]]] = {}
    repo_sha: dict[str, str] = {}
    for source in SOURCES:
        sha, url = _import(source)
        rows.append(
            f"| `public/{source.slug}.md` | {source.title} | [{source.repo}@{sha[:7]}]({url}) "
            f"| {source.license_name} | {source.author} |"
        )
        repo_sha.setdefault(source.repo, sha)
        repos.setdefault(source.repo, (source.license_name, source.author, []))[2].append(
            f"public/{source.slug}.md"
        )
        print(f"imported {source.slug} @ {sha[:7]}")

    manifest = MANIFEST.read_text(encoding="utf-8")
    if _MANIFEST_START not in manifest:
        raise SystemExit(f"{MANIFEST} has no {_MANIFEST_START} marker")
    MANIFEST.write_text(
        _replace_between(manifest, _MANIFEST_START, _MANIFEST_END, "\n".join(rows)),
        encoding="utf-8",
    )

    notices = [
        "# Third-party notices",
        "",
        "The documents in `corpus/docs/public/` are copied from these open-source projects.",
        "Each file's front matter names its pinned source, license, author and the changes made.",
        "",
    ]
    for repo, (license_name, author, files) in repos.items():
        notices += [
            f"## {repo}",
            "",
            f"- Copyright: {author}",
            f"- License: {license_name} ({_LICENSE_URLS[license_name]})",
            f"- Repository (license file at its root): https://github.com/{repo}",
            f"- Files: {', '.join(f'`{f}`' for f in files)}",
            "",
        ]
        notice = _notice(repo, repo_sha[repo])
        if notice:
            notices += [f"NOTICE file of {repo}:", "", "```text", notice.strip(), "```", ""]
    notices += [
        "## License texts",
        "",
        f"- Apache License 2.0: {_LICENSE_URLS[APACHE]}",
        f"- Creative Commons Attribution 4.0 International: {_LICENSE_URLS[CC_BY]}",
        "",
    ]
    NOTICES.write_text("\n".join(notices), encoding="utf-8")


if __name__ == "__main__":
    main()
