from scripts.import_public_docs import build_document, normalise_markdown, truncate_at_heading


def test_html_comments_removed():
    assert normalise_markdown("Text <!-- overview -->\n\n<!--\nmulti\n-->\nMore") == "Text\n\nMore"


def test_hugo_heading_shortcodes_become_plain_headings():
    assert normalise_markdown('## {{% heading "whatsnext" %}}\n\nRead on.') == (
        "## What's next\n\nRead on."
    )


def test_note_shortcode_tags_removed_but_text_kept():
    assert normalise_markdown("{{< note >}}\nBe careful.\n{{< /note >}}") == "Be careful."


def test_go_template_in_code_is_kept():
    md = (
        "```shell\nkubectl get pods -o go-template='{{range .items}}{{.metadata.name}}{{end}}'\n```"
    )
    assert normalise_markdown(md) == md


def test_heading_anchors_removed():
    assert normalise_markdown("## Does the Service exist? {#does-it-exist}") == (
        "## Does the Service exist?"
    )


def test_mkdocs_admonition_unwrapped():
    md = '!!! warning "Security Incident?"\n    Follow the security process.\n\n## Next'
    assert normalise_markdown(md) == (
        "**Warning: Security Incident?**\n\nFollow the security process.\n\n## Next"
    )


def test_html_tables_removed():
    md = 'Before\n\n<table class="x">\n  <tr><td>a</td></tr>\n</table>\n\nAfter'
    assert normalise_markdown(md) == "Before\n\nAfter"


def test_emails_redacted():
    assert normalise_markdown("Ask jane.doe@example.org now") == "Ask [email removed] now"


def test_truncate_at_heading_drops_that_section_and_everything_after():
    md = "# P\n\nBody.\n\n## Appendinx\n\nchat log\n\n## More\n\nx"
    assert truncate_at_heading(md, "Appendinx") == "# P\n\nBody."


def test_build_document_writes_attribution_front_matter():
    doc = build_document(
        title="Debug Services",
        source_url="https://github.com/o/r/blob/abc123/p.md",
        license_name="CC BY 4.0",
        author="The Kubernetes Authors",
        changes=["front matter replaced", "Hugo shortcodes removed"],
        body="## Intro\n\nText.",
    )
    assert doc.startswith('---\ntitle: "Debug Services"\n')
    assert 'source: "https://github.com/o/r/blob/abc123/p.md"' in doc
    assert 'license: "CC BY 4.0"' in doc and 'author: "The Kubernetes Authors"' in doc
    assert 'changes: "front matter replaced; Hugo shortcodes removed"' in doc
    assert doc.endswith("---\n\n## Intro\n\nText.\n")
