from brain_core.search.indexer import Resolver
from brain_core.api.render import obsidian_uri, render_markdown, render_note

R = Resolver(["Notes/Target.md", "Other.md"], ["att/pic.png", "att/doc.pdf"])


def test_wikilinks_become_internal_links():
    html = render_markdown("See [[Target]] and [[Other|the other one]].", R)
    assert '<a class="wikilink" href="/note/Notes/Target.md">Target</a>' in html
    assert '<a class="wikilink" href="/note/Other.md">the other one</a>' in html


def test_heading_link_gets_anchor():
    html = render_markdown("[[Target#Some Heading]]", R)
    assert 'href="/note/Notes/Target.md#some-heading"' in html
    assert "Target › Some Heading" in html


def test_broken_links_are_marked():
    html = render_markdown("[[Nowhere]]", R)
    assert '<span class="broken-link"' in html and "Nowhere" in html
    assert "<a " not in html


def test_image_embeds_and_attachments():
    html = render_markdown("![[pic.png]] and ![[doc.pdf]] and ![[Target]]", R)
    assert '<img src="/media/att/pic.png"' in html
    assert '<a class="attachment" href="/media/att/doc.pdf">doc.pdf</a>' in html
    assert '<a class="wikilink embed" href="/note/Notes/Target.md">↪ Target</a>' in html


def test_wikilinks_in_code_stay_literal():
    html = render_markdown("`[[Target]]`\n\n```\n[[Other]]\n```\n", R)
    assert "/note/" not in html
    assert "[[Target]]" in html and "[[Other]]" in html


def test_raw_html_and_label_injection_are_escaped():
    html = render_markdown('<script>alert(1)</script>\n\n[[Target|<img src=x onerror=alert(1)>]]', R)
    assert "<script>" not in html
    assert "<img src=x" not in html
    assert "&lt;img src=x onerror=alert(1)&gt;" in html


def test_javascript_links_are_dropped():
    html = render_markdown("[click](javascript:alert(1))", R)
    assert "href=\"javascript" not in html and "<a " not in html   # left as inert text


def test_relative_markdown_links_and_images_are_rewritten():
    html = render_markdown("[t](Notes/Target.md) ![p](att/pic.png) [ext](https://example.com)", R)
    assert 'href="/note/Notes/Target.md"' in html
    assert 'src="/media/att/pic.png"' in html
    assert 'rel="noopener noreferrer"' in html


def test_callouts_and_tasks():
    html = render_markdown("> [!warning] Careful\n> body text\n\n- [ ] todo\n- [x] done\n", R)
    assert 'class="callout callout-warning"' in html and "Careful" in html
    assert "[!warning]" not in html
    assert 'type="checkbox"' in html


def test_render_note_strips_frontmatter():
    meta, html = render_note("---\ntitle: T\n---\n# Heading\n", R)
    assert meta == {"title": "T"}
    assert "title: T" not in html and "<h1" in html


def test_obsidian_uri():
    assert obsidian_uri("SecondBrain", "01-Projects/A B.md") == \
        "obsidian://open?vault=SecondBrain&file=01-Projects%2FA%20B"
