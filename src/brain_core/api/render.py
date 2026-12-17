"""Markdown → HTML for the note page. Pure layer: markdown-it-py only.

Raw HTML in notes is *disabled* — everything is escaped. Wikilinks are a
markdown-it inline rule rather than a regex pre-pass, so links inside code
blocks stay literal and labels can't inject markup.
"""

from __future__ import annotations

import re
from html import escape
from urllib.parse import quote, unquote, urlsplit

from markdown_it import MarkdownIt
from mdit_py_plugins.anchors import anchors_plugin
from mdit_py_plugins.anchors.index import slugify
from mdit_py_plugins.footnote import footnote_plugin
from mdit_py_plugins.tasklists import tasklists_plugin

from ..search.indexer import IMAGE_EXT, Resolver, clean_target, is_attachment, parse

# Same shape as indexer.WIKILINK, but never spans lines.
_WIKILINK = re.compile(r"(!?)\[\[([^\]|#\n]+)(?:#([^\]|\n]*))?(?:\|([^\]\n]*))?\]\]")
_CALLOUT = re.compile(r"<blockquote>\n<p>\[!([A-Za-z-]+)\][-+]?[ \t]*([^\n<]*)")


def note_href(path: str, heading: str | None = None) -> str:
    href = "/note/" + quote(path)
    return href + "#" + slugify(heading) if heading else href


def media_href(path: str) -> str:
    return "/media/" + quote(path)


def obsidian_uri(vault_name: str, path: str) -> str:
    stem = path[:-3] if path.lower().endswith(".md") else path
    return f"obsidian://open?vault={quote(vault_name, safe='')}&file={quote(stem, safe='')}"


def _wikilink_rule(state, silent: bool) -> bool:
    src, pos = state.src, state.pos
    if not (src.startswith("[[", pos) or src.startswith("![[", pos)):
        return False
    m = _WIKILINK.match(src, pos)
    if not m:
        return False
    if not silent:
        token = state.push("wikilink", "", 0)
        token.meta = {
            "embed": m.group(1) == "!",
            "target": clean_target(m.group(2)),
            "heading": (m.group(3) or "").strip() or None,
            "alias": (m.group(4) or "").strip() or None,
        }
    state.pos = m.end()
    return True


def _render_wikilink(self, tokens, idx, options, env) -> str:
    meta = tokens[idx].meta
    resolver: Resolver = env["resolver"]
    target, heading, alias = meta["target"], meta["heading"], meta["alias"]
    label = alias or target.rsplit("/", 1)[-1] + (f" › {heading}" if heading else "")

    if is_attachment(target):
        path = resolver.resolve_media(target, env.get("path"))
        if not path:
            return f'<span class="broken-link" title="Missing attachment">{escape(label)}</span>'
        ext = path.rsplit(".", 1)[-1].lower()
        if meta["embed"] and ext in IMAGE_EXT:
            return f'<img src="{escape(media_href(path))}" alt="{escape(alias or target)}" loading="lazy">'
        return f'<a class="attachment" href="{escape(media_href(path))}">{escape(label)}</a>'

    path = resolver.resolve(target)
    if not path:
        return f'<span class="broken-link" title="No note named “{escape(target)}”">{escape(label)}</span>'
    cls = "wikilink embed" if meta["embed"] else "wikilink"
    prefix = "↪ " if meta["embed"] else ""
    return f'<a class="{cls}" href="{escape(note_href(path, heading))}">{prefix}{escape(label)}</a>'


def _is_relative(url: str) -> bool:
    parts = urlsplit(url)
    return not parts.scheme and not parts.netloc and not url.startswith(("/", "#"))


def _render_image(self, tokens, idx, options, env) -> str:
    token = tokens[idx]
    src = token.attrGet("src") or ""
    if _is_relative(src):
        path = env["resolver"].resolve_media(unquote(src), env.get("path"))
        if path:
            token.attrSet("src", media_href(path))
    token.attrSet("loading", "lazy")
    return self.image(tokens, idx, options, env)


def _render_link_open(self, tokens, idx, options, env) -> str:
    token = tokens[idx]
    href = token.attrGet("href") or ""
    if _is_relative(href):
        target, _, frag = unquote(href).partition("#")
        resolver: Resolver = env["resolver"]
        if target.lower().endswith(".md"):
            path = resolver.resolve(target)
            if path:
                token.attrSet("href", note_href(path, frag or None))
        else:
            path = resolver.resolve_media(target, env.get("path"))
            if path:
                token.attrSet("href", media_href(path))
    elif urlsplit(href).scheme in ("http", "https"):
        token.attrSet("rel", "noopener noreferrer")
        token.attrSet("target", "_blank")
    return self.renderToken(tokens, idx, options, env)


def _build() -> MarkdownIt:
    md = MarkdownIt("commonmark", {"html": False, "linkify": False, "typographer": False})
    md.enable(["table", "strikethrough"])
    md.use(tasklists_plugin)
    md.use(footnote_plugin)
    md.use(anchors_plugin, min_level=1, max_level=6, slug_func=slugify)
    md.inline.ruler.before("link", "wikilink", _wikilink_rule)
    md.add_render_rule("wikilink", _render_wikilink)
    md.add_render_rule("image", _render_image)
    md.add_render_rule("link_open", _render_link_open)
    return md


_MD = _build()


def _callouts(html: str) -> str:
    """`> [!note] Title` → a styled blockquote instead of a literal `[!note]`."""
    def sub(m: re.Match) -> str:
        kind = m.group(1).lower()
        title = m.group(2).strip() or kind.capitalize()
        return (f'<blockquote class="callout callout-{escape(kind)}">\n'
                f'<p><strong class="callout-title">{title}</strong><br>')
    return _CALLOUT.sub(sub, html)


def render_markdown(body: str, resolver: Resolver, path: str | None = None) -> str:
    return _callouts(_MD.render(body, {"resolver": resolver, "path": path}))


def render_note(text: str, resolver: Resolver, path: str | None = None) -> tuple[dict, str]:
    """Raw note text → (frontmatter dict, body HTML)."""
    meta, body = parse(text)
    return meta, render_markdown(body, resolver, path)
