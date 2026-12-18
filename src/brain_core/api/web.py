"""Routes: HTML (Jinja2 + HTMX) and JSON, behind one auth layer."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
import time
import re
from html import escape
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from fastapi import APIRouter, Depends, FastAPI, Form, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .. import conflicts, health, resurface
from ..jobs import digest
from ..search import db, query as search, todos
from ..state import State
from . import auth, render, vault
from ..config import Config
from .. import ask as rag
from ..llm import LLMUnavailable, get_llm
from ..search.indexer import Indexer, note_title
from ..search.watcher import Watcher

log = logging.getLogger(__name__)

HERE = Path(__file__).parent


class AuthRequired(Exception):
    pass


# ---------------------------------------------------------------------------
# Request helpers
# ---------------------------------------------------------------------------

def is_htmx(request: Request) -> bool:
    # A history-restore request wants the full page, not a partial.
    return (request.headers.get("hx-request") == "true"
            and request.headers.get("hx-history-restore-request") != "true")


def wants_json(request: Request) -> bool:
    if is_htmx(request):
        return False
    accept = request.headers.get("accept", "")
    if "application/json" in accept and "text/html" not in accept:
        return True
    return request.headers.get("authorization", "").lower().startswith("bearer ")


def safe_next(value: str | None) -> str:
    """Only same-site relative redirects after login — no open redirect."""
    if not value or not value.startswith("/") or value.startswith(("//", "/\\")):
        return "/"
    return value


def _fmt_time(ts: float | None) -> str:
    if not ts:
        return ""
    return datetime.fromtimestamp(ts).astimezone().strftime("%Y-%m-%d %H:%M")


def _db_bytes(db_path: Path) -> int:
    total = 0
    for suffix in ("", "-wal", "-shm"):
        p = db_path.with_name(db_path.name + suffix)
        if p.exists():
            total += p.stat().st_size
    return total


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

def create_app(cfg: Config, indexer: Indexer | None = None,
               watcher: Watcher | None = None, llm=None,
               monitor: health.Monitor | None = None) -> FastAPI:
    """Build the app. It only ever reads brain.db; writing is the indexer's job."""
    indexer = indexer or Indexer(vault=cfg.vault, db_path=cfg.db, exclude=cfg.exclude)
    monitor = monitor or health.Monitor(cfg, State(cfg.state_path))
    sessions = auth.Sessions(cfg.secret_key, cfg.session_days)
    limiter = auth.RateLimiter(cfg.login_attempts_per_minute, 60)
    templates = Jinja2Templates(directory=str(HERE / "templates"))
    templates.env.globals.update(
        note_href=render.note_href,
        obsidian_uri=lambda path: render.obsidian_uri(cfg.vault_name, path),
    )
    templates.env.filters["fmt_time"] = _fmt_time

    app = FastAPI(title="brain-core", docs_url=None, redoc_url=None,
                  openapi_url=None)
    app.state.cfg, app.state.indexer = cfg, indexer
    app.mount("/static", StaticFiles(directory=str(HERE / "static")), name="static")

    def page(request: Request, name: str, status_code: int = 200, **ctx) -> HTMLResponse:
        return templates.TemplateResponse(request, name, ctx, status_code=status_code)

    def get_con():
        con = db.connect(cfg.db, readonly=True)
        try:
            yield con
        finally:
            con.close()

    def require_auth(request: Request) -> None:
        if auth.bearer_ok(request.headers.get("authorization"), cfg.api_token):
            return
        if sessions.valid(request.cookies.get(auth.COOKIE)):
            return
        raise AuthRequired()

    # -- middleware & error mapping ----------------------------------------

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        h = response.headers
        h.setdefault("X-Content-Type-Options", "nosniff")
        h.setdefault("X-Frame-Options", "DENY")
        h.setdefault("Referrer-Policy", "no-referrer")     # note paths stay off other sites' logs
        h.setdefault("Content-Security-Policy",
                     "default-src 'self'; img-src 'self' data:; style-src 'self'; "
                     "script-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        if not request.url.path.startswith("/static/"):
            h.setdefault("Cache-Control", "no-store")
        return response

    @app.exception_handler(AuthRequired)
    async def on_auth_required(request: Request, _: AuthRequired):
        if is_htmx(request):
            return Response(status_code=401, headers={"HX-Redirect": "/login"})
        if wants_json(request) or request.method not in ("GET", "HEAD"):
            return JSONResponse({"detail": "Not authenticated"}, status_code=401,
                                headers={"WWW-Authenticate": "Bearer"})
        nxt = request.url.path + (f"?{request.url.query}" if request.url.query else "")
        return RedirectResponse(f"/login?next={quote(nxt)}", status_code=303)

    def _error(request: Request, status: int, detail: str):
        if wants_json(request):
            return JSONResponse({"detail": detail}, status_code=status)
        if is_htmx(request):
            return HTMLResponse(f'<p class="error">{escape(detail)}</p>', status_code=status)
        return page(request, "error.html", status_code=status, status=status, detail=detail)

    @app.exception_handler(vault.InvalidPath)
    async def on_invalid_path(request: Request, exc: vault.InvalidPath):
        return _error(request, 400, "Invalid path")

    @app.exception_handler(vault.NotFound)
    async def on_not_found(request: Request, exc: vault.NotFound):
        return _error(request, 404, "Not found")

    @app.exception_handler(vault.Conflict)
    async def on_conflict(request: Request, exc: vault.Conflict):
        return _error(request, 409, str(exc))

    # -- public routes -----------------------------------------------------

    @app.get("/healthz")
    def healthz(con=Depends(get_con)):
        last = indexer.last
        # `status` is about this process (the bot's watchdog reads it); `healthy` also covers
        # backups and the index, which have their own alerts.
        checks = {c.name: {"bad": c.bad, "text": c.text} for c in monitor.checks(cached_only=True)}
        return {
            "ok": True,
            "status": "degraded" if checks["scheduler"]["bad"] else "ok",
            "healthy": not any(c["bad"] for c in checks.values()),
            "checks": checks,
            "conflicts": conflicts.count(cfg.vault),
            **search.stats(con),
            **search.vector_stats(con),
            "last_event": watcher.last_event if watcher else None,
            "pending_events": watcher.pending_events if watcher else 0,
            "last_index": db.get_meta(con, "last_index"),
            "last_scan": jsonable_encoder(last) if last else None,
            "db_bytes": _db_bytes(cfg.db),
        }

    @app.get("/login", response_class=HTMLResponse)
    def login_form(request: Request, next: str = "/"):
        return page(request, "login.html", next=safe_next(next), error=None)

    @app.post("/login")
    def login(request: Request, password: str = Form(""), next: str = Form("/")):
        ip = request.client.host if request.client else "unknown"
        if not limiter.allow(ip):
            retry = limiter.retry_after(ip)
            log.warning("Login rate limit hit for %s", ip)
            resp = page(request, "login.html", status_code=429, next=safe_next(next),
                        error=f"Too many attempts. Try again in {retry}s.")
            resp.headers["Retry-After"] = str(retry)
            return resp
        if not auth.verify_password(cfg.password_hash, password):
            log.warning("Failed login from %s", ip)
            return page(request, "login.html", status_code=401, next=safe_next(next),
                        error="Wrong password.")
        resp = RedirectResponse(safe_next(next), status_code=303)
        resp.set_cookie(auth.COOKIE, sessions.issue(), max_age=sessions.max_age,
                        httponly=True, secure=cfg.cookie_secure, samesite="lax", path="/")
        return resp

    @app.post("/logout")
    def logout():
        resp = RedirectResponse("/login", status_code=303)
        resp.delete_cookie(auth.COOKIE, path="/", httponly=True, secure=cfg.cookie_secure,
                           samesite="lax")
        return resp

    # -- protected routes --------------------------------------------------

    r = APIRouter(dependencies=[Depends(require_auth)])

    @r.get("/")
    def home(request: Request, con=Depends(get_con)):
        count, _ = search.inbox(con, cfg.inbox_dir, cfg.inbox_tag, limit=0)
        return page(request, "index.html", q="", results=None, live=True,
                    recent=search.recent(con, 12), inbox_count=count,
                    stats=search.stats(con), daily=_daily_rel(),
                    conflicts=conflicts.count(cfg.vault))

    @r.get("/search")
    def do_search(request: Request, q: str = "", limit: int = Query(30, ge=1, le=200),
                  mode: Literal["hybrid", "kw", "vec"] = "hybrid", con=Depends(get_con)):
        q = q.strip()[:500]
        results = search.hybrid(con, q, indexer.embedder, limit, mode) if q else []
        if wants_json(request):
            return {"query": q, "count": len(results), "results": _with_urls(results)}
        if is_htmx(request):
            return page(request, "_results.html", q=q, results=results)
        return page(request, "search.html", q=q, results=results, live=True)

    @r.get("/ask", response_class=HTMLResponse)
    def ask_page(request: Request):
        return page(request, "ask.html")

    @r.post("/ask")
    def ask(request: Request, question: str = Form(""), con=Depends(get_con)):
        question = question.strip()[:rag.MAX_QUESTION]
        if not question:
            return _error(request, 400, "Empty question")
        try:
            model = llm or get_llm(cfg.llm_ask, cfg)
            result = rag.ask(con, model, question, indexer.embedder, chunks=cfg.ask_chunks,
                             context_tokens=cfg.context_tokens, max_tokens=cfg.ask_max_tokens)
        except (LLMUnavailable, NotImplementedError, SystemExit) as e:
            # SystemExit: the Hailo backend reports a missing runtime or .hef that way.
            log.warning("/ask failed: %s", e)
            return _error(request, 503, f"The model is not available: {e}")
        sources = _with_urls([{**s} for s in result.as_dict()["sources"]])
        if wants_json(request):
            return {**result.as_dict(), "sources": sources}
        return page(request, "_answer.html", result=result, sources=sources,
                    answer_html=_link_citations(result.answer, sources))

    def _link_citations(text: str, sources: list[dict]) -> str:
        urls = {s["n"]: s["url"] for s in sources}

        def link(match: re.Match) -> str:
            parts = [f'<a href="{escape(urls[n])}">{n}</a>' if n in urls else str(n)
                     for n in (int(x) for x in match.group(1).split(","))]
            return "[" + ", ".join(parts) + "]"

        return rag.CITATION.sub(link, escape(text))

    @r.get("/inbox")
    def inbox(request: Request, limit: int = Query(50, ge=1, le=500), con=Depends(get_con)):
        count, notes = search.inbox(con, cfg.inbox_dir, cfg.inbox_tag, limit)
        if wants_json(request):
            return {"count": count, "notes": _with_urls(notes)}
        return page(request, "inbox.html", count=count, notes=notes)

    def _with_urls(notes: list[dict]) -> list[dict]:
        for n in notes:
            n["url"] = render.note_href(n["path"])
            n["obsidian"] = render.obsidian_uri(cfg.vault_name, n["path"])
            n["open_url"] = "/open/" + quote(n["path"])
        return notes

    def _listing(request: Request, heading: str, notes: list[dict], empty: str):
        if wants_json(request):
            return {"count": len(notes), "notes": _with_urls(notes)}
        return page(request, "notes.html", heading=heading, notes=notes, empty=empty)

    @r.get("/related/{path:path}")
    def related(request: Request, path: str, limit: int = Query(5, ge=1, le=50),
                con=Depends(get_con)):
        rel = vault.rel_of(cfg.vault, vault.safe_path(cfg.vault, path))
        if not con.execute("SELECT 1 FROM notes WHERE path=?", (rel,)).fetchone():
            raise vault.NotFound("Not indexed yet")
        notes = search.related(con, rel, indexer.embedder, limit)
        return _listing(request, f"Related to {rel}", notes, "No unlinked neighbours.")

    @r.get("/orphans")
    def orphans(request: Request, con=Depends(get_con)):
        return _listing(request, "Orphans", search.orphans(con, cfg.daily_dir), "No orphans.")

    @r.get("/broken")
    def broken(request: Request, con=Depends(get_con)):
        links = search.broken_links(con)
        if wants_json(request):
            return {"count": len(links), "links": links}
        return page(request, "broken.html", links=links)

    @r.get("/note/{path:path}")
    def note(request: Request, path: str, edit: bool = False, con=Depends(get_con)):
        full = vault.safe_path(cfg.vault, path)
        rel = vault.rel_of(cfg.vault, full)
        text, content_hash = vault.read_note(full)
        meta, body_html = render.render_note(text, indexer.resolver, rel)
        title = note_title(meta, rel)
        if wants_json(request):
            return jsonable_encoder({
                "path": rel, "title": title, "meta": meta, "content": text,
                "content_hash": content_hash, "backlinks": search.backlinks(con, rel),
                "obsidian": render.obsidian_uri(cfg.vault_name, rel),
            })
        ctx = dict(path=rel, title=title, meta=meta, content_hash=content_hash)
        if edit:
            return page(request, "edit.html", text=text, **ctx)
        return page(request, "note.html", body_html=body_html,
                    backlinks=search.backlinks(con, rel),
                    broken=search.broken_links(con, rel),
                    related=search.related(con, rel, indexer.embedder), **ctx)

    @r.get("/open/{path:path}")
    def open_in_obsidian(path: str):
        """https → obsidian:// hop. Telegram only reliably linkifies http(s) URLs, so the
        bot links here and the phone's browser hands off to the Obsidian app."""
        rel = vault.rel_of(cfg.vault, vault.safe_path(cfg.vault, path))
        return RedirectResponse(render.obsidian_uri(cfg.vault_name, rel), status_code=302)

    @r.patch("/note/{path:path}")
    def save(request: Request, path: str, body: str = Form(...), content_hash: str = Form(...)):
        full = vault.safe_path(cfg.vault, path)
        rel = vault.rel_of(cfg.vault, full)
        try:
            new_hash = vault.save_note(full, body, content_hash)
        except vault.Conflict as e:
            if is_htmx(request):
                return page(request, "_save_status.html", status_code=409, ok=False,
                            message=str(e), path=rel, content_hash=None)
            raise
        log.info("Saved %s", rel)
        _reindex_quietly()
        if is_htmx(request):
            return page(request, "_save_status.html", ok=True, message="Saved.",
                        path=rel, content_hash=new_hash)
        return {"ok": True, "path": rel, "content_hash": new_hash}

    def _daily_rel() -> str:
        now = datetime.now().astimezone()
        return f"{cfg.daily_dir}/{now.strftime(cfg.daily_format)}.md".lstrip("/")

    def _append(request: Request, rel_in: str, text: str, create: bool):
        if create:
            full = vault.safe_new_path(cfg.vault, rel_in)
        else:
            full = vault.safe_path(cfg.vault, rel_in)
        rel = vault.rel_of(cfg.vault, full)
        now = datetime.now().astimezone()
        header = vault.daily_header(now, full.stem) if create else None
        try:
            line = vault.append_line(full, text, now=now, header=header)
        except ValueError:
            return _error(request, 400, "Nothing to append")
        log.info("Appended to %s", rel)
        _reindex_quietly()
        if wants_json(request):
            return {"ok": True, "path": rel, "line": line.rstrip("\n")}
        if is_htmx(request):
            if request.headers.get("hx-target") == "note-body":
                note_text, _ = vault.read_note(full)
                _, body_html = render.render_note(note_text, indexer.resolver, rel)
                return HTMLResponse(body_html)
            return page(request, "_appended.html", path=rel, line=line.rstrip("\n"))
        return RedirectResponse(render.note_href(rel), status_code=303)

    @r.post("/append")
    def append_daily(request: Request, text: str = Form("")):
        return _append(request, _daily_rel(), text, create=True)

    @r.post("/append/{path:path}")
    def append(request: Request, path: str, text: str = Form("")):
        return _append(request, path, text, create=False)

    @r.post("/reindex")
    def reindex(request: Request):
        if watcher:
            watcher.request_reindex()
            if wants_json(request):
                return JSONResponse({"queued": True}, status_code=202)
            if is_htmx(request):
                return HTMLResponse('<span class="ok">Reindex queued.</span>')
            return RedirectResponse("/", status_code=303)
        stats = indexer.scan(verify=True)
        if wants_json(request):
            return jsonable_encoder(stats)
        if is_htmx(request):
            return HTMLResponse(f'<span class="ok">Reindexed {stats.notes} notes '
                                f'in {stats.duration_ms} ms.</span>')
        return RedirectResponse("/", status_code=303)

    # -- Phase 6: ambient ---------------------------------------------------

    @r.get("/digest")
    def show_digest():
        result = digest.build(cfg, monitor, indexer.embedder)
        digest.mark_delivered(monitor, result)
        return {"text": result.text, "buttons": result.buttons}

    @r.get("/yesterday")
    def yesterday(con=Depends(get_con)):
        day = digest.local_now(cfg).date() - timedelta(days=1)
        rows = con.execute("SELECT path, title FROM notes WHERE mtime >= ? AND mtime < ? "
                           "ORDER BY mtime DESC", digest.day_bounds(day, cfg.timezone))
        notes = [dict(row) for row in rows]
        return {"date": day.isoformat(), "count": len(notes), "notes": _with_urls(notes)}

    @r.get("/conflicts")
    def list_conflicts():
        found = []
        # Notes first: plugin and workspace state under .obsidian/ can wait.
        for c in sorted(conflicts.find(cfg.vault), key=lambda c: c.original.startswith(".")):
            try:
                found.append(conflicts.describe(cfg.vault, c))
            except OSError:
                log.warning("Cannot read %s", c.rel)
        return {"count": len(found), "conflicts": _with_urls(found)}

    @r.post("/conflicts/{ident}")
    def resolve_conflict(ident: str, rev: str = Form(...),
                         keep: Literal["current", "conflict"] = Form(...)):
        result = conflicts.resolve(cfg.vault, ident, rev, keep)
        _reindex_quietly()
        return {"ok": True, **result}

    @r.get("/todo")
    def todo(con=Depends(get_con)):
        today = digest.local_now(cfg).date()
        groups = todos.open_by_note(con, today)
        return {**todos.counts(con, today), "notes": _with_urls(groups)}

    @r.post("/todo/{key}/done")
    def done(key: str, con=Depends(get_con)):
        task = todos.find(con, key)
        if task is None:
            raise vault.NotFound("Unknown task")
        if not task["done"]:
            full = vault.safe_path(cfg.vault, task["note_path"])
            vault.tick_task(full, task["line"], task["text"], task["content_hash"])
            log.info("Ticked a task in %s", task["note_path"])
            _reindex_quietly()
        return {"ok": True, "path": task["note_path"], "text": task["text"],
                "already": bool(task["done"])}

    @r.post("/resurface/{ident}")
    def resurface_action(ident: str, action: Literal["opened", "snoozed", "archived"] = Form(...),
                         con=Depends(get_con)):
        path = resurface.act(monitor.state, con, ident, action, time.time())
        if path is None:
            raise vault.NotFound("Unknown note")
        return {"ok": True, "action": action, **_with_urls([{"path": path}])[0]}

    @r.get("/media/{path:path}")
    def media(path: str):
        full = vault.safe_media_path(cfg.vault, path)
        resp = FileResponse(full)
        # A vault SVG must not be able to run script on this origin.
        resp.headers["Content-Security-Policy"] = "default-src 'none'; img-src 'self'; style-src 'unsafe-inline'; sandbox"
        return resp

    def _reindex_quietly() -> None:
        try:
            indexer.scan()                    # keyword results are current at once
            if watcher:
                watcher.wake()                    # vectors follow on the indexer thread
        except Exception:
            log.exception("Reindex after write failed; next scheduled scan will retry")

    app.include_router(r)
    return app

