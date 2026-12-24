"""`seaglass/mcp_server.py` — PLAN.md §6 Phase 6: the MCP server that
lets Grogu (or any MCP client) search iMessage history through seaglass.

**Deviation from PLAN.md's Phase 6 design, recorded here and in
ADDENDUM.md §16**: PLAN.md specifies a daemon + thin-shim architecture
(a long-lived `imsearchd` holding warm models behind a Unix socket, with
a tiny per-session shim process). Per the user's explicit decision, we
are deferring that: this module *is* the whole server, single-process,
started directly by the MCP client (ghcp) over stdio. It still gets a
meaningful share of the daemon's benefit for free, because an MCP
server process is itself long-lived for the duration of a client
session -- models are loaded lazily on first use and then held warm in
module-level globals for every subsequent tool call within that
session. What it does *not* get: sharing those warm models *across*
concurrent ghcp sessions (each spawns its own server process, each pays
its own model-load latency once), and the daemon's serialised-GPU-work
guarantee under concurrent load. Both are exactly the "how much does
this actually cost" measurements the user asked to defer rather than
build for up front; if real per-session cold-start latency turns out to
be a problem once the corpus is at full size, revisit the daemon design
then.

⚠️ Never write to stdout outside of the MCP transport itself -- stdio
*is* the protocol stream here (PLAN.md's own warning, and still true
even without a separate shim). All logging in this module goes to
stderr.

Tools:

- `recent_messages(...)` -- live message pages with optional literal search, no semantic resources.
- `search_messages(query, max_sessions=8, redact=False)` -- the main
  tool: full pre-filter -> RRF -> rerank -> aggregate -> expand ->
  hydrate -> format pipeline.
- `get_conversation(chat_id, around_ts=None, limit=50)` -- drill-down
  into a specific conversation the model has already seen cited, for
  when it wants more surrounding context than the citation gave it.
- `index_status()` -- chunk/vector counts and index paths, so the
  calling model (or a human debugging a session) can tell whether the
  index is stale or missing before trusting a search result.
- `sync_index(wait=False)` -- explicitly ask the running app to sync.

Configuration is by environment variable (there being no daemon config
file / launchd plist yet, per the above deviation):

- `SEAGLASS_MCP_MODE=messages-only` -- require an explicit live database
  and disable Contacts, indexed search, desktop delegation and sync.
- `SEAGLASS_CHAT_DB_SOURCE` -- live Apple database for recent/conversation reads;
  otherwise app config's chat_db_source, then ~/Library/Messages/chat.db.
- `SEAGLASS_INDEX_DB` (semantic searches only) -- path to a built `index.db`.
- `SEAGLASS_CHAT_DB` (optional) -- path to a `chat.db` snapshot for
  hydration and people-filtering; if unset, `search_messages` still
  works but returns un-hydrated chunk previews instead of real messages,
  without affecting live recent/conversation reads.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Optional
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from mcp.server import MCPServer
from mcp.server.context import CallNext, HandlerResult, ServerRequestContext
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import JSONRPCResponse
from pydantic import Field

from seaglass.imessage.conversation import fetch_attachment_kinds, fetch_conversation, resolve_sender
from seaglass.imessage.source import (
    SchemaDriftError,
    apple_to_unix,
    connect_readonly,
    count_messages_newer_than,
    newest_message_ts,
    read_recent_messages,
)

if TYPE_CHECKING:
    from seaglass.imessage.contacts import ContactIndex
    from seaglass.index.embed import EmbeddingModel
    from seaglass.search.rerank import CrossEncoderReranker

_mode = os.environ.get("SEAGLASS_MCP_MODE")
if _mode not in (None, "messages-only"):
    raise RuntimeError("SEAGLASS_MCP_MODE must be unset or 'messages-only'.")
_messages_only = _mode == "messages-only"
_search_disabled = "Search is unavailable in messages-only mode. Use recent_messages or get_conversation."

# Leave room below the helper's 64 KiB frame limit for re-encoding and wrapping
# the result at loopback, and keep the text copy below the broker's 32 KiB limit.
_PILOT_REPLY_BYTES = 24 * 1024


async def _bound_pilot_reply(ctx: ServerRequestContext[Any, Any], call_next: CallNext) -> HandlerResult:
    result = await call_next(ctx)
    if ctx.method != "tools/call" or ctx.params is None or ctx.request_id is None:
        return result
    tool = ctx.params.get("name")
    if tool not in ("recent_messages", "get_conversation"):
        return result
    if not isinstance(result, dict):
        raise RuntimeError("Expected a serialized Messages-only tool result.")

    # Match stdio's serialization of the wire-ready result, including any
    # structured copy as well as the response envelope and newline.
    response = JSONRPCResponse(jsonrpc="2.0", id=ctx.request_id, result=result)
    if len(response.model_dump_json(by_alias=True, exclude_unset=True).encode("utf-8")) + 1 <= _PILOT_REPLY_BYTES:
        return result

    guidance = (
        "Use a smaller limit, a narrower time range, or include_text=false."
        if tool == "recent_messages" else
        "Use a smaller limit or choose a different around_ts."
    )
    return {
        **{key: value for key, value in result.items() if key != "structuredContent"},
        "isError": True,
        "content": [{"type": "text", "text": f"Messages-only reply is too large. {guidance}"}],
    }


server = MCPServer(
    name="seaglass",
    version="0.1.0",
    middleware=[_bound_pilot_reply] if _messages_only else None,
    instructions=(
        "Use recent_messages or get_conversation to read live chat.db. "
        "Search and sync are unavailable in messages-only mode."
        if _messages_only else
        "Use recent_messages for current/recent messages directly from live chat.db, "
        "without indexing or loading models; include_text=false checks freshness. "
        "Use search_messages to search the user's iMessage history by topic/content. Good for: "
        "\"what did we say about X\", \"find the message where Y\", topical "
        "recall over past conversations. Bad at: exhaustive enumeration "
        "(\"list every time we talked about X\") or counting -- this is a "
        "semantic + keyword retriever over the top handful of matches, not "
        "a full-corpus scan. `person` in search_messages matches chat "
        "*participants* (who was in the conversation), not people merely "
        "mentioned in the text."
    ),
)

# Lazily-initialized, process-lifetime-warm globals. See module docstring:
# this is the "get some of the daemon's benefit for free" mechanism -- an
# MCP server process persists for a whole client session, so paying the
# MLX model-load cost once here (not once per tool call) already avoids
# the worst of the "seconds of cold start on every call" failure mode,
# even without a separate always-on daemon process.
_index_con: Optional[sqlite3.Connection] = None
_chat_con: Optional[sqlite3.Connection] = None
_embedding_model: Optional[EmbeddingModel] = None
_reranker: Optional[CrossEncoderReranker] = None
_contact_index: Optional[ContactIndex] = None
_contact_index_attempted = False
_engine = None  # seaglass.app.engine.SearchEngine, built lazily

# The MCP SDK dispatches sync tool functions via a thread pool (not one
# fixed thread per session), so any lazy-init global here can race:
# concurrent tool calls could each see `_embedding_model is None` and each
# load a full MLX model, and SQLite connections opened with the default
# check_same_thread=True raise ProgrammingError when used from a
# different pool thread than the one that opened them. This lock
# serializes lazy-init AND the underlying model calls (MLX itself has no
# cross-thread safety guarantee, unlike SQLite which is safe per
# connection once check_same_thread=False is set).
_init_lock = threading.Lock()


def _log(msg: str) -> None:
    # Never print() here -- stdout is the MCP transport (see module docstring).
    print(f"[seaglass-mcp] {msg}", file=sys.stderr, flush=True)


def _resolve_path(env_var: str, from_config) -> Optional[str]:
    """The env var if set, else whatever the desktop app is configured to use.

    Pinning absolute paths in the MCP config is how this drifts: an index
    built for a one-off experiment gets wired in, the app later builds its
    real index somewhere else, and every Grogu search silently falls back
    to a substring scan because the configured path no longer exists.
    Sharing the app's own config resolution means Grogu and the app can't
    disagree about which index is current.
    """
    value = os.environ.get(env_var)
    if value:
        return value
    try:
        from seaglass.app.config import load_config

        value = from_config(load_config())
    except Exception:  # noqa: BLE001 - the env var is still the contract
        return None
    return value if value and Path(value).exists() else None


def _get_index_con() -> sqlite3.Connection:
    from seaglass.index.build import open_index_db

    global _index_con
    if _index_con is None:
        with _init_lock:
            if _index_con is None:
                index_db = _resolve_path("SEAGLASS_INDEX_DB", lambda c: c.index_db)
                if not index_db:
                    raise RuntimeError(
                        "SEAGLASS_INDEX_DB is not set and no index was found at the "
                        "default location -- build one from the Seaglass app, or "
                        "point SEAGLASS_INDEX_DB at a built index.db."
                    )
                index_path = Path(index_db)
                if not index_path.exists():
                    raise RuntimeError(
                        f"SEAGLASS_INDEX_DB={index_db} does not exist -- check the path "
                        "(a typo'd path would otherwise silently create an empty index.db)."
                    )
                _log(f"opening index.db: {index_db}")
                _index_con = open_index_db(index_path, check_same_thread=False, create=False)
    return _index_con


def _get_chat_con() -> Optional[sqlite3.Connection]:
    global _chat_con
    if _chat_con is None:
        with _init_lock:
            if _chat_con is None:
                chat_db = _resolve_path("SEAGLASS_CHAT_DB", lambda c: c.chat_db)
                if not chat_db:
                    return None
                _log(f"opening chat.db snapshot: {chat_db}")
                _chat_con = connect_readonly(Path(chat_db))
    return _chat_con


def _get_embedding_model() -> EmbeddingModel:
    from seaglass.index.embed import EmbeddingModel

    global _embedding_model
    if _embedding_model is None:
        with _init_lock:
            if _embedding_model is None:
                _log("loading embedding model (first call this session -- cold start)")
                t0 = time.time()
                _embedding_model = EmbeddingModel()
                _log(f"embedding model warm in {time.time() - t0:.2f}s")
    return _embedding_model


def _get_reranker() -> CrossEncoderReranker:
    from seaglass.search.rerank import CrossEncoderReranker

    global _reranker
    if _reranker is None:
        with _init_lock:
            if _reranker is None:
                _log("loading reranker (first call this session -- cold start)")
                t0 = time.time()
                _reranker = CrossEncoderReranker()
                _log(f"reranker warm in {time.time() - t0:.2f}s")
    return _reranker


def _get_contact_index() -> Optional[ContactIndex]:
    from seaglass.imessage.contacts import ContactIndex, ContactsUnavailableError

    global _contact_index, _contact_index_attempted
    if not _contact_index_attempted:
        with _init_lock:
            if not _contact_index_attempted:
                _contact_index_attempted = True
                try:
                    _contact_index = ContactIndex.load()
                except ContactsUnavailableError:
                    _log("Contacts unavailable -- names will degrade to raw handles")
    return _contact_index


def _live_source_path() -> Path:
    value = os.environ.get("SEAGLASS_CHAT_DB_SOURCE")
    if _messages_only:
        if not value or not Path(value).is_absolute():
            raise RuntimeError("Messages-only mode requires an absolute SEAGLASS_CHAT_DB_SOURCE path.")
        return Path(value)
    if not value:
        from seaglass.app.config import DEFAULT_CHAT_DB_SOURCE, load_config

        try:
            value = load_config().chat_db_source or DEFAULT_CHAT_DB_SOURCE
        except (OSError, ValueError, TypeError) as error:
            raise RuntimeError(
                "Cannot resolve live chat.db source: fix the Seaglass app config "
                "or set SEAGLASS_CHAT_DB_SOURCE explicitly. No snapshot fallback was used."
            ) from error
    return Path(value).expanduser()


@contextmanager
def _live_chat():
    con = None
    try:
        con = connect_readonly(_live_source_path())
        # Keep metadata and the bounded page on one observed SQLite snapshot,
        # then close it immediately so the next call sees new WAL commits.
        con.execute("BEGIN")
        yield con
    except (OSError, sqlite3.Error, SchemaDriftError) as error:
        if _messages_only:
            raise ToolError(
                "Live chat.db read failed. Make sure that SEAGLASS_CHAT_DB_SOURCE "
                "points to a readable Messages database. No fallback was used."
            ) from error
        raise RuntimeError(
            "Live chat.db read failed. Check SEAGLASS_CHAT_DB_SOURCE and grant "
            "Full Disk Access to the actual MCP/Gateway launcher, then recreate "
            "its MCP process. No snapshot/index fallback was used "
            f"({type(error).__name__}: {error})."
        ) from error
    finally:
        if con is not None:
            con.close()


def _bounded_int(name: str, value: int, minimum: int, maximum: Optional[int] = None) -> None:
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} must be an integer >= {minimum}" + (
            f" and <= {maximum}" if maximum is not None else ""
        ))


def _timestamp(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite Unix seconds")


_Day = Annotated[Optional[str], Field(strict=True, max_length=10)]
_Instant = Annotated[Optional[str], Field(strict=True, max_length=40)]
_ChatId = Annotated[Optional[int], Field(strict=True)]
_Handle = Annotated[Optional[str], Field(strict=True, min_length=1, max_length=256)]


def _window(day, since, until):
    from seaglass.imessage.window import resolve_window

    return resolve_window(day=day, since=since, until=until)


@server.tool()
def recent_messages(
    day: _Day = None,
    since: _Instant = None,
    until: _Instant = None,
    chat_id: _ChatId = None,
    handle: _Handle = None,
    limit: Annotated[int, Field(strict=True, ge=1, le=100)] = 50,
    cursor: Annotated[Optional[str], Field(strict=True, max_length=48)] = None,
    include_text: Annotated[bool, Field(strict=True)] = True,
    query: Annotated[Optional[str], Field(strict=True, min_length=1, max_length=256)] = None,
) -> dict:
    """Use this first for recent messages, a date range, one person or chat, or exact words.

    Reads individual messages from live chat.db, newest first. It does not
    open the search index or load models.
    `day` is today, yesterday or YYYY-MM-DD and covers that local calendar
    day. Otherwise `since` and `until` are ISO 8601 dates or date-times in
    local time unless they carry an offset; `since` is inclusive, `until`
    is exclusive, and a date-only `until` includes that day. Without dates,
    listing reads the last 24 hours and a query searches all history.
    A query ignores case and has no default start date. `handle` keeps
    messages from that contact and your messages to chats that include it.
    Pass the same query, window and filters with `next_cursor` for the next
    page. `search_incomplete: true` means the search ran out of time before
    it could fill the page or finish. `undecodable` counts message bodies
    the search had to skip. `include_text=false` omits text and
    only decodes attributedBody when a query needs it.
    """
    from seaglass.imessage.window import parse_cursor, read_page, resolve_window, search_page, validate_filters

    if type(include_text) is not bool:
        raise ValueError("include_text must be a boolean")
    _bounded_int("limit", limit, 1, 100)
    validate_filters(chat_id, handle)
    if cursor is not None:
        parse_cursor(cursor)
    window = resolve_window(day=day, since=since, until=until, query=query)
    page_status = {}
    with _live_chat() as con:
        newest = newest_message_ts(con)
        if query is None:
            rows, next_cursor = read_page(
                con, window, limit=limit, cursor=cursor, chat_id=chat_id, handle=handle,
                include_text=include_text,
            )
        else:
            page = search_page(
                con, window, limit=limit, cursor=cursor, chat_id=chat_id, handle=handle,
                contains=query, include_text=include_text,
            )
            rows, next_cursor = page.rows, page.next_cursor
            if page.search_incomplete:
                page_status["search_incomplete"] = True
            if page.undecodable:
                page_status["undecodable"] = page.undecodable
    contact_index = None if _messages_only else _get_contact_index()
    messages = []
    for row in rows:
        message = {
            "message_id": row.rowid, "chat_id": row.chat_id, "ts": row.ts,
            "is_from_me": row.is_from_me, "handle": row.handle,
            "sender": resolve_sender(row.is_from_me, row.handle, contact_index),
            "has_attachment": row.has_attachment,
        }
        if include_text:
            message["text"] = row.text
        messages.append(message)
    return {
        "source": "live_chat_db", "newest_source_ts": newest,
        "since": window.since, "until": window.until, "limit": limit,
        "next_cursor": next_cursor, "messages": messages, **page_status,
    }


@server.tool()
def count_messages(
    day: _Day = None,
    since: _Instant = None,
    until: _Instant = None,
    chat_id: _ChatId = None,
    handle: _Handle = None,
) -> dict:
    """Count live iMessages in a window by direction.

    Takes the same window and filters as recent_messages. With `handle`, the
    counts are your messages with that contact: incoming from it and outgoing
    to chats that include it. Reactions and empty system rows are excluded.
    """
    from seaglass.imessage.window import count, validate_filters

    validate_filters(chat_id, handle)
    window = _window(day, since, until)
    with _live_chat() as con:
        totals = count(con, window, chat_id=chat_id, handle=handle)
    result = {"source": "live_chat_db", "since": window.since, "until": window.until, **totals}
    if chat_id is not None:
        result["chat_id"] = chat_id
    if handle is not None:
        contact_index = None if _messages_only else _get_contact_index()
        result["contact"] = {"handle": handle, "name": resolve_sender(False, handle, contact_index)}
    return result


# Separate from _init_lock: this serializes actual MLX inference calls
# (embedding + reranking), since MLX gives no cross-thread safety
# guarantee for concurrent GPU work, unlike SQLite (safe per-connection
# once check_same_thread=False). The MCP SDK dispatches sync tools via a
# thread pool, so two concurrent search_messages calls could otherwise
# both hit the GPU at once.
_pipeline_lock = threading.Lock()


@server.tool(description=_search_disabled if _messages_only else None)
def search_messages(
    query: str,
    max_sessions: int = 8,
    redact: bool = False,
    offset: int = 0,
    day: _Day = None,
    since: _Instant = None,
    until: _Instant = None,
) -> dict:
    """Loads large models into memory for topical search. Use only to find a topic
    by meaning when exact words, a person, or dates are not enough.

    Returns ranked conversation sessions with message_id citations.

    Good for topical recall ("what did we decide about the trip", "find
    where she mentioned the vet appointment"). Not good for exhaustive
    enumeration or counting -- it returns the most relevant handful of
    conversation sessions, reranked for quality, not every match in the
    corpus. Any date range or participant name mentioned in `query` is
    parsed automatically (e.g. "last week", "with Sam") -- `person`
    matches chat participants, not people merely mentioned in message text.

    Recency-only and filters-only requests read live chat.db without the
    app bridge, semantic index, model loading or syncing. Use recent_messages
    instead for explicit message-level bounds and metadata-only checks.

    Pass `offset` to page: a chronological answer ("latest from Sam")
    orders whole days, and one page of them holds fewer messages than a
    caller often wants. `has_more` and `next_offset` in the result say
    whether paging is worth it and where to resume.

    `day`, `since` and `until` bound the search like recent_messages and
    replace any dates parsed from `query`.
    """
    if _messages_only:
        raise ToolError(_search_disabled)
    dates = None
    if day is not None or since is not None or until is not None:
        window = _window(day, since, until)
        # Session searches use inclusive bounds; stop just before `until`.
        dates = {"date_from": window.since_ts, "date_to": window.until_ts - 1e-6}
    with _pipeline_lock:
        return _search_messages_impl(
            query, max_sessions=max_sessions, redact=redact, offset=offset, dates=dates
        )


def _strip_ui_fields(payload: dict) -> dict:
    """Drop fields that only mean something to the desktop UI."""
    for key in ("timings", "parse_source", "request_id", "candidate_count"):
        payload.pop(key, None)
    return payload


def _get_engine():
    """The desktop app's SearchEngine, borrowing this module's connections.

    Ranking used to be reimplemented here -- retrieve, rerank, aggregate --
    which meant every ranking improvement made in the app silently skipped
    Grogu. The recency reservation and the recent-verbatim-match boost both
    landed that way, so the same query answered differently depending on
    which door it came in through, with the MCP answer being the worse of
    the two and nothing saying so.

    The handles are rebound on every call rather than captured once,
    because they are created lazily (and swapped wholesale by tests).
    """
    global _engine
    if _engine is None:
        with _init_lock:
            if _engine is None:
                from seaglass.app.engine import SearchEngine

                _engine = SearchEngine(index_db="", chat_db=None)
    # Staleness must be judged against the *live* chat.db. Without this the
    # engine falls back to the snapshot, which is by definition exactly as
    # stale as the index, so every result claims to be up to date.
    _engine.chat_db_source = str(_live_source_path())
    _engine.index_con = _get_index_con()
    _engine.chat_con = _get_chat_con()
    _engine.embedding_model = _get_embedding_model()
    _engine.reranker = _get_reranker()
    _engine.contact_index = _get_contact_index()
    return _engine


def _running_app_lock() -> Optional[dict]:
    """Connection details for a live desktop app, if one is running."""
    try:
        from seaglass.app.config import LOCK_PATH

        lock = json.loads(Path(LOCK_PATH).read_text())
        os.kill(int(lock["pid"]), 0)  # signal 0: liveness check only
    except Exception:  # noqa: BLE001 - no app, stale lock, or unreadable
        return None
    return lock


def _search_via_running_app(
    query: str, *, max_sessions: int, redact: bool, offset: int = 0, dates: Optional[dict] = None
) -> Optional[dict]:
    """Answer from the already-running desktop app, if there is one.

    The app holds the embedding model, the cross-encoder and a warm SQLite
    cache. Loading a second copy in this process costs about a gigabyte of
    memory and several seconds of cold start to compute an answer that
    already exists a few milliseconds away over loopback -- and it does it
    on the first Grogu search after every reboot, which is precisely when
    someone is waiting.

    Returns None (never raises) if there is no app, it isn't ready yet, or
    it is serving a different index than this process is configured for --
    every one of which means the in-process pipeline should answer instead.
    """
    lock = _running_app_lock()
    if lock is None:
        return None
    base = f"http://127.0.0.1:{lock['port']}"
    headers = {
        "Authorization": f"Bearer {lock['token']}",
        "Host": f"127.0.0.1:{lock['port']}",
        "Content-Type": "application/json",
    }

    def _call(path: str, body: Optional[dict] = None, timeout: float = 5.0):
        request = Request(
            base + path,
            data=None if body is None else json.dumps(body).encode(),
            headers=headers,
            method="GET" if body is None else "POST",
        )
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode())

    try:
        status = _call("/api/status")
        if not status.get("index_ready"):
            return None
        # Answering from a different corpus than the caller configured
        # would be worse than being slow.
        wanted = _resolve_path("SEAGLASS_INDEX_DB", lambda c: c.index_db)
        if wanted and status.get("index_db") and Path(status["index_db"]) != Path(wanted):
            return None
        payload = _call(
            "/api/search",
            {
                "query": query,
                "filters": dates or {},
                "options": {
                    "max_sessions": max_sessions,
                    "redact": redact,
                    "offset": offset,
                },
                "assist": "off",
            },
            timeout=120.0,
        )
    except Exception as error:  # noqa: BLE001 - the local pipeline is the fallback
        _log(f"running app unavailable ({error}); answering in-process")
        return None
    _log("answered from the running Seaglass app")
    return payload


def _search_messages_impl(
    query: str, *, max_sessions: int, redact: bool, offset: int = 0, dates: Optional[dict] = None
) -> dict:
    t0 = time.time()
    from dataclasses import replace

    from seaglass.search.parse import parse_query

    def parse(**kwargs):
        parsed = parse_query(query, **kwargs)
        return replace(parsed, **dates) if dates else parsed

    parsed = parse()
    contact_index = None
    if parsed.semantic.strip():
        contact_index = _get_contact_index()
        if contact_index is not None:
            parsed = parse(contact_index=contact_index)
    if not parsed.semantic.strip():
        contact_index = _get_contact_index()
        return _search_live_recent(
            parsed, max_sessions=max_sessions, redact=redact, offset=offset,
            contact_index=contact_index, t0=t0,
        )

    payload = _search_via_running_app(
        query, max_sessions=max_sessions, redact=redact, offset=offset, dates=dates
    )
    if payload is not None:
        return _strip_ui_fields(payload)

    chat_con = _get_chat_con()

    if chat_con is not None:
        from seaglass.app.engine import SearchOptions
        from seaglass.app.filters import SearchFilters

        payload = _get_engine().search(
            query,
            SearchFilters(**(dates or {})),
            SearchOptions(max_sessions=max_sessions, redact=redact, offset=offset),
        )
        return _strip_ui_fields(payload)

    # No chat.db to hydrate from: fall back to un-hydrated chunk previews
    # rather than failing the tool call outright. This path can't use the
    # engine, which has nothing to show without message bodies.
    import zstandard
    from seaglass.search.rank import aggregate_sessions, expand_sessions, rerank_candidates
    from seaglass.search.retrieve import retrieve

    index_con = _get_index_con()
    contact_index = _get_contact_index()
    parsed = parse(contact_index=contact_index)
    model = _get_embedding_model()
    fused = retrieve(index_con, parsed, model, chat_con=chat_con, fused_top_k=50)

    if not fused:
        return {
            "n_sessions": 0,
            "n_results": 0,
            "confidence": "none",
            "sessions": [],
            "elapsed_s": round(time.time() - t0, 2),
        }

    reranker = _get_reranker()
    ranked = rerank_candidates(index_con, parsed.semantic, fused, reranker)
    sessions = aggregate_sessions(ranked, max_sessions=max_sessions)
    expand_sessions(index_con, sessions)

    if True:
        # No chat.db configured -- degrade to un-hydrated chunk previews
        # rather than failing the tool call outright.
        dctx = zstandard.ZstdDecompressor()
        previews = []
        for session in sessions:
            texts = []
            for chunk_id in session.hit_chunk_ids:
                row = index_con.execute(
                    "SELECT body_semantic FROM chunks WHERE id = ?", (chunk_id,)
                ).fetchone()
                if row is not None:
                    texts.append(dctx.decompress(row[0]).decode("utf-8"))
            previews.append(
                {"chat_id": session.chat_id, "day": session.day, "score": session.score, "preview": texts}
            )
        return {
            "n_sessions": len(previews),
            "n_results": sum(len(p["preview"]) for p in previews),
            "confidence": "unhydrated (no SEAGLASS_CHAT_DB configured)",
            "sessions": previews,
            "elapsed_s": round(time.time() - t0, 2),
        }


def _search_live_recent(parsed, *, max_sessions, redact, offset, contact_index, t0):
    from seaglass.search.chat_filter import resolve_chat_id_filter
    from seaglass.search.format import format_search_result
    from seaglass.search.hydrate import HydratedMessage, sessions_from_messages

    _bounded_int("max_sessions", max_sessions, 1, 100)
    _bounded_int("offset", offset, 0)
    observed_at = time.time()
    since = parsed.date_from if parsed.date_from is not None else 0
    before = parsed.date_to if parsed.date_to is not None else observed_at
    with _live_chat() as con:
        allowed = resolve_chat_id_filter(con, parsed)
        newest = newest_message_ts(con)
        rows, total_sessions = read_recent_messages(
            con, since_ts=since, before_ts=before, limit=10 * max_sessions,
            session_page=(offset, max_sessions), chat_ids=sorted(allowed) if allowed is not None else None,
            sender_handles=parsed.people_sender, from_me=parsed.from_me, has_media=parsed.has_media,
        )
        kinds = fetch_attachment_kinds(con, [row.rowid for row in rows])
    pairs = [
        (row.chat_id, HydratedMessage(
            message_id=row.rowid, ts=row.ts, is_from_me=row.is_from_me,
            sender=resolve_sender(row.is_from_me, row.handle, contact_index),
            text=row.text, has_attachment=row.has_attachment,
            attachment_kind=kinds.get(row.rowid), handle=row.handle,
        ))
        for row in rows
    ]
    payload = format_search_result(sessions_from_messages(pairs), redact=redact)
    payload.update({
        "ordering": "recent", "offset": offset, "total_sessions": total_sessions,
        "has_more": offset + max_sessions < total_sessions,
        "next_offset": offset + max_sessions,
        "effective_filters": {
            key: getattr(parsed, key) for key in (
                "people_participant", "people_sender", "date_from", "date_to",
                "has_media", "from_me", "is_group", "chat_ids", "semantic",
            )
        },
        # Index coverage is deliberately unknown: this read does not open it.
        "index_stale": None, "n_messages_since_index": None, "unindexed_included": None,
        "served_from": "live_chat_db", "source": "live_chat_db",
        "observed_at_ts": observed_at, "newest_source_ts": newest,
        "elapsed_s": round(time.time() - t0, 2),
    })
    return payload


@server.tool()
def get_conversation(chat_id: int, around_ts: Optional[float] = None, limit: int = 50) -> dict:
    """Fetch raw messages from a specific conversation (chat_id), for
    follow-up drill-down when the model wants more of a thread it has
    already seen cited by search_messages. If around_ts (unix seconds) is
    given, returns the `limit` messages closest in time to it; otherwise
    returns the most recent `limit` messages in the chat.
    """
    _bounded_int("limit", limit, 1, 100)
    if type(chat_id) is not int:
        raise ValueError("chat_id must be an integer")
    if around_ts is not None:
        _timestamp("around_ts", around_ts)
    contact_index = None if _messages_only else _get_contact_index()
    with _live_chat() as chat_con:
        return fetch_conversation(
            chat_con, chat_id=chat_id, around_ts=around_ts, limit=limit,
            contact_index=contact_index,
        )



@server.tool()
def index_status() -> dict:
    """Report index size, freshness and hydration support.

    This diagnoses topical/semantic index coverage, not live-reader coverage:
    recent_messages and recency-only searches do not need an up-to-date index.
    Reporting only chunk counts (as this once did) meant a caller
    could not distinguish "she never mentioned it" from "she mentioned it
    after the last sync", which are opposite answers. `n_messages_since_index`
    is that gap; `stale` is the same thing as a yes/no.
    """
    if _messages_only:
        return {"search_available": False, "reason": _search_disabled, "stale": None}

    status: dict = {
        "index_db": _resolve_path("SEAGLASS_INDEX_DB", lambda c: c.index_db),
        "chat_db": _resolve_path("SEAGLASS_CHAT_DB", lambda c: c.chat_db),
    }

    live = _app_status()
    if live is not None:
        live["stale"] = bool(live.get("n_messages_since_index"))
        live["served_by"] = "app"
        return live

    try:
        index_con = _get_index_con()
    except RuntimeError as exc:
        status["error"] = str(exc)
        return status

    (n_chunks,) = index_con.execute("SELECT COUNT(*) FROM chunks").fetchone()
    (n_vectors,) = index_con.execute("SELECT COUNT(*) FROM chunks_vec").fetchone()
    (max_date,) = index_con.execute("SELECT MAX(end_ts) FROM chunks").fetchone()
    status.update(
        {
            "n_chunks": n_chunks,
            "n_vectors": n_vectors,
            "most_recent_chunk_date_end": max_date,
            "most_recent_chunk_ts": max_date,
            "hydration_available": _get_chat_con() is not None,
            "contacts_available": _get_contact_index() is not None,
            "served_by": "mcp",
        }
    )
    status.update(_staleness(max_date))
    return status


def _staleness(most_recent_chunk_ts) -> dict:
    """Freshness diagnostics do not require a semantic engine or model."""
    result = {"n_messages_since_index": None, "live_chat_readable": False, "stale": None}
    try:
        with _live_chat() as con:
            newest = newest_message_ts(con)
            newer = count_messages_newer_than(
                con, most_recent_chunk_ts if most_recent_chunk_ts is not None else 0,
            )
    except Exception as error:  # noqa: BLE001 - usually Full Disk Access
        result["live_chat_error"] = str(error)
        return result
    result.update(
        {
            "n_messages_since_index": int(newer), "live_chat_readable": True,
            "stale": bool(newer), "newest_source_ts": newest,
        }
    )
    return result


def _app_status() -> Optional[dict]:
    """The running desktop app's own status, if there is one."""
    lock = _running_app_lock()
    if lock is None:
        return None
    try:
        request = Request(
            f"http://127.0.0.1:{lock['port']}/api/status",
            headers={
                "Authorization": f"Bearer {lock['token']}",
                "Host": f"127.0.0.1:{lock['port']}",
            },
        )
        with urlopen(request, timeout=5.0) as response:
            return json.loads(response.read().decode())
    except Exception:  # noqa: BLE001 - fall back to reading the files directly
        return None


def sync_index(wait: bool = False) -> dict:
    """Bring the search index up to date with messages sent since it was
    last built.

    Only needed for topical/semantic index coverage. recent_messages,
    get_conversation and recency-only search_messages read live and never
    require a sync. A sync re-snapshots chat.db and indexes only what is new.
    Pass `wait=true` to block until it finishes (minutes for a large backlog);
    otherwise it returns immediately and progress can be polled with index_status.
    """
    if _messages_only:
        raise RuntimeError("Sync is unavailable in messages-only mode.")
    lock = _running_app_lock()
    if lock is None:
        return {
            "started": False,
            "detail": (
                "Syncing needs the Seaglass app running -- open it and it will "
                "sync, or call this again once it is open."
            ),
        }
    headers = {
        "Authorization": f"Bearer {lock['token']}",
        "Host": f"127.0.0.1:{lock['port']}",
        "Content-Type": "application/json",
    }
    base = f"http://127.0.0.1:{lock['port']}"

    def _call(path, method="GET", timeout=10.0):
        request = Request(base + path, data=b"{}" if method == "POST" else None,
                          headers=headers, method=method)
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode())

    try:
        _call("/api/index/build", method="POST")
    except HTTPError as error:
        if error.code == 409:
            return {"started": False, "detail": "A sync is already running."}
        return {"started": False, "detail": str(error)}
    except Exception as error:  # noqa: BLE001
        return {"started": False, "detail": str(error)}

    if not wait:
        return {"started": True, "detail": "Sync started; poll index_status."}

    deadline = time.time() + 1800
    while time.time() < deadline:
        time.sleep(2.0)
        try:
            state = _call("/api/index/build")
        except Exception:  # noqa: BLE001 - a restart mid-build is not a failure
            continue
        if not state.get("running"):
            return {"started": True, "finished": True, "state": state}
    return {"started": True, "finished": False, "detail": "Still running after 30 minutes."}


if not _messages_only:
    server.tool()(sync_index)


def main() -> None:
    import asyncio

    if _messages_only:
        _live_source_path()
    asyncio.run(server.run_stdio_async())


if __name__ == "__main__":
    main()
