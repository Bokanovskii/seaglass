"""Message-level windows, cursor pages and counts over live chat.db.

Windows use the reading process's local time zone. Pages are newest first and
resume from an opaque `(date, rowid)` cursor. A cursor is a position, not a
snapshot: a message edited, added or backfilled between pages can move.
"""

from __future__ import annotations

import dataclasses
import heapq
import re
import sqlite3
from contextlib import ExitStack, closing
from datetime import date, datetime, time, timedelta, timezone
from time import monotonic
from typing import Callable, List, Optional

from seaglass.imessage import source
from seaglass.imessage.source import APPLE_EPOCH_UNIX, NS_VS_S_THRESHOLD

_NS = 1_000_000_000
_EPOCH_NS = APPLE_EPOCH_UNIX * _NS
# Integer nanoseconds since 2001 for both historical units.
_KEY = f"(CASE WHEN m.date > {NS_VS_S_THRESHOLD:.0f} THEN m.date ELSE m.date * {_NS} END)"
_ATTACHMENT = "EXISTS (SELECT 1 FROM im.message_attachment_join maj WHERE maj.message_id = m.ROWID)"
_APPLE_EPOCH = datetime(2001, 1, 1, tzinfo=timezone.utc)
_CURSOR = re.compile(r"(-?[0-9]{1,19}):([0-9]{1,19})")
_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_INT64 = 1 << 63
MAX_HANDLE = 256
MAX_CONTAINS = 256


@dataclasses.dataclass(frozen=True)
class Window:
    since_ts: Optional[float]
    until_ts: float
    since: Optional[str]
    until: str
    since_key: Optional[int]
    until_key: int


@dataclasses.dataclass(frozen=True)
class Row:
    rowid: int
    chat_id: int
    ts: float
    is_from_me: bool
    handle: Optional[str]
    text: Optional[str]
    has_attachment: bool
    cursor: str


@dataclasses.dataclass(frozen=True)
class SearchPage:
    rows: List[Row]
    next_cursor: Optional[str]
    search_incomplete: bool = False
    undecodable: int = 0


def _local(value: datetime) -> datetime:
    # Naive values are local wall time; aware values keep their instant.
    return value.astimezone()


def _parse_instant(name: str, value: object, *, end: bool) -> datetime:
    if type(value) is not str or not 0 < len(value) <= 40:
        raise ValueError(f"{name} must be an ISO 8601 date or date-time")
    try:
        if _DAY.fullmatch(value):
            day = date.fromisoformat(value)
            return _local(datetime.combine(day + timedelta(days=1) if end else day, time()))
        return _local(datetime.fromisoformat(value))
    except ValueError as error:
        raise ValueError(f"{name} must be an ISO 8601 date or date-time") from error


def resolve_window(
    *, day: object = None, since: object = None, until: object = None,
    query: object = None,
    now: Optional[Callable[[], datetime]] = None,
) -> Window:
    """Resolve `[since, until)` in local time.

    `day` is `today`, `yesterday` or `YYYY-MM-DD` and covers that whole local
    calendar day. A date-only `until` includes that day. With no arguments the
    window is the last 24 hours. A text query has no default lower bound.
    """
    validate_query(query)
    current = (now or datetime.now)().astimezone()
    if day is not None:
        if since is not None or until is not None:
            raise ValueError("Use day or since/until, not both")
        if day == "today":
            start = current.date()
        elif day == "yesterday":
            start = current.date() - timedelta(days=1)
        elif type(day) is str and _DAY.fullmatch(day):
            try:
                start = date.fromisoformat(day)
            except ValueError as error:
                raise ValueError("day must be today, yesterday or YYYY-MM-DD") from error
        else:
            raise ValueError("day must be today, yesterday or YYYY-MM-DD")
        lower = _local(datetime.combine(start, time()))
        upper = _local(datetime.combine(start + timedelta(days=1), time()))
    else:
        upper = current if until is None else _parse_instant("until", until, end=True)
        if since is not None:
            lower = _parse_instant("since", since, end=False)
        else:
            lower = upper - timedelta(hours=24) if query is None else None
    if lower is not None and lower >= upper:
        raise ValueError("since must be before until")
    return Window(
        since_ts=lower.timestamp() if lower is not None else None, until_ts=upper.timestamp(),
        since=lower.isoformat(timespec="seconds") if lower is not None else None,
        until=upper.isoformat(timespec="seconds"),
        since_key=_key(lower) if lower is not None else None, until_key=_key(upper),
    )


def _key(value: datetime) -> int:
    return (value - _APPLE_EPOCH) // timedelta(microseconds=1) * 1000


def parse_cursor(value: object) -> tuple[int, int]:
    match = _CURSOR.fullmatch(value) if type(value) is str else None
    key, rowid = (int(match[1]), int(match[2])) if match else (None, None)
    if key is None or not -_INT64 <= key < _INT64 or not rowid < _INT64:
        raise ValueError("cursor must be a next_cursor value from an earlier page")
    return key, rowid


def validate_filters(chat_id: object, handle: object) -> None:
    if chat_id is not None and (type(chat_id) is not int or abs(chat_id) > (1 << 63) - 1):
        raise ValueError("chat_id must be an integer or null")
    if handle is not None and (
        type(handle) is not str or not 0 < len(handle) <= MAX_HANDLE or handle != handle.strip()
    ):
        raise ValueError("handle must be a nonempty Messages handle")


def validate_query(query: object) -> None:
    if query is not None and (type(query) is not str or not query.strip() or len(query) > MAX_CONTAINS):
        raise ValueError("query must be nonempty text")


def _selection(chat_id: Optional[int], handle: Optional[str]) -> tuple[str, list]:
    conditions = [
        "m.associated_message_type = 0",
        f"(LENGTH(TRIM(m.text)) > 0 OR LENGTH(m.attributedBody) > 0 OR {_ATTACHMENT})",
    ]
    params: list = []
    if chat_id is None:
        conditions.append("EXISTS (SELECT 1 FROM im.chat_message_join c WHERE c.message_id = m.ROWID)")
    else:
        conditions.append(
            "EXISTS (SELECT 1 FROM im.chat_message_join c WHERE c.message_id = m.ROWID AND c.chat_id = ?)"
        )
        params.append(chat_id)
    if handle is not None:
        # Incoming from the contact, or outgoing to a chat that includes it.
        conditions.append(
            "((m.is_from_me = 0 AND h.id = ?) OR (m.is_from_me = 1 AND EXISTS ("
            "SELECT 1 FROM im.chat_message_join c JOIN im.chat_handle_join chj ON chj.chat_id = c.chat_id "
            "JOIN im.handle ch ON ch.ROWID = chj.handle_id WHERE c.message_id = m.ROWID AND ch.id = ?"
            + (" AND c.chat_id = ?" if chat_id is not None else "") + ")))"
        )
        params.extend([handle, handle] + ([chat_id] if chat_id is not None else []))
    return (
        "FROM im.message m LEFT JOIN im.handle h ON h.ROWID = m.handle_id "
        f"WHERE {' AND '.join(conditions)}",
        params,
    )


def _window_selection(window: Window, chat_id: Optional[int], handle: Optional[str]) -> tuple[str, list]:
    selection, params = _selection(chat_id, handle)
    if window.since_key is not None:
        selection += f" AND {_KEY} >= ?"
        params.append(window.since_key)
    return selection + f" AND {_KEY} < ?", params + [window.until_key]


def _chat_selection(chat_id: Optional[int]) -> str:
    if chat_id is not None:
        return "?"
    return "(SELECT MIN(c.chat_id) FROM im.chat_message_join c WHERE c.message_id = m.ROWID)"


def _resolved_text(text: Optional[str], body: Optional[bytes]) -> Optional[str]:
    if not text and body:
        text = source.decode_attributed_body(body)
        if text is None:
            raise RuntimeError("Live chat.db attributedBody decoding failed; update the typedstream decoder.")
    return text


def _page_row(row, text: Optional[str]) -> Row:
    rowid, chat, key, is_from_me, handle_id, _, _, attachment = row
    return Row(
        rowid=rowid, chat_id=chat, ts=(key + _EPOCH_NS) / _NS, is_from_me=bool(is_from_me),
        handle=None if is_from_me else handle_id, text=text,
        has_attachment=bool(attachment), cursor=f"{key}:{rowid}",
    )


def read_page(
    con: sqlite3.Connection,
    window: Window,
    *,
    limit: int,
    cursor: object = None,
    chat_id: Optional[int] = None,
    handle: Optional[str] = None,
    include_text: bool = True,
) -> tuple[List[Row], Optional[str]]:
    """Return up to `limit` rows, newest first, and the cursor for the next page.

    Each message appears once, under its lowest chat ID or the requested
    chat.
    """
    validate_filters(chat_id, handle)
    if type(limit) is not int or limit < 1:
        raise ValueError("Invalid page size")
    selection, params = _window_selection(window, chat_id, handle)
    if cursor is not None:
        key, rowid = parse_cursor(cursor)
        selection += f" AND ({_KEY} < ? OR ({_KEY} = ? AND m.ROWID < ?))"
        params += [key, key, rowid]
    chat = _chat_selection(chat_id)
    bodies = "m.text, m.attributedBody" if include_text else "NULL, NULL"
    rows = con.execute(
        f"SELECT m.ROWID, {chat}, {_KEY}, m.is_from_me, h.id, {bodies}, {_ATTACHMENT} "
        f"{selection} ORDER BY {_KEY} DESC, m.ROWID DESC LIMIT ?",
        ([chat_id] if chat_id is not None else []) + params + [limit + 1],
    ).fetchall()
    page = [_page_row(row, _resolved_text(row[5], row[6])) for row in rows[:limit]]
    return page, page[-1].cursor if len(rows) > limit else None


def search_page(
    con: sqlite3.Connection,
    window: Window,
    *,
    contains: str,
    limit: int,
    cursor: object = None,
    chat_id: Optional[int] = None,
    handle: Optional[str] = None,
    include_text: bool = True,
    time_budget: float = 3.0,
) -> SearchPage:
    """Scan until the page fills, history ends, or the time budget expires.

    The continuation resumes after the last examined candidate, not the last match.
    An undecodable body is counted and skipped because it cannot be matched.
    Use a dedicated connection: this installs a temporary SQLite progress handler.
    """
    validate_filters(chat_id, handle)
    validate_query(contains)
    if contains is None or type(limit) is not int or limit < 1:
        raise ValueError("Search requires a query and a positive page size")
    key, rowid = parse_cursor(cursor) if cursor is not None else (window.until_key, 0)
    last = f"{key}:{rowid}"
    needle = contains.casefold()
    selection, params = _selection(chat_id, handle)
    chat = _chat_selection(chat_id)
    deadline = monotonic() + time_budget
    timed_out = False

    def expired():
        nonlocal timed_out
        timed_out = monotonic() >= deadline
        return timed_out

    def stream(stack, scale, unit_test):
        # A raw date order can use Apple's index without sorting the whole window.
        upper = -(-window.until_key // scale)
        clauses = [unit_test, "m.date < ?"]
        bounds = [upper]
        if window.since_key is not None:
            clauses.append("m.date >= ?")
            bounds.append(-(-window.since_key // scale))
        if key < window.until_key:
            raw, remainder = divmod(key, scale)
            if remainder:
                clauses.append("m.date <= ?")
                bounds.append(raw)
            else:
                clauses.append("m.date <= ? AND (m.date < ? OR m.ROWID < ?)")
                bounds.extend([raw, raw, rowid])
        return stack.enter_context(closing(con.execute(
            f"SELECT m.ROWID, {chat}, m.date * {scale}, m.is_from_me, h.id, "
            f"m.text, m.attributedBody, {_ATTACHMENT} {selection} "
            f"AND {' AND '.join(clauses)} ORDER BY m.date DESC, m.ROWID DESC",
            ([chat_id] if chat_id is not None else []) + params + bounds,
        )))

    page: List[Row] = []
    undecodable = 0
    con.set_progress_handler(expired, 1000)
    try:
        with ExitStack() as stack:
            threshold = f"{NS_VS_S_THRESHOLD:.0f}"
            candidates = heapq.merge(
                stream(stack, 1, f"m.date > {threshold}"),
                stream(stack, _NS, f"m.date <= {threshold}"),
                key=lambda row: (row[2], row[0]), reverse=True,
            )
            for row in candidates:
                if len(page) == limit:
                    return SearchPage(page, last, undecodable=undecodable)
                if expired():
                    return SearchPage(page, last, search_incomplete=True, undecodable=undecodable)
                text, body = row[5:7]
                if not text and body:
                    text = source.decode_attributed_body(body)
                    if text is None:
                        undecodable += 1
                if text and needle in text.casefold():
                    page.append(_page_row(row, text if include_text else None))
                last = f"{row[2]}:{row[0]}"
    except sqlite3.OperationalError as error:
        if not timed_out or error.sqlite_errorcode != sqlite3.SQLITE_INTERRUPT:
            raise
        return SearchPage(page, last, search_incomplete=True, undecodable=undecodable)
    finally:
        con.set_progress_handler(None, 0)
    return SearchPage(page, None, undecodable=undecodable)


def count(
    con: sqlite3.Connection, window: Window, *, chat_id: Optional[int] = None, handle: Optional[str] = None,
) -> dict:
    """Count messages in the window by direction."""
    validate_filters(chat_id, handle)
    selection, params = _window_selection(window, chat_id, handle)
    total, outgoing = con.execute(
        f"SELECT COUNT(*), COALESCE(SUM(m.is_from_me != 0), 0) {selection}", params,
    ).fetchone()
    return {"total": total, "incoming": total - outgoing, "outgoing": outgoing}

