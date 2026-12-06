"""Message-level windows, cursor pages and counts over live chat.db.

Windows use the reading process's local time zone. Pages are newest first and
resume from an opaque `(date, rowid)` cursor. A cursor is a position, not a
snapshot: a message edited, added or backfilled between pages can move.
"""

from __future__ import annotations

import dataclasses
import re
import sqlite3
from datetime import date, datetime, time, timedelta, timezone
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
    since_ts: float
    until_ts: float
    since: str
    until: str
    since_key: int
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
    now: Optional[Callable[[], datetime]] = None,
) -> Window:
    """Resolve `[since, until)` in local time.

    `day` is `today`, `yesterday` or `YYYY-MM-DD` and covers that whole local
    calendar day. A date-only `until` includes that day. With no arguments the
    window is the last 24 hours.
    """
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
        lower = (
            upper - timedelta(hours=24) if since is None
            else _parse_instant("since", since, end=False)
        )
    if lower >= upper:
        raise ValueError("since must be before until")
    return Window(
        since_ts=lower.timestamp(), until_ts=upper.timestamp(),
        since=lower.isoformat(timespec="seconds"), until=upper.isoformat(timespec="seconds"),
        since_key=_key(lower), until_key=_key(upper),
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


def _selection(window: Window, chat_id: Optional[int], handle: Optional[str]) -> tuple[str, list]:
    conditions = [
        "m.associated_message_type = 0",
        f"{_KEY} >= ?",
        f"{_KEY} < ?",
        f"(LENGTH(TRIM(m.text)) > 0 OR LENGTH(m.attributedBody) > 0 OR {_ATTACHMENT})",
    ]
    params: list = [window.since_key, window.until_key]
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


def read_page(
    con: sqlite3.Connection,
    window: Window,
    *,
    limit: int,
    cursor: object = None,
    chat_id: Optional[int] = None,
    handle: Optional[str] = None,
    contains: Optional[str] = None,
    include_text: bool = True,
    scan_limit: int = 2000,
) -> tuple[List[Row], Optional[str]]:
    """Return up to `limit` rows, newest first, and the cursor for the next page.

    Each message appears once, under its lowest chat ID or the requested
    chat. `contains` matches resolved text case-insensitively and examines at
    most `scan_limit` candidates per call, so a page can be short while
    `next_cursor` is still set.
    """
    validate_filters(chat_id, handle)
    if type(limit) is not int or limit < 1 or type(scan_limit) is not int or scan_limit < limit:
        raise ValueError("Invalid page size")
    if contains is not None and (type(contains) is not str or not contains.strip() or len(contains) > MAX_CONTAINS):
        raise ValueError("query must be nonempty text")
    selection, params = _selection(window, chat_id, handle)
    if cursor is not None:
        key, rowid = parse_cursor(cursor)
        selection += f" AND ({_KEY} < ? OR ({_KEY} = ? AND m.ROWID < ?))"
        params += [key, key, rowid]
    chat = "?" if chat_id is not None else (
        "(SELECT MIN(c.chat_id) FROM im.chat_message_join c WHERE c.message_id = m.ROWID)"
    )
    bodies = "m.text, m.attributedBody" if include_text or contains is not None else "NULL, NULL"
    fetch = scan_limit if contains is not None else limit
    rows = con.execute(
        f"SELECT m.ROWID, {chat}, {_KEY}, m.is_from_me, h.id, {bodies}, {_ATTACHMENT} "
        f"{selection} ORDER BY {_KEY} DESC, m.ROWID DESC LIMIT ?",
        ([chat_id] if chat_id is not None else []) + params + [fetch + 1],
    ).fetchall()
    needle = contains.casefold() if contains is not None else None
    page: List[Row] = []
    last = None
    for index, (rowid, chat, key, is_from_me, handle_id, text, body, attachment) in enumerate(rows[:fetch]):
        last = f"{key}:{rowid}"
        if (include_text or needle is not None) and not text and body:
            text = source.decode_attributed_body(body)
            if text is None:
                raise RuntimeError("Live chat.db attributedBody decoding failed; update the typedstream decoder.")
        if needle is not None and (not text or needle not in text.casefold()):
            continue
        page.append(Row(
            rowid=rowid, chat_id=chat, ts=(key + _EPOCH_NS) / _NS, is_from_me=bool(is_from_me),
            handle=None if is_from_me else handle_id, text=text if include_text else None,
            has_attachment=bool(attachment), cursor=last,
        ))
        if len(page) == limit:
            return page, last if index + 1 < len(rows) else None
    return page, last if len(rows) > fetch else None


def count(
    con: sqlite3.Connection, window: Window, *, chat_id: Optional[int] = None, handle: Optional[str] = None,
) -> dict:
    """Count messages in the window by direction."""
    validate_filters(chat_id, handle)
    selection, params = _selection(window, chat_id, handle)
    total, outgoing = con.execute(
        f"SELECT COUNT(*), COALESCE(SUM(m.is_from_me != 0), 0) {selection}", params,
    ).fetchone()
    return {"total": total, "incoming": total - outgoing, "outgoing": outgoing}

