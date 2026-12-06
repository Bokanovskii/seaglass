"""Synthetic-only tests for live chat.db windows, cursor pages and counts."""

from __future__ import annotations

import sqlite3
import time
from datetime import datetime

import pytest

from conftest import build_fixture_chat_db
from seaglass.imessage import source
from seaglass.imessage.source import connect_readonly
from seaglass.imessage.window import count, read_page, resolve_window

START = 700000000
ALICE = "alice@example.invalid"
BOB = "+15550000002"


@pytest.fixture
def los_angeles(monkeypatch):
    monkeypatch.setenv("TZ", "America/Los_Angeles")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


def _now():
    # 2024-03-10 is the US spring-forward day: it has 23 hours.
    return datetime(2024, 3, 10, 15, 30)


def test_day_and_iso_windows_use_local_calendar(los_angeles):
    today = resolve_window(day="today", now=_now)
    assert (today.since, today.until) == ("2024-03-10T00:00:00-08:00", "2024-03-11T00:00:00-07:00")
    assert today.until_ts - today.since_ts == 23 * 3600
    yesterday = resolve_window(day="yesterday", now=_now)
    assert (yesterday.since, yesterday.until) == ("2024-03-09T00:00:00-08:00", "2024-03-10T00:00:00-08:00")
    # A date-only until includes that day; an offset keeps its instant.
    dated = resolve_window(since="2024-03-01", until="2024-03-01")
    assert (dated.since, dated.until) == ("2024-03-01T00:00:00-08:00", "2024-03-02T00:00:00-08:00")
    aware = resolve_window(since="2024-03-01T12:00:00+00:00", until="2024-03-01T13:00")
    assert (aware.since, aware.until) == ("2024-03-01T04:00:00-08:00", "2024-03-01T13:00:00-08:00")
    default = resolve_window(now=_now)
    assert default.until_ts - default.since_ts == 24 * 3600


@pytest.mark.parametrize("kwargs", [
    {"day": "tomorrow"}, {"day": "2024-02-30"}, {"day": 20240301},
    {"day": "today", "until": "2024-03-01"}, {"since": "2024-03-02", "until": "2024-03-01"},
    {"since": "yesterday"}, {"until": ""},
])
def test_invalid_windows(kwargs):
    with pytest.raises(ValueError):
        resolve_window(**kwargs, now=_now)


@pytest.fixture
def con(tmp_path):
    path = build_fixture_chat_db(tmp_path, [
        {"chat_id": 1, "handles": [ALICE], "messages": [
            ("one", START + 1, False, 0), ("two", START + 2, True, 0), ("Three", START + 2, False, 0),
        ]},
        {"chat_id": 2, "handles": [BOB, ALICE], "messages": [
            ("four", START + 3, False, 0), ("five", START + 4, True, 0), ("six", START + 5, False, 1),
        ]},
    ])
    with sqlite3.connect(path) as writer:
        # Nanosecond row at the same instant as a seconds row, a reaction,
        # and message 2 also joined to chat 2.
        writer.execute(
            "INSERT INTO message (ROWID,text,date,is_from_me,handle_id,associated_message_type) "
            "VALUES (50,'seven',?,0,1,0)", ((START + 5) * 10**9,),
        )
        writer.execute("INSERT INTO chat_message_join VALUES (2,50)")
        writer.execute(
            "INSERT INTO message (ROWID,text,date,is_from_me,handle_id,associated_message_type) "
            "VALUES (51,'reaction',?,0,1,2000)", (START + 5,),
        )
        writer.execute("INSERT INTO chat_message_join VALUES (2,51)")
        writer.execute("INSERT INTO chat_message_join VALUES (2,2)")
    connection = connect_readonly(path)
    yield connection
    connection.close()


def _all():
    return resolve_window(since="2001-01-01", until="2030-01-01")


def _ids(rows):
    return [(row.rowid, row.chat_id) for row in rows]


def test_cursor_pages_cover_every_message_once_across_equal_timestamps(con):
    seen, cursor = [], None
    while True:
        rows, cursor = read_page(con, _all(), limit=2, cursor=cursor)
        seen += _ids(rows)
        if cursor is None:
            break
    # Mixed units sort together; ties break on ROWID; message 2 is listed once.
    assert seen == [(50, 2), (6, 2), (5, 2), (4, 2), (3, 1), (2, 1), (1, 1)]
    whole, last = read_page(con, _all(), limit=7)
    assert _ids(whole) == seen and last is None


def test_window_bounds_are_half_open(con):
    since = datetime.fromtimestamp(source.apple_to_unix(START + 2)).isoformat()
    until = datetime.fromtimestamp(source.apple_to_unix(START + 4)).isoformat()
    rows, _ = read_page(con, resolve_window(since=since, until=until), limit=10)
    assert [row.rowid for row in rows] == [4, 3, 2]


def test_chat_and_handle_filters_and_counts(con):
    rows, _ = read_page(con, _all(), limit=10, chat_id=2)
    assert _ids(rows) == [(50, 2), (6, 2), (5, 2), (4, 2), (2, 2)]
    rows, _ = read_page(con, _all(), limit=10, handle=BOB)
    assert [(row.rowid, row.handle, row.is_from_me) for row in rows] == [
        (5, None, True), (4, BOB, False), (2, None, True),
    ]
    assert count(con, _all()) == {"total": 7, "incoming": 5, "outgoing": 2}
    assert count(con, _all(), handle=ALICE) == {"total": 6, "incoming": 4, "outgoing": 2}
    # Message 2 is also in chat 2 with BOB, but chat 1 does not include BOB.
    assert count(con, _all(), chat_id=1, handle=BOB) == {"total": 0, "incoming": 0, "outgoing": 0}
    assert count(con, _all(), chat_id=2, handle=BOB) == {"total": 3, "incoming": 1, "outgoing": 2}


def test_contains_scan_limit_returns_short_page_with_cursor(con):
    rows, cursor = read_page(con, _all(), limit=2, contains="THREE", scan_limit=2)
    assert rows == [] and cursor is not None
    rows, cursor = read_page(con, _all(), limit=2, contains="THREE", scan_limit=2, cursor=cursor)
    assert rows == [] and cursor is not None
    rows, cursor = read_page(con, _all(), limit=2, contains="THREE", scan_limit=2, cursor=cursor)
    assert [row.text for row in rows] == ["Three"] and cursor is not None
    rows, cursor = read_page(con, _all(), limit=2, contains="THREE", scan_limit=2, cursor=cursor)
    assert rows == [] and cursor is None


def test_metadata_reads_never_decode_bodies(con, monkeypatch):
    monkeypatch.setattr(source, "decode_attributed_body", lambda body: pytest.fail("decoded"))
    rows, _ = read_page(con, _all(), limit=10, include_text=False)
    assert all(row.text is None for row in rows)


@pytest.mark.parametrize("cursor", ["", "1", "a:1", "1:-1", "1:2:3", "9999999999999999999:1", "1:9223372036854775808"])
def test_invalid_cursor(con, cursor):
    with pytest.raises(ValueError, match="cursor"):
        read_page(con, _all(), limit=1, cursor=cursor)
