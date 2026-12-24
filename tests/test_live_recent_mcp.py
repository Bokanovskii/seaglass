"""Synthetic-only live MCP tests: no personal database, index or model loads."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import subprocess
import sys
import types
from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError

import seaglass.mcp_server as mcp
from seaglass.imessage import source
from seaglass.imessage.source import apple_to_unix, connect_readonly
from conftest import build_fixture_chat_db


START = 700000000


def _db(directory, messages=None):
    directory.mkdir(exist_ok=True)
    return build_fixture_chat_db(directory, [
        {"chat_id": 1, "handles": ["synthetic@example.invalid"],
         "messages": messages if messages is not None else [("synthetic body", START, False, 0)]},
    ])


@pytest.fixture
def live(tmp_path, monkeypatch):
    from seaglass.imessage.contacts import ContactIndex

    path = _db(tmp_path)
    monkeypatch.setenv("SEAGLASS_CHAT_DB_SOURCE", str(path))
    monkeypatch.setattr(ContactIndex, "load", classmethod(lambda cls: ContactIndex([])))
    monkeypatch.setattr(mcp, "_contact_index", None)
    monkeypatch.setattr(mcp, "_contact_index_attempted", False)

    def forbidden(*args, **kwargs):
        pytest.fail("A live read touched the snapshot, index, models or app bridge")

    for name in (
        "_get_index_con", "_get_chat_con", "_get_engine", "_get_embedding_model",
        "_get_reranker", "_search_via_running_app",
    ):
        monkeypatch.setattr(mcp, name, forbidden)
    return path


@pytest.mark.parametrize("reader", ["recent", "metadata", "conversation", "search"])
@pytest.mark.parametrize("contacts_available", [True, False])
def test_cold_live_reads_resolve_sender_names(live, monkeypatch, reader, contacts_available):
    from seaglass.imessage.contacts import Contact, ContactIndex, ContactsUnavailableError

    def load(cls):
        if not contacts_available:
            raise ContactsUnavailableError("synthetic contacts denied")
        return ContactIndex([Contact("synthetic", "Zorina", ("synthetic@example.invalid",))])

    monkeypatch.setattr(ContactIndex, "load", classmethod(load))
    with sqlite3.connect(live) as con:
        con.execute("INSERT INTO handle (ROWID,id) VALUES (2,'unknown@example.invalid')")
        for rowid, from_me, handle in [(2, 0, 2), (3, 1, 1)]:
            con.execute(
                "INSERT INTO message (ROWID,text,date,is_from_me,handle_id,associated_message_type) "
                "VALUES (?,'synthetic',?,?,?,0)", (rowid, START + rowid, from_me, handle),
            )
            con.execute("INSERT INTO chat_message_join VALUES (1,?)", (rowid,))
    if reader == "conversation":
        result = mcp.get_conversation(1)
    elif reader == "search":
        result = mcp.search_messages("most recent messages")
        result["messages"] = [message for session in result["sessions"] for message in session["messages"]]
    else:
        result = mcp.recent_messages(since="2001-01-01", include_text=reader != "metadata")
    messages = {message["message_id"]: message for message in result["messages"]}
    assert messages[1]["sender"] == ("Zorina" if contacts_available else "synthetic@example.invalid")
    assert messages[2]["sender"] == "unknown@example.invalid"
    assert messages[3]["sender"] is None
    if reader == "metadata":
        assert all("text" not in message for message in messages.values())


def test_stale_snapshot_and_real_wal_commit(live, tmp_path, monkeypatch):
    snapshot = _db(tmp_path / "snapshot")
    monkeypatch.setenv("SEAGLASS_CHAT_DB", str(snapshot))
    writer = sqlite3.connect(live)
    try:
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        # Open the reader before the commit, as happens in a long-lived MCP.
        with mcp._live_chat() as reader:
            assert source.newest_message_ts(reader) == apple_to_unix(START)
        writer.execute(
            "INSERT INTO message (ROWID,text,date,is_from_me,handle_id,associated_message_type) "
            "VALUES (2,'new synthetic WAL row',?,0,1,0)", ((START + 100) * 10**9,),
        )
        writer.execute("INSERT INTO chat_message_join VALUES (1,2)")
        writer.commit()
        assert Path(str(live) + "-wal").stat().st_size > 0
        result = mcp.recent_messages(since="2001-01-01")
        assert result["source"] == "live_chat_db"
        assert result["newest_source_ts"] == apple_to_unix(START + 100)
        assert [row["message_id"] for row in result["messages"]] == [2, 1]
        assert mcp.search_messages("most recent messages")["sessions"][0]["messages"][0]["message_id"] == 2
        assert mcp.get_conversation(1)["messages"][-1]["message_id"] == 2
    finally:
        writer.close()


def _iso(apple_seconds):
    from datetime import datetime, timezone

    return datetime.fromtimestamp(apple_to_unix(apple_seconds), timezone.utc).isoformat()


def test_live_literal_search_uses_message_pages_without_the_index(live):
    async def call(arguments):
        result = await mcp.server.call_tool("recent_messages", arguments)
        assert not result.is_error
        return json.loads(result.content[0].text)

    match = asyncio.run(call({"query": "SYNTHETIC BODY", "chat_id": 1}))
    assert match["since"] is None
    assert [message["text"] for message in match["messages"]] == ["synthetic body"]
    assert match["next_cursor"] is None

    excluded = asyncio.run(call({"query": "synthetic body", "until": _iso(START)}))
    assert excluded["messages"] == []
    with pytest.raises(UnexpectedToolError) as error:
        asyncio.run(call({"query": " "}))
    assert str(error.value.__cause__) == "query must be nonempty text"


def test_literal_search_reports_unreadable_bodies_and_resumes(live, monkeypatch):
    with sqlite3.connect(live) as writer:
        writer.executemany(
            "INSERT INTO message (ROWID,date,is_from_me,handle_id,associated_message_type,text,attributedBody) "
            "VALUES (?,?,0,1,0,?,?)",
            [(2, START + 1, None, b"bad"), (3, START + 2, "another synthetic body", None),
             (4, START - 1, "other text", None)],
        )
        writer.executemany("INSERT INTO chat_message_join VALUES (1,?)", [(2,), (3,), (4,)])
    monkeypatch.setattr(source, "decode_attributed_body", lambda body: None)
    page = mcp.recent_messages(query="synthetic", limit=2)
    assert [message["message_id"] for message in page["messages"]] == [3, 1]
    assert page["undecodable"] == 1
    assert page["next_cursor"] == f"{START * 10**9}:1"
    rest = mcp.recent_messages(query="synthetic", cursor=page["next_cursor"])
    assert rest["messages"] == [] and rest["next_cursor"] is None
    assert "undecodable" not in rest


def test_mixed_units_exclusive_until_dedup_and_cursor_paging(live):
    with sqlite3.connect(live) as con:
        for rowid, date in [(2, (START + 200) * 10**9), (3, START + 200), (4, START + 300), (99, START - 100)]:
            con.execute(
                "INSERT INTO message (ROWID,text,date,is_from_me,associated_message_type) "
                "VALUES (?,'synthetic',?,1,0)", (rowid, date),
            )
            con.execute("INSERT INTO chat_message_join VALUES (1,?)", (rowid,))
        con.execute("INSERT INTO chat VALUES (2,45)")
        con.execute("INSERT INTO chat_message_join VALUES (2,3)")
    window = {"since": _iso(START), "until": _iso(START + 300)}
    page = mcp.recent_messages(**window, limit=2)
    # Message 3 is in two chats but is listed once, under its lowest chat.
    assert [(m["message_id"], m["chat_id"]) for m in page["messages"]] == [(3, 1), (2, 1)]
    assert page["next_cursor"] is not None
    rest = mcp.recent_messages(**window, limit=2, cursor=page["next_cursor"])
    assert [m["message_id"] for m in rest["messages"]] == [1]
    assert rest["next_cursor"] is None
    scoped = mcp.recent_messages(since="2001-01-01", chat_id=2)
    assert [(m["message_id"], m["chat_id"]) for m in scoped["messages"]] == [(3, 2)]
    assert mcp.count_messages(**window) == {
        "source": "live_chat_db", "since": page["since"], "until": page["until"],
        "total": 3, "incoming": 1, "outgoing": 2,
    }


def test_attributed_attachment_system_and_reaction_rows(live, monkeypatch):
    with sqlite3.connect(live) as con:
        con.execute("UPDATE message SET text=NULL, attributedBody=X'0102' WHERE ROWID=1")
        for rowid, reaction in [(2, 0), (3, 2000), (4, 0)]:
            con.execute(
                "INSERT INTO message (ROWID,date,is_from_me,associated_message_type) VALUES (?,?,0,?)",
                (rowid, START + rowid, reaction),
            )
            con.execute("INSERT INTO chat_message_join VALUES (1,?)", (rowid,))
        con.execute("INSERT INTO attachment (ROWID,filename) VALUES (1,'not-read.bin')")
        con.execute("INSERT INTO message_attachment_join VALUES (2,1)")
        con.execute("UPDATE message SET text='synthetic reaction' WHERE ROWID=3")
    monkeypatch.setattr(source, "decode_attributed_body", lambda blob: "synthetic decoded body")
    rows = mcp.recent_messages(since="2001-01-01")["messages"]
    assert [m["message_id"] for m in rows] == [2, 1]
    assert rows[0]["text"] is None and rows[0]["has_attachment"] is True
    assert rows[1]["text"] == "synthetic decoded body"
    # Source freshness includes rows without text, even excluded system rows.
    assert mcp.recent_messages(since="2001-01-01")["newest_source_ts"] == apple_to_unix(START + 4)

    def forbidden(blob):
        pytest.fail("metadata-only read decoded a body")

    monkeypatch.setattr(source, "decode_attributed_body", forbidden)
    metadata = mcp.recent_messages(since="2001-01-01", include_text=False)
    assert all("text" not in row for row in metadata["messages"])


@pytest.mark.parametrize("kwargs", [
    {"limit": 0}, {"limit": 101}, {"limit": True}, {"cursor": "nope"},
    {"since": "not a date"}, {"day": "2024-02-30"}, {"day": "today", "since": "2024-01-01"},
    {"since": "2024-01-02", "until": "2024-01-01"}, {"include_text": "false"},
    {"chat_id": "1"}, {"handle": ""},
])
def test_invalid_arguments_never_open_source(monkeypatch, kwargs):
    monkeypatch.setattr(mcp, "_live_source_path", lambda: pytest.fail("opened invalid request"))
    with pytest.raises(ValueError):
        mcp.recent_messages(**kwargs)


def test_empty_source_and_empty_window_are_distinct(live):
    later = mcp.recent_messages(since=_iso(START + 1))
    assert later["messages"] == [] and later["newest_source_ts"] is not None
    with sqlite3.connect(live) as con:
        con.execute("DELETE FROM message")
    empty = mcp.recent_messages()
    assert empty["newest_source_ts"] is None and empty["messages"] == []


def test_errors_are_explicit_and_never_fall_back(live, monkeypatch):
    with sqlite3.connect(live) as con:
        con.execute("UPDATE message SET text=NULL, attributedBody=X'0102'")
    monkeypatch.setattr(source, "decode_attributed_body", lambda blob: None)
    with pytest.raises(RuntimeError, match="decoding failed"):
        mcp.recent_messages(since="2001-01-01")
    with sqlite3.connect(live) as con:
        con.execute("ALTER TABLE message RENAME COLUMN date TO changed")
    with pytest.raises(RuntimeError, match="SchemaDriftError"):
        mcp.recent_messages()
    monkeypatch.setenv("SEAGLASS_CHAT_DB_SOURCE", str(live.parent / "missing.db"))
    with pytest.raises(RuntimeError, match="Full Disk Access"):
        mcp.recent_messages()
    assert not (live.parent / "missing.db").exists()


def test_native_permission_and_sql_failures_are_explicit(live, monkeypatch):
    def denied(path):
        raise PermissionError("synthetic access denied")

    monkeypatch.setattr(mcp, "connect_readonly", denied)
    with pytest.raises(RuntimeError, match="actual MCP/Gateway launcher"):
        mcp.recent_messages()


def test_freshness_diagnostics_do_not_initialize_the_engine(live, monkeypatch):
    status = mcp._staleness(apple_to_unix(START - 1))
    assert status["n_messages_since_index"] == 1 and status["stale"] is True
    assert status["newest_source_ts"] == apple_to_unix(START)
    monkeypatch.setenv("SEAGLASS_CHAT_DB_SOURCE", str(live.parent / "missing.db"))
    unavailable = mcp._staleness(apple_to_unix(START - 1))
    assert unavailable["stale"] is None and unavailable["live_chat_readable"] is False
    assert "live_chat_error" in unavailable


def test_mcp_dispatch_validates_types_and_returns_explicit_errors(live):
    success = asyncio.run(mcp.server.call_tool("recent_messages", {"since": "2001-01-01", "include_text": False}))
    assert not success.is_error
    with pytest.raises(Exception, match="limit|integer"):
        asyncio.run(mcp.server.call_tool("recent_messages", {"limit": True}))
    with sqlite3.connect(live) as con:
        con.execute("DROP TABLE message")
    with pytest.raises(UnexpectedToolError) as error:
        asyncio.run(mcp.server.call_tool("recent_messages", {}))
    assert "Live chat.db read failed" in str(error.value.__cause__)


def test_readonly_and_query_only_protect_source_and_memory(live):
    con = connect_readonly(live)
    try:
        assert con.execute("PRAGMA query_only").fetchone()[0] == 1
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            con.execute("DELETE FROM im.message")
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            con.execute("CREATE TABLE accidental_write (value)")
        con.execute("PRAGMA query_only=OFF")
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            con.execute("DELETE FROM im.message")
    finally:
        con.close()


def test_source_resolution_never_uses_snapshot(tmp_path, monkeypatch):
    monkeypatch.delenv("SEAGLASS_CHAT_DB_SOURCE", raising=False)
    configured = tmp_path / "configured.db"
    monkeypatch.setattr("seaglass.app.config.load_config", lambda: types.SimpleNamespace(chat_db_source=str(configured)))
    assert mcp._live_source_path() == configured
    explicit = tmp_path / "explicit.db"
    monkeypatch.setenv("SEAGLASS_CHAT_DB_SOURCE", str(explicit))
    assert mcp._live_source_path() == explicit


def test_messages_only_mcp_uses_only_the_explicit_live_database(tmp_path):
    live = _db(tmp_path / "live")
    snapshot = _db(tmp_path / "snapshot", [("wrong database", START + 1, False, 0)])
    script = r'''
import asyncio, importlib.abc, json, os, sys
from pathlib import Path
from mcp.server.mcpserver.exceptions import ToolError

class ForbidImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        banned = ("seaglass.app", "seaglass.index", "seaglass.search",
                  "seaglass.imessage.contacts", "Contacts", "mlx")
        if any(fullname == item or fullname.startswith(item + ".") for item in banned):
            raise AssertionError("Unexpected import: " + fullname)

sys.meta_path.insert(0, ForbidImports())
source = Path(os.environ["SEAGLASS_CHAT_DB_SOURCE"])
attached = []
def audit(event, args):
    if event == "sqlite3.connect":
        assert args[0] == ":memory:", args
    elif event == "socket.connect":
        raise AssertionError("Unexpected network access")
sys.addaudithook(audit)

import seaglass.mcp_server as m

connect = m.connect_readonly
def attach(path):
    assert path in (source, source.with_name("missing.db")), path
    attached.append(path)
    return connect(path)
m.connect_readonly = attach

async def run():
    tools = {tool.name for tool in await m.server.list_tools()}
    assert tools == {"recent_messages", "count_messages", "get_conversation", "search_messages", "index_status"}
    for name, args in (
        ("recent_messages", {"since": "2001-01-01"}),
        ("get_conversation", {"chat_id": 1}),
    ):
        result = await m.server.call_tool(name, args)
        assert not result.is_error, result
        read = json.loads(result.content[0].text)
        assert read["messages"][0]["sender"] == "synthetic@example.invalid", read
        assert read["messages"][0]["text"] == "synthetic body", read
        if name == "recent_messages":
            assert read["source"] == "live_chat_db", read
    assert attached == [source, source], attached
    for query in ("most recent messages", "synthetic topic"):
        try:
            await m.server.call_tool("search_messages", {"query": query})
        except ToolError as error:
            assert "Search is unavailable in messages-only mode" in str(error), error
        else:
            raise AssertionError("Search unexpectedly ran")
    status_result = await m.server.call_tool("index_status", {})
    assert not status_result.is_error, status_result
    status = json.loads(status_result.content[0].text)
    assert status["search_available"] is False and status["stale"] is None, status
    assert attached == [source, source], attached
    os.environ["SEAGLASS_CHAT_DB_SOURCE"] = str(source.with_name("missing.db"))
    try:
        await m.server.call_tool("recent_messages", {"since": "2001-01-01"})
    except ToolError as error:
        assert "No fallback was used" in str(error), error
    else:
        raise AssertionError("Missing source did not fail")
    assert attached == [source, source, source.with_name("missing.db")], attached

asyncio.run(run())
'''
    env = dict(os.environ, SEAGLASS_MCP_MODE="messages-only",
               SEAGLASS_CHAT_DB_SOURCE=str(live), SEAGLASS_CHAT_DB=str(snapshot),
               SEAGLASS_INDEX_DB=str(tmp_path / "unused-index.db"))
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("tool", ["recent_messages", "get_conversation"])
@pytest.mark.parametrize("bodies", [
    pytest.param(["x" * 70_000], id="single-message"),
    pytest.param(["x" * 1_400] * 49, id="default-page"),
    pytest.param(['"\\\n\t\x01\U0001f30a' * 2_500], id="escaped-and-multibyte"),
    pytest.param(["x" * 25_000], id="fits-transport-but-not-pilot-budget"),
])
def test_messages_only_oversize_reply_keeps_stdio_connection(tmp_path, tool, bodies):
    normal = "normal follow-up " * 300
    messages = [(body, START + i, False, 0) for i, body in enumerate([*bodies, normal])]
    live = _db(tmp_path, messages)
    args = {"since": "2001-01-01"} if tool == "recent_messages" else {"chat_id": 1}
    env = dict(os.environ, SEAGLASS_MCP_MODE="messages-only", SEAGLASS_CHAT_DB_SOURCE=str(live))

    async def exchange():
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "seaglass.mcp_server", env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, limit=64 * 1024,
        )
        try:
            async def send(method, params=None, request_id=None):
                message = {"jsonrpc": "2.0", "method": method}
                if params is not None:
                    message["params"] = params
                if request_id is not None:
                    message["id"] = request_id
                proc.stdin.write(json.dumps(message).encode("utf-8") + b"\n")
                await proc.stdin.drain()
                if request_id is not None:
                    line = await proc.stdout.readuntil(b"\n")
                    assert len(line) <= 64 * 1024
                    if method == "tools/call":
                        assert len(line) <= 24 * 1024
                    reply = json.loads(line)
                    assert reply["id"] == request_id
                    return reply["result"]

            await send("initialize", {
                "protocolVersion": "2025-11-25", "capabilities": {},
                "clientInfo": {"name": "synthetic-test", "version": "1"},
            }, 1)
            await send("notifications/initialized")
            oversized = await send("tools/call", {"name": tool, "arguments": args}, 'large"\U0001f30a')
            assert oversized["isError"] is True
            assert "too large" in oversized["content"][0]["text"]
            assert "smaller limit" in oversized["content"][0]["text"]
            assert "structuredContent" not in oversized

            follow_up = await send("tools/call", {"name": tool, "arguments": {**args, "limit": 1}}, 3)
            assert not follow_up.get("isError", False)
            payload = json.loads(follow_up["content"][0]["text"])
            if "structuredContent" in follow_up:
                assert follow_up["structuredContent"] == payload
            assert [row["text"] for row in payload["messages"]] == [normal]
            if tool == "recent_messages":
                assert payload["next_cursor"]
        finally:
            if proc.returncode is None:
                proc.stdin.close()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=3)
                except TimeoutError:
                    proc.kill()
                    await proc.wait()

    asyncio.run(asyncio.wait_for(exchange(), timeout=15))


@pytest.mark.parametrize("mode, source_path, error", [
    ("messages-only", None, "requires an absolute SEAGLASS_CHAT_DB_SOURCE"),
    ("messages-only", "relative.db", "requires an absolute SEAGLASS_CHAT_DB_SOURCE"),
    ("message-only", None, "SEAGLASS_MCP_MODE must be unset or 'messages-only'"),
])
def test_messages_only_rejects_invalid_launch_configuration(mode, source_path, error):
    env = dict(os.environ, SEAGLASS_MCP_MODE=mode)
    env.pop("SEAGLASS_CHAT_DB_SOURCE", None)
    if source_path is not None:
        env["SEAGLASS_CHAT_DB_SOURCE"] = source_path
    result = subprocess.run(
        [sys.executable, "-m", "seaglass.mcp_server"],
        env=env, input="", capture_output=True, text=True, timeout=30,
    )
    assert result.returncode != 0
    assert error in result.stderr
    assert not result.stdout


def test_filters_only_search_date_sender_media_and_session_paging(live):
    with sqlite3.connect(live) as con:
        for rowid, day in [(2, 1), (3, 2)]:
            con.execute(
                "INSERT INTO message (ROWID,text,date,is_from_me,associated_message_type) "
                "VALUES (?,'synthetic outgoing',?,1,0)", (rowid, START + day * 86400),
            )
            con.execute("INSERT INTO chat_message_join VALUES (1,?)", (rowid,))
    result = mcp.search_messages("latest messages from me", max_sessions=1)
    assert result["served_from"] == "live_chat_db" and result["ordering"] == "recent"
    assert result["index_stale"] is None  # not inferred without opening the index
    assert result["has_more"] is True and result["total_sessions"] == 2
    assert [m["message_id"] for m in result["sessions"][0]["messages"]] == [3]
    page = mcp.search_messages("latest messages from me", max_sessions=1, offset=1)
    assert [m["message_id"] for m in page["sessions"][0]["messages"]] == [2]
    assert page["has_more"] is False
    assert mcp.search_messages("latest photos")["n_results"] == 0


def test_named_filters_browse_live_without_models(live, monkeypatch):
    from seaglass.imessage.contacts import Contact, ContactIndex

    contacts = ContactIndex([Contact("synthetic", "Zorina", ("synthetic@example.invalid",))])
    monkeypatch.setattr(mcp, "_get_contact_index", lambda: contacts)
    result = mcp.search_messages("latest from Zorina")
    assert result["n_results"] == 1
    assert result["sessions"][0]["messages"][0]["sender"] == "Zorina"
    assert result["effective_filters"]["people_sender"] == ["synthetic@example.invalid"]


def test_date_only_search_reads_the_requested_live_month(live):
    from datetime import datetime

    month_query = datetime.fromtimestamp(apple_to_unix(START)).strftime("%B %Y")
    result = mcp.search_messages(month_query)
    assert result["n_results"] == 1 and result["served_from"] == "live_chat_db"
    assert result["effective_filters"]["date_from"] <= apple_to_unix(START)
    assert result["effective_filters"]["date_to"] >= apple_to_unix(START)


def test_cold_tool_listing_and_live_calls_cannot_import_models_or_open_index(live):
    script = r'''
import asyncio, importlib.abc, json, os, resource, sys, time
class NoHeavyImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        banned = ("seaglass.index.", "seaglass.search.rank", "seaglass.search.rerank",
                  "seaglass.search.retrieve", "seaglass.app.engine",
                  "mlx", "mlx_embeddings", "transformers", "safetensors", "sqlite_vec")
        if any(fullname == item or fullname.startswith(item) for item in banned):
            raise AssertionError("Heavy import: " + fullname)
sys.meta_path.insert(0, NoHeavyImports())
def audit(event, args):
    if event == "sqlite3.connect" and args[0] != ":memory:":
        raise AssertionError("Unexpected database connection")
    if event == "open" and isinstance(args[0], (str, bytes)):
        name = os.fsdecode(args[0])
        if name.endswith((".safetensors", ".npz", ".gguf")):
            raise AssertionError("Model weights opened")
sys.addaudithook(audit)
start = time.perf_counter()
import seaglass.mcp_server as m
tools = asyncio.run(m.server.list_tools())
assert {tool.name for tool in tools} == {
    "recent_messages", "count_messages", "get_conversation", "search_messages", "index_status", "sync_index",
}
from seaglass.imessage.contacts import ContactIndex
ContactIndex.load = classmethod(lambda cls: ContactIndex([]))
metadata = m.recent_messages(since="2001-01-01", include_text=False)
assert metadata["messages"] and "text" not in metadata["messages"][0]
assert m.search_messages("most recent messages")["n_results"] == 1
assert m.get_conversation(1)["n_messages"] == 1
assert all(getattr(m, name) is None for name in
           ("_index_con", "_chat_con", "_embedding_model", "_reranker", "_engine"))
print(json.dumps({"elapsed_s": round(time.perf_counter()-start, 3),
                  "max_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  "heavy_state": False, "tool_count": len(tools)}))
'''
    env = dict(os.environ, SEAGLASS_CHAT_DB_SOURCE=str(live))
    process = subprocess.run([sys.executable, "-c", script], env=env, text=True,
                             capture_output=True, timeout=30)
    assert process.returncode == 0, process.stderr
    assert json.loads(process.stdout)["heavy_state"] is False
    assert "loading" not in process.stderr


def test_registered_schema_exposes_contract_bounds():
    tools = asyncio.run(mcp.server.list_tools())
    schema = next(tool.input_schema for tool in tools if tool.name == "recent_messages")
    assert set(schema["properties"]) == {
        "day", "since", "until", "chat_id", "handle", "limit", "cursor", "include_text", "query",
    }
    assert schema["properties"]["limit"]["maximum"] == 100


def test_search_window_replaces_parsed_dates(live):
    with sqlite3.connect(live) as con:
        con.execute(
            "INSERT INTO message (ROWID,text,date,is_from_me,handle_id,associated_message_type) "
            "VALUES (2,'later synthetic',?,1,1,0)", (START + 2 * 86400,),
        )
        con.execute("INSERT INTO chat_message_join VALUES (1,2)")
    result = mcp.search_messages("most recent messages", since=_iso(START), until=_iso(START + 86400))
    ids = [m["message_id"] for session in result["sessions"] for m in session["messages"]]
    assert ids == [1]
    assert result["effective_filters"]["date_from"] == apple_to_unix(START)
    with pytest.raises(ValueError):
        mcp.search_messages("most recent messages", day="today", since=_iso(START))
