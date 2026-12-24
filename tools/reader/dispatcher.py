"""Staged read dispatcher for the native Seaglass companion; not a CLI."""

import json as _json
import os as _os
import sqlite3 as _sqlite3
import sys as _sys
from sqlite3 import Connection as _Connection

from seaglass.imessage.conversation import fetch_conversation as _fetch_conversation
from seaglass.imessage.source import newest_message_ts as _newest_message_ts
from seaglass.imessage.window import count as _count
from seaglass.imessage.window import parse_cursor as _parse_cursor
from seaglass.imessage.window import read_page as _read_page
from seaglass.imessage.window import resolve_window as _resolve_window
from seaglass.imessage.window import search_page as _search_page
from seaglass.imessage.window import validate_filters as _validate_filters


_MAX_SAFE_INT = (1 << 53) - 1
MAX_ROWS = 50
MAX_TEXT = 2000
# Sizes count bytes after the host's ASCII JSON and the tool result's second
# JSON encoding, which the owner tool limits to 24 KiB with its own wrapper.
MAX_TEXT_BYTES = 6 * 1024
MAX_REPLY_BYTES = 16 * 1024
_WINDOW = {"day", "since", "until"}
_FILTERS = {"chat_id", "handle"}
_ARGUMENTS = {
    "count_messages": _WINDOW | _FILTERS,
    "search_messages": _WINDOW | _FILTERS | {"query", "limit", "cursor", "include_text"},
    "get_conversation": {"chat_id", "around_ts", "limit"},
}


def _integer(value, minimum, maximum):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError("Invalid Seaglass integer argument.")
    return value


def _timestamp(value):
    if value is None:
        return None
    if type(value) not in (int, float) or not -_sys.float_info.max <= value <= _sys.float_info.max:
        raise ValueError("Invalid Seaglass timestamp.")
    return value


def _encoded(text):
    return len(_json.dumps(_json.dumps(text)[1:-1])) - 2


def _text(value):
    if value is None:
        return value, False
    text = value[:MAX_TEXT]
    if _encoded(text) > MAX_TEXT_BYTES:
        used = 0
        for end, character in enumerate(text):
            used += _encoded(character)
            if used > MAX_TEXT_BYTES:
                text = text[:end]
                break
    return text, len(text) < len(value)


def _size(value):
    return _encoded(_json.dumps(value, separators=(",", ":")))


_CHAT_DB_SUFFIX = _os.path.join("Library", "Messages", "chat.db")
_ADDRESS_BOOK_FILE = "AddressBook-v22.abcddb"


def _contact_key(handle):
    handle = handle.strip()
    if "@" in handle:
        return handle.lower()
    digits = "".join(character for character in handle if "0" <= character <= "9")
    # North American numbers appear both with and without the country code.
    if len(digits) == 11 and digits[0] == "1":
        digits = digits[1:]
    return digits or None


def _address_books(connection):
    for _, name, path in connection.execute("PRAGMA database_list"):
        if name == "im" and path.endswith(_os.sep + _CHAT_DB_SUFFIX):
            root = _os.path.join(
                path[: -len(_CHAT_DB_SUFFIX)], "Library", "Application Support", "AddressBook",
            )
            sources = _os.path.join(root, "Sources")
            found = [_os.path.join(root, _ADDRESS_BOOK_FILE)]
            if _os.path.isdir(sources):
                found += [
                    _os.path.join(sources, source, _ADDRESS_BOOK_FILE) for source in sorted(_os.listdir(sources))
                ]
            return [book for book in found if _os.path.isfile(book)]
    return []


def _contacts(connection):
    """Owner contact names by normalized handle, read from the Contacts databases beside chat.db.

    The launcher's Full Disk Access covers these files. Any unreadable book is skipped and the
    reply keeps raw handles.
    """
    names = {}
    try:
        books = _address_books(connection)
    except (OSError, _sqlite3.Error):
        return names
    for book in books:
        uri = "file:" + book.replace("%", "%25").replace("?", "%3F").replace("#", "%23") + "?mode=ro"
        try:
            contacts = _sqlite3.connect(uri, uri=True)
        except _sqlite3.Error:
            continue
        try:
            records = {
                key: (nickname or f"{first or ''} {last or ''}".strip() or organization or "").strip()
                for key, first, last, nickname, organization in contacts.execute(
                    "SELECT Z_PK, ZFIRSTNAME, ZLASTNAME, ZNICKNAME, ZORGANIZATION FROM ZABCDRECORD"
                )
            }
            for owner, handle in contacts.execute(
                "SELECT ZOWNER, ZFULLNUMBER FROM ZABCDPHONENUMBER WHERE ZFULLNUMBER IS NOT NULL "
                "UNION ALL SELECT ZOWNER, ZADDRESS FROM ZABCDEMAILADDRESS WHERE ZADDRESS IS NOT NULL"
            ):
                key = _contact_key(str(handle))
                if key and records.get(owner):
                    names.setdefault(key, records[owner][:256])
        except _sqlite3.Error:
            continue
        finally:
            contacts.close()
    return names


def _sender(contacts, handle):
    if handle is None:
        return None
    return contacts.get(_contact_key(handle) or "")


MAX_CHAT_NAME = 256


def _clip_utf16(text, limit):
    """Cut text to `limit` UTF-16 code units, the length the reply schema checks, without splitting a character."""
    units = 0
    for index, character in enumerate(text):
        units += 2 if ord(character) > 0xFFFF else 1
        if units > limit:
            return text[:index]
    return text


def _chat_names(connection, contacts, chat_ids):
    """Readable chat names: the group's own name, else its members' Contacts names or handles."""
    ids = sorted({chat_id for chat_id in chat_ids if chat_id is not None})
    if not ids:
        return {}
    marks = ",".join("?" * len(ids))
    names = {
        chat_id: (display_name or "").strip()
        for chat_id, display_name in connection.execute(
            f"SELECT ROWID, display_name FROM im.chat WHERE ROWID IN ({marks})", ids,
        )
    }
    members = {}
    for chat_id, handle in connection.execute(
        "SELECT chj.chat_id, h.id FROM im.chat_handle_join chj JOIN im.handle h ON h.ROWID = chj.handle_id "
        f"WHERE chj.chat_id IN ({marks}) ORDER BY chj.chat_id, h.ROWID",
        ids,
    ):
        members.setdefault(chat_id, []).append(_sender(contacts, handle) or handle)
    return {
        chat_id: _clip_utf16(names.get(chat_id) or ", ".join(members.get(chat_id, [])), MAX_CHAT_NAME) or None
        for chat_id in ids
    }


def _messages(connection, name, arguments, chat_id, handle):
    query = arguments.get("query")
    if "query" in arguments and type(query) is not str:
        raise ValueError("Invalid Seaglass search query.")
    window = _resolve_window(
        day=arguments.get("day"), since=arguments.get("since"), until=arguments.get("until"),
        query=query,
    )
    if name == "count_messages":
        reply = {
            "since": window.since, "until": window.until,
            **_count(connection, window, chat_id=chat_id, handle=handle),
        }
        if handle is not None:
            reply["contact"] = {"handle": handle, "name": _sender(_contacts(connection), handle)}
        return reply
    limit = _integer(arguments.get("limit", MAX_ROWS if query is None else 20), 1, MAX_ROWS)
    cursor = arguments.get("cursor")
    if cursor is not None:
        _parse_cursor(cursor)
    include_text = arguments.get("include_text", True)
    if type(include_text) is not bool:
        raise ValueError("Invalid Seaglass include_text argument.")
    reply = {
        "since": window.since, "until": window.until, "limit": limit, "next_cursor": None,
        "chats": [], "messages": [],
    }
    if query is None:
        reply = {"source": "live_chat_db", "newest_source_ts": _newest_message_ts(connection), **reply}
        rows, next_cursor = _read_page(
            connection, window, limit=limit, cursor=cursor, chat_id=chat_id, handle=handle,
            include_text=include_text,
        )
    else:
        if "include_text" in arguments:
            raise ValueError("Seaglass include_text applies only when listing messages.")
        page = _search_page(
            connection, window, limit=limit, cursor=cursor, chat_id=chat_id, handle=handle,
            contains=query,
        )
        rows, next_cursor = page.rows, page.next_cursor
        reply["query"] = query
        if page.search_incomplete:
            reply["search_incomplete"] = True
        if page.undecodable:
            reply["undecodable"] = page.undecodable
    contacts = _contacts(connection) if rows else {}
    chat_names = _chat_names(connection, contacts, (row.chat_id for row in rows))
    used = _size(reply) + 64
    named = set()
    for row in rows:
        message = {
            "message_id": row.rowid, "chat_id": row.chat_id, "ts": row.ts,
            "is_from_me": row.is_from_me, "handle": row.handle, "has_attachment": row.has_attachment,
        }
        if row.handle is not None:
            message["sender"] = _sender(contacts, row.handle)
        if include_text:
            message["text"], truncated = _text(row.text)
            if truncated:
                message["text_truncated"] = True
        size = _size(message) + 1
        chat = None
        if row.chat_id is not None and row.chat_id not in named:
            chat = {"chat_id": row.chat_id, "name": chat_names.get(row.chat_id)}
            size += _size(chat) + 1
        if reply["messages"] and used + size > MAX_REPLY_BYTES:
            # Resume after the last row that fit.
            reply["next_cursor"] = reply["messages"][-1].pop("_cursor")
            for kept in reply["messages"]:
                kept.pop("_cursor", None)
            return reply
        used += size
        if chat is not None:
            named.add(row.chat_id)
            reply["chats"].append(chat)
        message["_cursor"] = row.cursor
        reply["messages"].append(message)
    for kept in reply["messages"]:
        kept.pop("_cursor")
    reply["next_cursor"] = next_cursor
    return reply


def read(connection: _Connection, name: str, arguments: dict[str, object]) -> dict:
    """Dispatch one owner read using the host's read-only connection."""
    allowed = _ARGUMENTS.get(name) if type(name) is str else None
    if allowed is None:
        raise ValueError("Unknown Seaglass reader command.")
    if type(arguments) is not dict or arguments.keys() - allowed:
        raise ValueError("Invalid Seaglass reader arguments.")

    chat_id = arguments.get("chat_id")
    if chat_id is not None or name == "get_conversation":
        chat_id = _integer(chat_id, -_MAX_SAFE_INT, _MAX_SAFE_INT)
    if name != "get_conversation":
        handle = arguments.get("handle")
        _validate_filters(chat_id, handle)
        return _messages(connection, name, arguments, chat_id, handle)

    limit = _integer(arguments.get("limit", MAX_ROWS), 1, MAX_ROWS)
    payload = _fetch_conversation(
        connection, chat_id, around_ts=_timestamp(arguments.get("around_ts")), limit=limit,
    )
    contacts = _contacts(connection)
    chat_name = _chat_names(connection, contacts, [payload["chat_id"]]).get(payload["chat_id"])
    messages = []
    used = 64 + _size(chat_name)
    # Newest rows matter most; drop the oldest if the reply would be too large.
    for row in reversed(payload["messages"]):
        text, truncated = _text(row["text"])
        message = {
            "message_id": row["message_id"], "ts": row["ts"], "is_from_me": row["is_from_me"],
            "handle": row["sender"], "text": text,
            "has_attachment": row["has_attachment"], "attachment_kind": row["attachment_kind"],
        }
        if row["sender"] is not None:
            message["sender"] = _sender(contacts, row["sender"])
        if truncated:
            message["text_truncated"] = True
        used += _size(message) + 1
        if messages and used > MAX_REPLY_BYTES:
            break
        messages.append(message)
    messages.reverse()
    return {"chat_id": payload["chat_id"], "name": chat_name, "n_messages": len(messages), "messages": messages}
