import json
from contextlib import closing
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

from seaglass.imessage import source
from seaglass.imessage.source import connect_readonly
from tools.reader import dispatcher

APPLE_EPOCH = 978307200


class ReaderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.enterClassContext(patch.object(source, "decode_attributed_body", lambda body: "synthetic decoded body"))
        cls.reader = dispatcher
        home = root / "home"
        db = home / "Library" / "Messages" / "chat.db"
        db.parent.mkdir(parents=True)
        book = home / "Library" / "Application Support" / "AddressBook" / "Sources" / "S" / "AddressBook-v22.abcddb"
        book.parent.mkdir(parents=True)
        with closing(sqlite3.connect(book)) as writer, writer:
            writer.executescript("""
                CREATE TABLE ZABCDRECORD (Z_PK INTEGER PRIMARY KEY, ZFIRSTNAME, ZLASTNAME, ZNICKNAME, ZORGANIZATION);
                CREATE TABLE ZABCDPHONENUMBER (Z_PK INTEGER PRIMARY KEY, ZOWNER, ZFULLNUMBER);
                CREATE TABLE ZABCDEMAILADDRESS (Z_PK INTEGER PRIMARY KEY, ZOWNER, ZADDRESS);
                INSERT INTO ZABCDRECORD VALUES (1, 'Synthetic', 'Friend', NULL, NULL), (2, NULL, NULL, NULL, NULL);
                INSERT INTO ZABCDPHONENUMBER VALUES (1, 1, '(555) 000-0002'), (2, 2, '+1 555 000 0003');
            """)
        # A second, unreadable book is skipped.
        (book.parent.parent / "Broken").mkdir()
        (book.parent.parent / "Broken" / "AddressBook-v22.abcddb").write_bytes(b"not a database")
        with closing(sqlite3.connect(db)) as writer, writer:
            writer.executescript("""
                CREATE TABLE message (ROWID INTEGER PRIMARY KEY, text, attributedBody, date,
                    date_edited, date_retracted, is_from_me, handle_id, associated_message_type);
                CREATE TABLE chat (ROWID INTEGER PRIMARY KEY, style, display_name);
                CREATE TABLE chat_message_join (chat_id, message_id);
                CREATE TABLE chat_handle_join (chat_id, handle_id);
                CREATE TABLE handle (ROWID INTEGER PRIMARY KEY, id);
                CREATE TABLE attachment (ROWID INTEGER PRIMARY KEY, filename);
                CREATE TABLE message_attachment_join (message_id, attachment_id);
                INSERT INTO handle VALUES (1, 'synthetic-handle@example.invalid'), (2, '+15550000002');
                INSERT INTO chat VALUES (7, 45, NULL), (8, 45, ''), (9, 43, 'Synthetic Group'), (10, 43, NULL);
                INSERT INTO chat_handle_join VALUES (7, 1), (8, 2), (9, 1), (9, 2), (10, 2), (10, 1);
                INSERT INTO chat_message_join VALUES (7, 1), (7, 2), (8, 3), (8, 2);
                INSERT INTO message VALUES
                    (1, 'synthetic private body', NULL, 400, NULL, NULL, 0, 1, 0),
                    (2, 'synthetic reply', NULL, 500000000000, NULL, NULL, 1, NULL, 0),
                    (3, NULL, x'01', 600, NULL, NULL, 0, 2, 0);
            """)
        cls.db = cls.enterClassContext(closing(connect_readonly(db)))

    WINDOW = {"since": "2001-01-01T00:06:40+00:00", "until": "2001-01-01T00:10:01+00:00"}

    def test_recent_pages_with_text_handles_and_cursor(self):
        page = self.reader.read(self.db, "search_messages", {**self.WINDOW, "limit": 1})
        self.assertEqual(page["messages"], [{
            "message_id": 3, "chat_id": 8, "ts": APPLE_EPOCH + 600, "is_from_me": False,
            "handle": "+15550000002", "has_attachment": False, "text": "synthetic decoded body",
            "sender": "Synthetic Friend",
        }])
        self.assertEqual(page["source"], "live_chat_db")
        self.assertEqual(page["chats"], [{"chat_id": 8, "name": "Synthetic Friend"}])
        rest = self.reader.read(self.db, "search_messages", {
            **self.WINDOW, "limit": 50, "cursor": page["next_cursor"],
        })
        # Message 2 is in chats 7 and 8 and is listed once.
        # Outgoing rows have no handle; an unknown handle keeps a null name.
        self.assertEqual(
            [(m["message_id"], m["chat_id"], m["handle"], m.get("sender", "absent")) for m in rest["messages"]],
            [(2, 7, None, "absent"), (1, 7, "synthetic-handle@example.invalid", None)],
        )
        self.assertIsNone(rest["next_cursor"])
        # An unknown member keeps its handle as the chat name.
        self.assertEqual(rest["chats"], [{"chat_id": 7, "name": "synthetic-handle@example.invalid"}])
        metadata = self.reader.read(self.db, "search_messages", {**self.WINDOW, "include_text": False})
        self.assertTrue(all("text" not in m for m in metadata["messages"]))

    def test_count_and_search_share_window_and_filters(self):
        totals = self.reader.read(self.db, "count_messages", self.WINDOW)
        self.assertEqual(
            {key: totals[key] for key in ("total", "incoming", "outgoing")},
            {"total": 3, "incoming": 2, "outgoing": 1},
        )
        self.assertEqual(totals.keys(), {"since", "until", "total", "incoming", "outgoing"})
        by_handle = self.reader.read(self.db, "count_messages", {**self.WINDOW, "handle": "+15550000002"})
        self.assertEqual((by_handle["incoming"], by_handle["outgoing"]), (1, 1))
        self.assertEqual(by_handle["contact"], {"handle": "+15550000002", "name": "Synthetic Friend"})
        found = self.reader.read(self.db, "search_messages", {**self.WINDOW, "query": "PRIVATE"})
        self.assertEqual([m["message_id"] for m in found["messages"]], [1])
        self.assertEqual(found["query"], "PRIVATE")
        self.assertIsNone(found["next_cursor"])
        historical = self.reader.read(self.db, "search_messages", {"query": "PRIVATE"})
        self.assertIsNone(historical["since"])
        self.assertEqual(historical["messages"], found["messages"])
        self.assertEqual(self.reader.read(self.db, "search_messages", {})["messages"], [])

    def test_reply_size_cap_resumes_after_the_last_row_that_fit(self):
        reader = self.reader
        cap, limit = reader.MAX_REPLY_BYTES, reader.MAX_TEXT
        try:
            reader.MAX_REPLY_BYTES, reader.MAX_TEXT = 600, 10
            page = reader.read(self.db, "search_messages", {**self.WINDOW, "query": "synthetic"})
            self.assertEqual(page["messages"][0]["text"], "synthetic ")
            self.assertTrue(page["messages"][0]["text_truncated"])
            seen = [m["message_id"] for m in page["messages"]]
            self.assertLess(len(seen), 3)
            while page["next_cursor"]:
                page = reader.read(self.db, "search_messages", {
                    **self.WINDOW, "query": "synthetic", "cursor": page["next_cursor"],
                })
                seen += [m["message_id"] for m in page["messages"]]
            self.assertEqual(seen, [3, 2, 1])
        finally:
            reader.MAX_REPLY_BYTES, reader.MAX_TEXT = cap, limit

    def test_literal_search_reports_unreadable_bodies_but_listing_fails(self):
        with patch.object(source, "decode_attributed_body", return_value=None):
            page = self.reader.read(self.db, "search_messages", {**self.WINDOW, "query": "synthetic"})
            self.assertEqual([m["message_id"] for m in page["messages"]], [2, 1])
            self.assertEqual(page["undecodable"], 1)
            self.assertIsNone(page["next_cursor"])
            with self.assertRaisesRegex(RuntimeError, "decoding failed"):
                self.reader.read(self.db, "search_messages", self.WINDOW)

    def test_escaped_text_stays_within_owner_result_limits(self):
        reader = self.reader
        source = sys.modules["seaglass.imessage.source"]
        decode = source.decode_attributed_body
        try:
            for body in ("\U0001f600" * 2000, '"' * 2000, "\u043f" * 2000):
                source.decode_attributed_body = lambda _, body=body: body
                pages, cursor = [], None
                while True:
                    page = reader.read(self.db, "search_messages", {
                        **self.WINDOW, **({"cursor": cursor} if cursor else {}),
                    })
                    pages.append(page)
                    cursor = page["next_cursor"]
                    if not cursor:
                        break
                for page in pages:
                    host = json.dumps(page, allow_nan=False, separators=(",", ":"))
                    self.assertLessEqual(len(host), 32 * 1024)
                    self.assertLessEqual(len(json.dumps(host)), 24 * 1024 - 1024)
                self.assertEqual([m["message_id"] for p in pages for m in p["messages"]], [3, 2, 1])
                self.assertTrue(pages[0]["messages"][0]["text_truncated"])
        finally:
            source.decode_attributed_body = decode

    def test_conversation_returns_text_and_handles_in_order(self):
        result = self.reader.read(self.db, "get_conversation", {
            "chat_id": 7, "limit": 2,
        })
        self.assertEqual(result, {"chat_id": 7, "name": "synthetic-handle@example.invalid", "n_messages": 2, "messages": [
            {
                "message_id": row_id, "ts": APPLE_EPOCH + seconds, "is_from_me": from_me,
                "handle": handle, "text": text, "has_attachment": False, "attachment_kind": None,
                **({"sender": None} if handle else {}),
            }
            for row_id, seconds, from_me, handle, text in [
                (1, 400, False, "synthetic-handle@example.invalid", "synthetic private body"),
                (2, 500, True, None, "synthetic reply"),
            ]
        ]})
        anchored = self.reader.read(self.db, "get_conversation", {
            "chat_id": 7, "around_ts": APPLE_EPOCH + 400, "limit": 1,
        })
        self.assertEqual(anchored["messages"], result["messages"][:1])
        conversation = sys.modules["seaglass.imessage.conversation"]
        decode = conversation.decode_attributed_body
        try:
            conversation.decode_attributed_body = lambda _: "synthetic decoded body"
            named = self.reader.read(self.db, "get_conversation", {"chat_id": 8})
        finally:
            conversation.decode_attributed_body = decode
        self.assertEqual(
            [(m["handle"], m.get("sender", "absent")) for m in named["messages"]],
            [(None, "absent"), ("+15550000002", "Synthetic Friend")],
        )
        self.assertEqual(named["name"], "Synthetic Friend")

    def test_chat_names_prefer_the_group_name_then_member_names(self):
        contacts = self.reader._contacts(self.db)
        self.assertEqual(self.reader._chat_names(self.db, contacts, [9, 10, 11, None]), {
            9: "Synthetic Group",
            10: "synthetic-handle@example.invalid, Synthetic Friend",
            11: None,
        })
        clipped = self.reader._clip_utf16("a" + "\U0001F600" * 200, 256)
        self.assertEqual(len(clipped.encode("utf-16-le")) // 2, 255)

    def test_unknown_commands_and_arguments_fail_before_any_database_access(self):
        for name, arguments in [
            *((name, {}) for name in (
                "recent_messages", "index_status", "sync_index", "send_message", "--server", "__import__",
            )),
            ("search_messages", {"chatDbSource": "/not-an-authorized-database"}),
            ("search_messages", {"include_text": "yes"}),
            ("search_messages", {"query": "words", "include_text": False}),
            ("search_messages", {"limit": True}),
            ("search_messages", {"limit": 51}),
            ("search_messages", {"offset": 1}),
            ("search_messages", {"cursor": "1:2:3"}),
            ("search_messages", {"day": "today", "since": "2024-01-01"}),
            ("search_messages", {"since": "2024-01-02", "until": "2024-01-01"}),
            ("search_messages", {"handle": ""}),
            ("count_messages", {"limit": 1}),
            ("search_messages", {"query": ""}),
            ("get_conversation", {"chat_id": "7"}),
            ("get_conversation", {"chat_id": 2**53}),
            ("get_conversation", {"chat_id": 7, "around_ts": float("inf")}),
        ]:
            with self.subTest(name=name, arguments=arguments), self.assertRaises(ValueError):
                self.reader.read(None, name, arguments)
