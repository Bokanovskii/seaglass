import contextlib
import io
import sqlite3
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from seaglass.imessage.source import SchemaDriftError, assert_schema
from tools.reader.host import dispatch


class ReaderHostFailureTest(unittest.TestCase):
    def test_failed_schema_query_keeps_the_sqlite_error(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as stack:
            database = Path(directory) / "locked.db"
            reader = stack.enter_context(contextlib.closing(sqlite3.connect(":memory:", timeout=0)))
            writer = stack.enter_context(contextlib.closing(sqlite3.connect(database)))
            writer.execute("CREATE TABLE message (rowid INTEGER PRIMARY KEY)")
            reader.execute("ATTACH DATABASE ? AS im", (str(database),))
            writer.execute("BEGIN EXCLUSIVE")
            with self.assertRaises(sqlite3.OperationalError) as failure:
                assert_schema(reader)
            self.assertEqual(failure.exception.sqlite_errorcode, sqlite3.SQLITE_BUSY)

    def test_open_and_schema_failures_do_not_release_sqlite_details(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "private-messages.db"
            reader = types.ModuleType("grogu_seaglass_reader")
            with patch.dict(sys.modules, {reader.__name__: reader}), patch.object(
                reader, "read", lambda *_: None, create=True
            ):
                for expected in ("database-open", "database-schema"):
                    with self.subTest(expected=expected), contextlib.redirect_stderr(io.StringIO()) as diagnostic:
                        with self.assertRaises((sqlite3.Error, SchemaDriftError)):
                            dispatch(str(database), {"name": "recent_messages", "arguments": {}})
                        self.assertEqual(diagnostic.getvalue(), f"SEAGLASS_FAILURE:{expected}\n")
                    if not database.exists():
                        with contextlib.closing(sqlite3.connect(database)):
                            pass
