import contextlib
import io
import json
import sqlite3
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from seaglass.imessage.source import SchemaDriftError, assert_schema
from tools.build_reader import SOURCE_PATHS, checked_source_revision, manifest
from tools.reader.host import dispatch
from tools.reader.proof import fixture


class ReaderBuildSourceTest(unittest.TestCase):
    def test_locked_input_digests_are_sha256(self):
        lock = json.loads((Path(__file__).resolve().parents[1] / "tools/reader/inputs.json").read_text())
        for name, metadata in lock["inputs"].items():
            with self.subTest(name=name):
                self.assertRegex(metadata["sha256"], r"\A[0-9a-f]{64}\Z")

    def test_build_uses_head_and_rejects_dirty_or_untracked_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)

            def git(*args):
                return subprocess.check_output(
                    ["/usr/bin/git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                     "-c", "commit.gpgSign=false", "-c", "core.hooksPath=/dev/null", *args],
                    cwd=repo, text=True, stderr=subprocess.PIPE,
                ).strip()

            git("init", "--quiet")
            for name in SOURCE_PATHS:
                path = repo / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("synthetic build input")
            git("add", ".")
            git("commit", "--quiet", "-m", "Create synthetic build inputs")
            (repo / "unrelated.txt").touch()
            revision = checked_source_revision(repo)
            self.assertEqual(revision, git("rev-parse", "HEAD"))
            payload = repo / "payload"
            payload.mkdir()
            self.assertEqual(manifest(payload, revision)["sourceRevision"], revision)

            name = "tools/reader/dispatcher.py"
            path = repo / name
            path.write_text("uncommitted source")
            for staged in (False, True):
                if staged:
                    git("add", name)
                with self.assertRaisesRegex(ValueError, name):
                    checked_source_revision(repo)

            git("rm", "--cached", "-f", name)
            git("commit", "--quiet", "-m", "Remove synthetic dispatcher")
            with self.assertRaisesRegex(ValueError, rf"\?\? {name}"):
                checked_source_revision(repo)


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
                            dispatch(str(database), {"name": "search_messages", "arguments": {}})
                        self.assertEqual(diagnostic.getvalue(), f"SEAGLASS_FAILURE:{expected}\n")
                    if not database.exists():
                        with contextlib.closing(sqlite3.connect(database)):
                            pass

    def test_literal_search_in_a_clean_process_never_imports_search_infrastructure(self):
        script = """
import sys

class ForbidSearch:
    def find_spec(self, name, *args):
        blocked = ("seaglass.index", "seaglass.search", "seaglass.mcp_server",
                   "seaglass.app", "mlx", "mlx_embeddings")
        if any(name == prefix or name.startswith(prefix + ".") for prefix in blocked):
            raise AssertionError(f"Native reader imported {name}")

sys.meta_path.insert(0, ForbidSearch())
from tools.reader import dispatcher, host
sys.modules["grogu_seaglass_reader"] = dispatcher
host.dispatch(sys.argv[1], host.read_request())
"""
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "fixture.db"
            fixture(database)
            for arguments in ({"query": "ATTRIBUTED"}, {"since": "2001-01-01T00:00:00+00:00"}):
                result = subprocess.run(
                    [sys.executable, "-c", script, str(database)], check=True,
                    input=json.dumps({"name": "search_messages", "arguments": arguments}),
                    text=True, capture_output=True, timeout=10,
                )
                self.assertEqual(json.loads(result.stdout)["messages"][0]["message_id"], 3)
            rejected = subprocess.run(
                [sys.executable, "-c", script, str(database)],
                input='{"name":"recent_messages","arguments":{}}',
                text=True, capture_output=True, timeout=10,
            )
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("Invalid reader request.", rejected.stderr)
