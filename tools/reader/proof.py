"""Local qualification. Only the separate fixture executable runs a valid request."""

import base64
from contextlib import closing
from datetime import datetime
import json
import os
import shutil
import sqlite3
import subprocess


ATTRIBUTED_BODY = (
    "BAtzdHJlYW10eXBlZIHoA4QBQISEhBJOU0F0dHJpYnV0ZWRTdHJpbmcAhIQITlNPYmplY3QAhZKEhIQI"
    "TlNTdHJpbmcBlIQBKxlTeW50aGV0aWMgYXR0cmlidXRlZCBib2R5hoQCaUkBGZKEhIQMTlNEaWN0aW9uYXJ5"
    "AJSEAWkAhoY="
)
TIMESTAMP = 978307800
NO_READ_WITNESS = b"SEAGLASS_NO_READ_V1\n"
REQUEST_ERROR = b"Seaglass reader could not complete the request.\n"


def require(condition, reason):
    if not condition:
        raise ValueError(f"Synthetic proof failed: {reason}")


def fixture(path):
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
            CREATE TABLE message (ROWID INTEGER PRIMARY KEY, text, attributedBody, date,
                date_edited, date_retracted, is_from_me, handle_id, associated_message_type);
            CREATE TABLE chat (ROWID INTEGER PRIMARY KEY, style, display_name);
            CREATE TABLE chat_message_join (chat_id, message_id);
            CREATE TABLE chat_handle_join (chat_id, handle_id);
            CREATE TABLE handle (ROWID INTEGER PRIMARY KEY, id);
            CREATE TABLE attachment (ROWID INTEGER PRIMARY KEY, filename);
            CREATE TABLE message_attachment_join (message_id, attachment_id);
            INSERT INTO handle VALUES (1, 'synthetic-handle@example.invalid');
            INSERT INTO chat VALUES (7, 45, NULL);
            INSERT INTO chat_handle_join VALUES (7, 1);
            INSERT INTO chat_message_join VALUES (7, 3);
        """)
        db.execute(
            "INSERT INTO message VALUES (3, NULL, ?, 600, NULL, NULL, 0, 1, 0)",
            (base64.b64decode(ATTRIBUTED_BODY, validate=True),),
        )


def sign(payload, build):
    receipt = {}
    for relative in (*build.NATIVE[1:], build.ENTRY):
        path = str(payload / relative)
        name = build.IDENTIFIER if relative == build.ENTRY else f"{build.IDENTIFIER}.{payload.joinpath(relative).stem}"
        build.run(["/usr/bin/codesign", "--force", "--sign", "-", "--timestamp=none", "--identifier", name, path])
        build.run(["/usr/bin/codesign", "--verify", "--strict", "--all-architectures",
                   f'-R=identifier "{name}"', path])
        details = subprocess.run(
            ["/usr/bin/codesign", "--display", "--verbose=4", path],
            check=True, capture_output=True, text=True,
        ).stderr
        receipt[relative] = {
            "sha256": build.digest(payload / relative),
            "signature": [line for line in details.splitlines() if not line.startswith("Executable=")],
        }
    return receipt


def check(checker, payload, inventory, build, *, expected=None):
    result = subprocess.run([
        "/usr/bin/python3", "-I", "-S", "-B", str(checker), "check-seaglass-payload",
        "--payload", str(payload), "--manifest", str(inventory),
        "--manifest-sha256", build.digest(inventory),
    ], capture_output=True, text=True, timeout=30)
    if expected is None:
        require(result.returncode == 0, result.stderr)
    else:
        require(result.returncode != 0 and expected in result.stderr, result.stderr)


def exercise_no_read(payload, root, build):
    entry = payload / build.ENTRY
    host = payload / "deps/reader_host.py"
    original = host.read_bytes()
    database = root / "synthetic.db"
    require(not database.exists(), "no-read fixture must not have a database")

    def invoke(**streams):
        return subprocess.run(
            [str(entry)], cwd=root, env={}, timeout=10,
            **({"input": b"", "stdout": subprocess.PIPE, "stderr": subprocess.PIPE} | streams),
        )

    def expect_witness(result):
        require((result.returncode, result.stdout, result.stderr) == (0, NO_READ_WITNESS, b""),
                f"incorrect no-read result: {result!r}")

    def expect_failure(result, reason):
        require(result.returncode == 1 and not result.stdout and result.stderr.endswith(REQUEST_ERROR), reason)

    expect_witness(invoke())
    try:
        # Exit even if a future caller catches exceptions from an unexpected import.
        host.write_bytes(b"""
import os
import sys

class NoReadTripwire:
    blocked = {"sqlite3", "_sqlite3", "grogu_seaglass_reader", "seaglass.imessage.source"}

    def find_spec(self, fullname, *args):
        if fullname in self.blocked:
            os._exit(97)

if NoReadTripwire.blocked.intersection(sys.modules):
    os._exit(97)
sys.meta_path.insert(0, NoReadTripwire())
""" + original)
        expect_witness(invoke())
        expect_failure(invoke(input=b"\n"), "whitespace produced the witness")
        # An approved request must reach the tripwire, not the dry branch.
        result = invoke(input=b'{"name":"search_messages","arguments":{}}')
        require(result.returncode == 97 and not result.stdout, "provider tripwire did not fire")

        host.write_bytes(b"raise RuntimeError('synthetic host import failure')\n")
        expect_failure(invoke(), "host import failure produced the witness")
        host.write_bytes(b"def read_request():\n    return False\n")
        expect_failure(invoke(), "unexpected host return produced the witness")
        host.write_bytes(original + b"""
class BrokenOutput:
    def flush(self):
        raise OSError("synthetic flush failure")

sys.stdout = BrokenOutput()
""")
        expect_failure(invoke(), "Python finalization failure produced the witness")
    finally:
        host.write_bytes(original)

    encodings = payload / build.STDLIB / "encodings"
    disabled = encodings.with_name("encodings.disabled")
    encodings.rename(disabled)
    try:
        expect_failure(invoke(), "Python initialization failure produced the witness")
    finally:
        disabled.rename(encodings)

    with open(os.devnull, "wb") as write_only:
        expect_failure(invoke(input=None, stdin=write_only), "stdin read error produced the witness")
    read_end, write_end = os.pipe()
    with os.fdopen(read_end, "rb") as reader, os.fdopen(write_end, "wb"):
        os.set_blocking(reader.fileno(), False)
        expect_failure(invoke(input=None, stdin=reader), "open stdin pipe produced the witness")
    read_end, write_end = os.pipe()
    os.close(read_end)
    with os.fdopen(write_end, "wb") as broken_pipe:
        result = invoke(stdout=broken_pipe)
        require(result.returncode != 0, "witness write failure returned success")
    require(not database.exists(), "no-read fixture created a database")


def exercise(fixture_entry, root):
    trap = root / "hostile"
    trap.mkdir()
    for name in ("reader_host.py", "encodings.py", "sitecustomize.py", "usercustomize.py"):
        (trap / name).write_text("raise SystemExit('unsealed startup code ran')\n")
    environment = {
        "PYTHONHOME": str(trap), "PYTHONPATH": str(trap), "PYTHONUSERBASE": str(trap),
        "PYTHONPYCACHEPREFIX": str(trap), "PYTHONEXECUTABLE": str(trap / "other-python"),
        "__PYVENV_LAUNCHER__": str(trap / "other-python"), "HOME": str(trap), "PATH": str(trap),
    }

    def invoke(path, data, *args):
        return subprocess.run(
            [str(path), *args], input=data, capture_output=True, cwd=trap, env=environment, timeout=10,
        )

    for flag in ("-c", "-m", "--help", "--synthetic-db"):
        result = invoke(fixture_entry, b"", flag)
        require(result.returncode == 2 and not result.stdout
                and result.stderr == b"Seaglass reader accepts no arguments.\n", f"accepted {flag}")

    window = {"since": "2001-01-01T00:00:00+00:00", "until": "2001-01-02T00:00:00+00:00"}
    requests = (
        ("listing", "search_messages", {**window, "limit": 1}),
        ("metadata", "search_messages", {**window, "include_text": False}),
        ("search", "search_messages", {"query": "ATTRIBUTED"}),
        ("count_messages", "count_messages", {**window, "handle": "synthetic-handle@example.invalid"}),
        ("get_conversation", "get_conversation", {"chat_id": 7, "limit": 1}),
    )
    responses = {}
    for label, name, arguments in requests:
        result = invoke(fixture_entry, json.dumps({"name": name, "arguments": arguments}).encode())
        require(result.returncode == 0 and not result.stderr, f"{label}: {result.stderr!r}")
        responses[label] = json.loads(result.stdout)

    def instant(value):
        return datetime.fromisoformat(value).timestamp()

    for label in ("listing", "metadata", "count_messages"):
        reply = responses[label]
        require(instant(reply["since"]) == TIMESTAMP - 600 and instant(reply["until"]) == TIMESTAMP + 85_800,
                f"{label} window")
    metadata = {"message_id": 3, "chat_id": 7, "ts": TIMESTAMP, "is_from_me": False,
                "handle": "synthetic-handle@example.invalid", "has_attachment": False,
                "sender": None}
    message = {**metadata, "text": "Synthetic attributed body"}
    chats = [{"chat_id": 7, "name": "synthetic-handle@example.invalid"}]
    require(responses["listing"]["messages"] == [message] and responses["listing"]["chats"] == chats
            and responses["listing"]["next_cursor"] is None, "listing page")
    require(responses["metadata"]["messages"] == [metadata], "metadata read returned text")
    require(responses["search"]["messages"] == [message] and responses["search"]["chats"] == chats
            and responses["search"]["since"] is None and responses["search"]["next_cursor"] is None, "search page")
    count = responses["count_messages"]
    require((count["total"], count["incoming"], count["outgoing"]) == (1, 1, 0), "count_messages totals")
    require(count["contact"] == {"handle": "synthetic-handle@example.invalid", "name": None},
            "count_messages contact")
    del metadata["chat_id"]
    require(responses["get_conversation"] == {
        "chat_id": 7, "name": "synthetic-handle@example.invalid", "n_messages": 1,
        "messages": [{**metadata, "text": "Synthetic attributed body", "attachment_kind": None}],
    }, "attributed-only row did not decode in get_conversation")

    invalid = (
        b" ",
        b"\0",
        b'{"name":"sync_index","arguments":{}}',
        b'{"name":"recent_messages","arguments":{}}',
        b'{"name":"search_messages","arguments":{},"database":"/not-authorized"}',
        b'{"name":"search_messages","name":"get_conversation","arguments":{}}',
        b'[' + b' ' * 16_384 + b']',
    )
    for data in invalid:
        result = invoke(fixture_entry, data)
        require(result.returncode == 1 and not result.stdout
                and result.stderr == REQUEST_ERROR, "invalid request accepted")
    invalid_arguments = (
        b'{"name":"search_messages","arguments":{"query":""}}',
        b'{"name":"search_messages","arguments":{"day":"today","since":"2001-01-01"}}',
        b'{"name":"search_messages","arguments":{"cursor":"not-a-cursor"}}',
        b'{"name":"search_messages","arguments":{"limit":51}}',
        b'{"name":"count_messages","arguments":{"limit":1}}',
    )
    for data in invalid_arguments:
        result = invoke(fixture_entry, data)
        require(result.returncode == 1 and not result.stdout
                and result.stderr == b"SEAGLASS_FAILURE:invalid-arguments\n" + REQUEST_ERROR,
                "invalid arguments missing a bounded diagnostic")
    require(len(list(trap.iterdir())) == 4, "Python wrote startup or bytecode files")
    return responses


def qualify(stage, work, src, env, checker, build, revision):
    require(os.getuid() == 501, "qualification requires the normal macOS owner UID (501)")
    payload = stage / "payload"
    check(checker, payload, stage / "manifest.json", build)
    candidate = stage / "local-ad-hoc"
    shutil.copytree(payload, candidate)
    signature = sign(candidate, build)
    inventory = stage / "local-ad-hoc-manifest.json"
    build.write(inventory, build.json_bytes(build.manifest(candidate, revision)))
    check(checker, candidate, inventory, build)
    candidate_links = build.native_receipt(candidate)
    require(candidate_links == build.native_receipt(payload), "signing changed native linkage")

    proof_root = work / "synthetic-proof"
    fixture_payload = proof_root / "payload"
    shutil.copytree(candidate, fixture_payload)
    build.compile_entry(src, fixture_payload, env, synthetic=True)
    sign(fixture_payload, build)
    exercise_no_read(fixture_payload, proof_root, build)
    fixture(proof_root / "synthetic.db")
    before = build.manifest(fixture_payload, revision)
    database_sha = build.digest(proof_root / "synthetic.db")
    responses = exercise(fixture_payload / build.ENTRY, proof_root)
    require(before == build.manifest(fixture_payload, revision), "reader changed its own payload")
    require(database_sha == build.digest(proof_root / "synthetic.db"), "synthetic database changed")

    # Tamper only with the disposable copy and check it against the original signed inventory.
    shutil.copyfile(candidate / build.ENTRY, fixture_payload / build.ENTRY)
    tampered = fixture_payload / "deps/grogu_seaglass_reader.py"
    with tampered.open("ab") as stream:
        stream.write(b"\n# modified after review\n")
    check(checker, fixture_payload, inventory, build, expected="payload digest mismatch")
    shutil.copyfile(candidate / tampered.relative_to(fixture_payload), tampered)
    (fixture_payload / "deps/unpinned.py").touch()
    check(checker, fixture_payload, inventory, build, expected="Unpinned Seaglass payload path")
    build.write(stage / "proof.json", build.json_bytes({
        "unsignedManifestSha256": build.digest(stage / "manifest.json"),
        "unsignedArchiveSha256": build.digest(stage / "seaglass-reader-unsigned.tar.gz"),
        "adHocManifestSha256": build.digest(inventory),
        "nativeLinkage": candidate_links,
        "adHocSignatures": signature,
        "syntheticResponses": responses,
        "noReadWitness": {"exitCode": 0, "stdout": NO_READ_WITNESS.decode("ascii"), "stderr": ""},
        "negativeCases": ["flags", "hostile environment and working directory", "unknown tool",
                          "database override", "duplicate fields", "oversize frame", "text request",
                          "nonempty dry input", "provider import tripwire", "host import failure",
                          "unexpected host return", "Python initialization failure",
                          "Python finalization failure", "stdin read failure", "open stdin pipe",
                          "stdout write failure",
                          "modified file", "extra file"],
    }))
    print(f"{build.digest(inventory)}  {inventory.name}")
