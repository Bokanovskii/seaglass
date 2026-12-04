"""Local qualification. Only the separate fixture executable runs a valid request."""

import base64
from contextlib import closing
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


def require(condition, reason):
    if not condition:
        raise ValueError(f"Synthetic proof failed: {reason}")


def fixture(path):
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
            CREATE TABLE message (ROWID INTEGER PRIMARY KEY, text, attributedBody, date,
                date_edited, date_retracted, is_from_me, handle_id, associated_message_type);
            CREATE TABLE chat (ROWID INTEGER PRIMARY KEY, style);
            CREATE TABLE chat_message_join (chat_id, message_id);
            CREATE TABLE chat_handle_join (chat_id, handle_id);
            CREATE TABLE handle (ROWID INTEGER PRIMARY KEY, id);
            CREATE TABLE attachment (ROWID INTEGER PRIMARY KEY, filename);
            CREATE TABLE message_attachment_join (message_id, attachment_id);
            INSERT INTO handle VALUES (1, 'synthetic-handle@example.invalid');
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

    requests = {
        "recent_messages": {"since_ts": TIMESTAMP, "before_ts": TIMESTAMP, "limit": 1},
        "get_conversation": {"chat_id": 7, "limit": 1},
    }
    responses = {}
    for name, arguments in requests.items():
        result = invoke(fixture_entry, json.dumps({"name": name, "arguments": arguments}).encode())
        require(result.returncode == 0 and not result.stderr, f"{name}: {result.stderr!r}")
        responses[name] = json.loads(result.stdout)
    common = {"message_id": 3, "ts": TIMESTAMP, "is_from_me": False, "sender": None, "has_attachment": False}
    recent = responses["recent_messages"]
    require(recent["messages"] == [{**common, "chat_id": 7}]
            and recent["has_more"] is False and recent["next_offset"] is None, "recent_messages metadata")
    require(responses["get_conversation"] == {
        "chat_id": 7, "n_messages": 1, "messages": [{**common, "text": None, "attachment_kind": None}],
    }, "attributed-only row did not decode, or conversation disclosed private fields")

    invalid = (
        b'{"name":"search_messages","arguments":{}}',
        b'{"name":"recent_messages","arguments":{},"database":"/not-authorized"}',
        b'{"name":"recent_messages","name":"get_conversation","arguments":{}}',
        b'[' + b' ' * 16_384 + b']',
    )
    for data in invalid:
        result = invoke(fixture_entry, data)
        require(result.returncode == 1 and not result.stdout
                and result.stderr == b"Seaglass reader could not complete the request.\n", "invalid request accepted")
    result = invoke(fixture_entry, b'{"name":"recent_messages","arguments":{"include_text":true}}')
    require(result.returncode == 1 and not result.stdout, "message text was requested successfully")
    require(len(list(trap.iterdir())) == 4, "Python wrote startup or bytecode files")
    return responses


def qualify(stage, work, src, env, checker, build):
    require(os.getuid() == 501, "qualification requires the normal macOS owner UID (501)")
    payload = stage / "payload"
    check(checker, payload, stage / "manifest.json", build)
    candidate = stage / "local-ad-hoc"
    shutil.copytree(payload, candidate)
    signature = sign(candidate, build)
    inventory = stage / "local-ad-hoc-manifest.json"
    build.write(inventory, build.json_bytes(build.manifest(candidate)))
    check(checker, candidate, inventory, build)
    candidate_links = build.native_receipt(candidate)
    require(candidate_links == build.native_receipt(payload), "signing changed native linkage")

    proof_root = work / "synthetic-proof"
    fixture_payload = proof_root / "payload"
    shutil.copytree(candidate, fixture_payload)
    build.compile_entry(src, fixture_payload, env, synthetic=True)
    sign(fixture_payload, build)
    fixture(proof_root / "synthetic.db")
    before = build.manifest(fixture_payload)
    database_sha = build.digest(proof_root / "synthetic.db")
    responses = exercise(fixture_payload / build.ENTRY, proof_root)
    require(before == build.manifest(fixture_payload), "reader changed its own payload")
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
        "negativeCases": ["flags", "hostile environment and working directory", "unknown tool",
                          "database override", "duplicate fields", "oversize frame", "text request",
                          "modified file", "extra file"],
    }))
    print(f"{build.digest(inventory)}  {inventory.name}")
