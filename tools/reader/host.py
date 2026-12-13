import json
import sys


def _unique_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError("Duplicate JSON field.")
        fields[key] = value
    return fields


def read_request():
    limit = 16_384
    data = sys.stdin.buffer.read(limit + 1)
    if data == b"":
        return None
    if not data or len(data) > limit:
        raise ValueError("Invalid request size.")
    request = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_fields)
    if (
        type(request) is not dict
        or request.keys() != {"name", "arguments"}
        or request["name"] not in ("recent_messages", "count_messages", "search_messages", "get_conversation")
        or type(request["arguments"]) is not dict
    ):
        raise ValueError("Invalid reader request.")
    return request


def dispatch(database, request):
    from contextlib import closing
    from pathlib import Path
    import sqlite3

    from grogu_seaglass_reader import read
    from seaglass.imessage.source import SchemaDriftError, connect_readonly

    try:
        with closing(connect_readonly(Path(database))) as connection:
            response = read(connection, request["name"], request["arguments"])
    except (PermissionError, SchemaDriftError, sqlite3.Error, ValueError) as error:
        if isinstance(error, PermissionError):
            reason = "database-permission"
        elif isinstance(error, SchemaDriftError):
            reason = "database-schema"
        elif isinstance(error, sqlite3.Error):
            primary = getattr(error, "sqlite_errorcode", 0) & 0xFF
            if primary in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                reason = "database-locked"
            elif primary in (sqlite3.SQLITE_PERM, sqlite3.SQLITE_AUTH):
                reason = "database-permission"
            elif primary == sqlite3.SQLITE_CANTOPEN:
                reason = "database-open"
            else:
                reason = "database-query"
        else:
            reason = "invalid-arguments"
        print(f"SEAGLASS_FAILURE:{reason}", file=sys.stderr, flush=True)
        raise
    sys.stdout.buffer.write(json.dumps(response, allow_nan=False, separators=(",", ":")).encode() + b"\n")
    sys.stdout.buffer.flush()
