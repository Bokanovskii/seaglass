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

    from grogu_seaglass_reader import read
    from seaglass.imessage.source import connect_readonly

    with closing(connect_readonly(Path(database))) as connection:
        response = read(connection, request["name"], request["arguments"])
    sys.stdout.buffer.write(json.dumps(response, allow_nan=False, separators=(",", ":")).encode() + b"\n")
    sys.stdout.buffer.flush()
