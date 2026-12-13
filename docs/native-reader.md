# Build the native Seaglass reader

The reader is a separate executable for the owner's personal assistant. It returns message text, sender handles with their Contacts names, chat names, and message counts to the owner's chosen assistant.
The build produces an unsigned archive for the release lead. It does not install anything or request Full Disk Access.

## Prepare the offline inputs

An input lock lists the exact source files and their SHA-256 digests. A digest identifies the bytes in a file.
Use the reviewed [input lock](../tools/reader/inputs.json). Take its digest from the release review.
Use a Seaglass checkout that contains the `sourceRevision` commit in the lock.
Use Xcode 26.6 (17F113) at `/Applications/Xcode.app` on Apple Silicon. The lock lists the required macOS SDK and compiler.

1. Copy the lock to a private input directory.
2. Save each archive, wheel, and signature from the lock beside that copy.
3. Use `git show` at `backendRevision` to save `grogu/protected/seaglass-reader/reader.py` as `reader.py` beside the lock.
4. Make sure that the [Python publisher signature](https://www.python.org/downloads/metadata/sigstore/) matches `thomas@python.org` and `https://accounts.google.com`.
5. Make sure that the SQLite archive matches the publisher's SHA3-256 digest, `92281c86e2957f9b9305890f9ac04204caa7b677cc868dc326d942689df28e30`.

The build uses headers from the pinned CPython and SQLite archives. It links SQLite into the `_sqlite3` extension and disables SQLite extension loading.
`tools/build_reader.py` fixes the compiler flags, the native module list, and the allowed library paths.
The dispatcher does not import MCP or Pydantic. The payload includes their two pinned entry files only because the backend inventory check requires them.

## Build and inspect the unsigned archive

Set `G_INPUTS_LOCK` to the absolute path of the copied lock. Set `G_STAGE` to an existing, empty directory that you own with mode `0700`. Use an absolute path without spaces.
Run this command from the Seaglass checkout without `sudo`. The command does not download inputs.

```sh
/usr/bin/python3 -I -S -B tools/build_reader.py --inputs-lock "$G_INPUTS_LOCK" --stage "$G_STAGE"
```

The stage contains `payload/`, `manifest.json`, `seaglass-reader-unsigned.tar.gz`, and `native-unsigned.json`.
The manifest lists the digest of each payload file. The build prints the manifest and archive digests.
The native receipt lists the architecture, minimum macOS version, and linked libraries for each native file.

Use the checker from a separate `Bokanovskii/grogu-openclaw` checkout at the pinned backend revision or later.
Set `G_REVIEWED_SEAGLASS_MANIFEST_SHA256` to the digest from the release review, not one supplied with the candidate.
Run this command from that backend checkout:

```sh
/usr/bin/python3 -I -S -B grogu/deploy/personal-reader-build.py check-seaglass-payload \
  --payload "$G_STAGE/payload" --manifest "$G_STAGE/manifest.json" \
  --manifest-sha256 "$G_REVIEWED_SEAGLASS_MANIFEST_SHA256"
```

## Run the synthetic proof

Use a second empty private stage. Run the same build command with `--proof-checker` and the absolute path to the pinned backend checker.
This option makes a local ad-hoc signed copy. An ad-hoc signature identifies bytes but does not identify a publisher.
The proof runs both tools against a generated SQLite database. The test binary uses that database instead of the owner's database.
Before it creates the database, the proof runs the empty-input launch. It blocks SQLite and provider imports and tests startup, shutdown, and stream failures.
Compare the two unsigned manifest and archive digests. Read `proof.json` for the synthetic responses and the signed file digests.

Keep the ad-hoc copy on the build Mac. It does not qualify as a release or prove that macOS will grant access to Messages.
Give the release lead the unsigned archive and the independently reviewed digests. The release lead signs all native code and qualifies macOS privacy permissions.

## Reader interface

The executable accepts no launch arguments. For a read, it opens only `Library/Messages/chat.db` under the home directory of macOS user 501.
The caller supplies one UTF-8 JSON object on standard input and closes the stream. The reader accepts up to 16,384 bytes.
Use `name` for `recent_messages`, `count_messages`, `search_messages`, or `get_conversation`, and `arguments` for the tool's arguments.
The first three accept a time window: `day` (a calendar day in local time), or `since` and `until`. The window defaults to the last 24 hours.
To read the next page, pass the reply's `next_cursor` back as `cursor` with the same window. Pages are not a snapshot: an edit between pages can move a message.
The reader returns one JSON response or a fixed error without database paths or private content.
On exit 1, the dispatcher can write one `SEAGLASS_FAILURE:<code>` line before
the fixed native error. The code is `database-open`, `database-permission`,
`database-locked`, `database-schema`, `database-query`, or `invalid-arguments`.
The absence of this line does not identify a database failure.
The caller must make sure that the payload matches the reviewed inventory before launch. The reader does not authenticate its own files.
The caller must launch the released executable with an empty environment. The local proof covers Python startup variables, not dynamic loader overrides.

For a no-read launch, close standard input without writing any bytes. The executable starts and shuts down Python without resolving the database path or importing SQLite or the message provider.
Accept the launch only when the executable exits with code `0`, standard output is exactly `SEAGLASS_NO_READ_V1\n` (one ASCII line ending in LF), and standard error is empty.
The status and outputs do not confirm that the caller retired the launch. The caller must confirm retirement separately.
Nonempty input uses the JSON request interface and cannot produce the no-read response.
