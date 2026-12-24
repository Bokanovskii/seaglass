#!/usr/bin/python3
"""Build the sealed, unsigned Seaglass reader without fetching anything."""

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import plistlib
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import zipfile


HERE = Path(__file__).resolve().parent
REPO = HERE.parent
IDENTIFIER = "ai.grogu.seaglass-reader"
PYTHON = "3.13"
PYTHON_SOURCE = f"Python-{PYTHON}.18"
STDLIB = f"lib/python{PYTHON}"
DYLIB = f"libpython{PYTHON}.dylib"
ENTRY = f"bin/{IDENTIFIER}"
EXTENSION = f"{STDLIB}/lib-dynload/_sqlite3.so"
NATIVE = (ENTRY, f"lib/{DYLIB}", EXTENSION)
INPUT_FILES = {
    f"{PYTHON_SOURCE}.tar.xz", f"{PYTHON_SOURCE}.tar.xz.sigstore",
    "sqlite-amalgamation-3540100.zip", "pytypedstream-0.1.0-py3-none-any.whl",
}
SYSTEM_LIBRARIES = {"/usr/lib/libSystem.B.dylib"}
CORE_FOUNDATION = "/System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation"
STATIC_MODULES = {
    "_bisect", "_contextvars", "_datetime", "_json", "_opcode", "_random", "_struct",
    "binascii", "math", "unicodedata",
}
TOOL_ENV = {"PATH": "/usr/bin:/bin", "DEVELOPER_DIR": "/Applications/Xcode.app/Contents/Developer"}
SEAGLASS_FILES = (
    "seaglass/__init__.py",
    "seaglass/imessage/__init__.py",
    "seaglass/imessage/attributedbody.py",
    "seaglass/imessage/conversation.py",
    "seaglass/imessage/source.py",
    "seaglass/imessage/window.py",
)
READER_MODULES = {
    "tools/reader/dispatcher.py": "grogu_seaglass_reader.py",
    "tools/reader/host.py": "reader_host.py",
}
NATIVE_SOURCES = ("entry.c", "Info.plist", "proof.py")
SOURCE_PATHS = (
    *SEAGLASS_FILES, *READER_MODULES, "LICENSE", "tools/build_reader.py", "tools/reader/inputs.json",
    *(f"tools/reader/{name}" for name in NATIVE_SOURCES),
)
GIT_ENV = {**TOOL_ENV, "GIT_NO_LAZY_FETCH": "1"}


def checked_source_revision(repo=REPO):
    head = output(["/usr/bin/git", "rev-parse", "--verify", "HEAD^{commit}"], cwd=repo, env=GIT_ENV)
    dirty = output(
        ["/usr/bin/git", "--no-optional-locks", "status", "--porcelain",
         "--untracked-files=all", "--ignored=matching", "--", *SOURCE_PATHS],
        cwd=repo, env=GIT_ENV,
    )
    if dirty:
        raise ValueError(f"Commit or remove changes to reader build inputs:\n{dirty}")
    tracked = output(
        ["/usr/bin/git", "ls-tree", "-r", "--name-only", head, "--", *SOURCE_PATHS],
        cwd=repo, env=GIT_ENV,
    )
    missing = set(SOURCE_PATHS) - set(tracked.splitlines())
    if missing:
        raise ValueError(f"Reader inputs missing from HEAD: {', '.join(sorted(missing))}")
    return head


def source_blob(revision, name):
    return subprocess.check_output(
        ["/usr/bin/git", "cat-file", "blob", f"{revision}:{name}"], cwd=REPO, env=GIT_ENV,
    )


def digest(path):
    with path.open("rb") as stream:
        checksum = hashlib.sha256()
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(data)
    return checksum.hexdigest()


def output(command, **kwargs):
    return subprocess.check_output(command, text=True, **kwargs).strip()


def run(command, **kwargs):
    subprocess.run(command, check=True, **kwargs)


def xcrun(*args):
    return output(["/usr/bin/xcrun", *args], env=TOOL_ENV)


def environment(work, lock):
    if sys.platform != "darwin" or platform.machine() != "arm64" or os.getuid() == 0:
        raise ValueError("Build as an unprivileged user on Apple Silicon.")
    sdk = Path(xcrun("--sdk", "macosx", "--show-sdk-path"))
    sdk_info = plistlib.loads((sdk / "SDKSettings.plist").read_bytes())
    pins = lock["toolchain"]
    if (
        output(["/usr/bin/xcodebuild", "-version"], env=TOOL_ENV) != pins["xcode"]
        or sdk_info["Version"] != pins["sdk"]
        or xcrun("--sdk", "macosx", "--show-sdk-build-version") != pins["sdkBuild"]
        or pins["target"] != "arm64-apple-macosx14.0"
    ):
        raise ValueError("Xcode or SDK does not match the reviewed toolchain.")

    tools = {name: xcrun("--find", name.lower()) for name in ("AR", "NM", "RANLIB", "STRIP")}
    tools["CC"] = xcrun("--find", "clang")
    if output([tools["CC"], "--version"], env=TOOL_ENV).splitlines()[0] != pins["clang"]:
        raise ValueError("Clang does not match the reviewed toolchain.")
    (work / "home").mkdir()
    return {
        **tools,
        **TOOL_ENV,
        "HOME": str(work / "home"),
        "LC_ALL": "C",
        "TZ": "UTC",
        "SOURCE_DATE_EPOCH": "1796003352",
        "ZERO_AR_DATE": "1",
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "GIT_NO_LAZY_FETCH": "1",
        "MACOSX_DEPLOYMENT_TARGET": "14.0",
        "SDKROOT": str(sdk),
        "CFLAGS": f"-O2 -g0 -arch arm64 -ffile-prefix-map={work}=/seaglass-build",
        "LDFLAGS": "-arch arm64",
        "CONFIG_SITE": "/dev/null",
    }


def write(path, data, executable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)
    path.chmod(0o755 if executable else 0o644)


def build_python(work, inputs, env):
    with tarfile.open(inputs / f"{PYTHON_SOURCE}.tar.xz") as archive:
        for member in archive:
            parts = Path(member.name).parts
            if not parts or parts[0] != PYTHON_SOURCE or ".." in parts:
                raise ValueError("Unexpected path in CPython archive.")
            if not (member.isdir() or member.isfile()):
                raise ValueError("Unexpected link or special file in CPython archive.")
            archive.extract(member, work)
    src = work / PYTHON_SOURCE
    with zipfile.ZipFile(inputs / "sqlite-amalgamation-3540100.zip") as archive:
        for name in ("sqlite3.c", "sqlite3.h"):
            write(src / "sqlite" / name, archive.read(f"sqlite-amalgamation-3540100/{name}"))
    run([
        env["CC"], "-target", "arm64-apple-macosx14.0", "-isysroot", env["SDKROOT"],
        "-O2", "-g0", "-DSQLITE_OMIT_LOAD_EXTENSION", "-DSQLITE_DQS=0",
        "-c", "sqlite/sqlite3.c", "-o", "sqlite/sqlite3.o",
    ], cwd=src, env=env)
    run([env["AR"], "rcs", "sqlite/libsqlite3.a", "sqlite/sqlite3.o"], cwd=src, env=env)

    setup = src / "Modules/Setup.stdlib.in"
    modules = {}
    for line in setup.read_text().splitlines():
        match = re.match(r"^@MODULE_[A-Z0-9_]+_TRUE@(\S+) ", line)
        if match:
            modules[match[1]] = line
    setup.write_text(
        "*static*\n" + "\n".join(modules[name] for name in sorted(STATIC_MODULES))
        + "\n*shared*\n" + modules["_sqlite3"] + "\n"
    )
    makefile = src / "Makefile.pre.in"
    old = "-install_name,$(prefix)/lib/libpython$(LDVERSION).dylib"
    makefile_text = makefile.read_text()
    if makefile_text.count(old) != 1:
        raise ValueError("Unrecognized CPython library install name.")
    makefile.write_text(makefile_text.replace(old, "-install_name,@rpath/libpython$(LDVERSION).dylib"))
    build_env = {
        **env,
        "LIBSQLITE3_CFLAGS": "-I./sqlite -DSQLITE_OMIT_LOAD_EXTENSION",
        "LIBSQLITE3_LIBS": "sqlite/libsqlite3.a",
        "LDFLAGS": env["LDFLAGS"] + " -Wl,-rpath,@loader_path",
    }
    run([
        "/bin/sh", "configure", "--prefix=/seaglass-reader", "--enable-shared",
        "--without-ensurepip", "--with-pkg-config=no", "--without-readline",
        "--without-system-expat", "--without-system-libmpdec", "--without-dtrace",
    ], cwd=src, env=build_env)
    run(["/usr/bin/make", "-j4", "sharedmods"], cwd=src, env=build_env)
    return src


def compile_entry(src, payload, env, *, synthetic=False):
    entry = payload / ENTRY
    reader = src / "seaglass-reader"
    entry.parent.mkdir(parents=True, exist_ok=True)
    run([
        env["CC"], "-target", "arm64-apple-macosx14.0", "-isysroot", env["SDKROOT"],
        "-O2", "-g0", "-Wall", "-Wextra", "-Werror",
        "-Wl,-rpath,@loader_path/../lib",
        "-Wl,-sectcreate,__TEXT,__info_plist," + str(reader / "Info.plist"),
        *(["-DSEAGLASS_SYNTHETIC_PROOF"] if synthetic else []),
        "-I", str(src), "-I", str(src / "Include"),
        str(reader / "entry.c"), str(payload / "lib" / DYLIB), "-o", str(entry),
    ], env=env)
    entry.chmod(0o755)


def wheel_files(wheel, payload, keep):
    count = 0
    with zipfile.ZipFile(wheel) as archive:
        for name in archive.namelist():
            path = Path(name)
            if not name or path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Unexpected wheel path in {wheel.name}.")
            dest = keep(name)
            if dest:
                write(payload / "deps" / dest, archive.read(name))
                count += 1
    if not count:
        raise ValueError(f"No reviewed files in {wheel.name}.")


def stage_files(payload, src, inputs, env, revision):
    for path in sorted((src / "Lib").rglob("*.py")):
        relative = path.relative_to(src / "Lib")
        if set(relative.parts) & {"test", "tests", "ensurepip", "idlelib", "tkinter", "turtledemo"}:
            continue
        write(payload / STDLIB / relative, path.read_bytes())
    write(payload / STDLIB / "LICENSE.txt", (src / "LICENSE").read_bytes())
    write(payload / "lib" / DYLIB, (src / DYLIB).read_bytes())
    extension, = (src / "Modules").glob("_sqlite3.*.so")
    write(payload / EXTENSION, extension.read_bytes())
    for name in NATIVE_SOURCES:
        write(src / "seaglass-reader" / name, source_blob(revision, f"tools/reader/{name}"))
    compile_entry(src, payload, env)

    for name in (*SEAGLASS_FILES, "LICENSE"):
        write(payload / "deps" / ("licenses/seaglass.txt" if name == "LICENSE" else name),
              source_blob(revision, name))
    for source, target in READER_MODULES.items():
        write(payload / "deps" / target, source_blob(revision, source))

    wheel_files(
        inputs / "pytypedstream-0.1.0-py3-none-any.whl", payload,
        lambda name: name if name.startswith("typedstream/") and name.endswith(".py")
        and name != "typedstream/__main__.py"
        else f"licenses/pytypedstream-{Path(name).name}" if ".dist-info/COPYING" in name else None,
    )


def native_receipt(payload):
    tools = {name: xcrun("--find", name) for name in ("lipo", "otool", "vtool")}
    receipt = {}
    for name in NATIVE:
        path = str(payload / name)
        arch = output([tools["lipo"], "-archs", path])
        build = output([tools["vtool"], "-show-build", path])
        load = output([tools["otool"], "-l", path])
        versions = re.findall(r"^\s*minos (\S+)$", build, re.MULTILINE)
        rpaths = re.findall(r"cmd LC_RPATH\n\s*cmdsize \d+\n\s*path (\S+) ", load)
        links = [
            line.strip().split(" (compatibility", 1)[0]
            for line in output([tools["otool"], "-L", path]).splitlines()[1:]
        ]
        sealed = f"@rpath/{DYLIB}"
        allowed = SYSTEM_LIBRARIES | {sealed}
        if name == f"lib/{DYLIB}":
            allowed.add(CORE_FOUNDATION)
        if arch != "arm64" or versions not in (["14.0"], ["14.0.0"]) or "platform MACOS" not in build:
            raise ValueError(f"Unexpected architecture or deployment target: {name}")
        if name == ENTRY:
            if rpaths != ["@loader_path/../lib"] or sealed not in links:
                raise ValueError("The native entry must link only to its sealed runtime and system libraries.")
        elif rpaths not in ([], ["@loader_path"]):
            raise ValueError(f"Unexpected runtime search path: {name}")
        if set(links) - allowed:
            raise ValueError(f"Unexpected library for {name}: {set(links) - allowed}")
        receipt[name] = {"arch": arch, "deployment": versions[0], "links": links, "rpaths": rpaths}
    return receipt


def manifest(payload, revision):
    return {
        "sourceRevision": revision,
        "pythonVersion": PYTHON,
        "files": {
            path.relative_to(payload).as_posix(): digest(path)
            for path in sorted(payload.rglob("*")) if path.is_file()
        },
    }


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def pack(payload, target):
    with target.open("xb") as stream, gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as zipped:
        with tarfile.open(mode="w", fileobj=zipped, format=tarfile.USTAR_FORMAT) as archive:
            for path in (payload, *sorted(payload.rglob("*"))):
                entry = archive.gettarinfo(str(path), arcname=(Path("payload") / path.relative_to(payload)).as_posix())
                entry.uid = entry.gid = entry.mtime = 0
                entry.uname = entry.gname = ""
                if entry.isfile():
                    with path.open("rb") as file:
                        archive.addfile(entry, file)
                elif entry.isdir():
                    archive.addfile(entry)
                else:
                    raise ValueError(f"Unexpected archive entry: {entry.name}")


def remove_signatures(payload):
    for name in NATIVE:
        path = payload / name
        run(["/usr/bin/codesign", "--remove-signature", str(path)])
        load = output([xcrun("--find", "otool"), "-l", str(path)])
        if "LC_CODE_SIGNATURE" in load:
            raise ValueError(f"Expected unsigned native code: {name}")


def run_proof(stage, work, src, env, checker, revision):
    module_spec = importlib.util.spec_from_file_location("reader_proof", src / "seaglass-reader/proof.py")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    module.qualify(stage, work, src, env, checker, sys.modules[__name__], revision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-lock", type=Path, required=True)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--proof-checker", type=Path, help="qualify a host-only candidate with this backend checker")
    args = parser.parse_args()
    stage = args.stage
    if (
        not re.fullmatch(r"/[A-Za-z0-9._/-]+", str(stage)) or stage.resolve(strict=True) != stage
        or not stage.is_dir() or stat.S_IMODE(stage.stat().st_mode) != 0o700
        or stage.stat().st_uid != os.getuid() or any(stage.iterdir())
    ):
        raise ValueError("Use an existing, empty, canonical absolute 0700 staging directory that you own.")
    inputs = args.inputs_lock.resolve(strict=True).parent
    lock = json.loads(args.inputs_lock.read_bytes())
    if lock.keys() != {"toolchain", "inputs"} or lock["inputs"].keys() != INPUT_FILES:
        raise ValueError("Input lock does not match the reviewed toolchain and input set.")
    revision = checked_source_revision()
    for name, pin in lock["inputs"].items():
        if digest(inputs / name) != pin["sha256"]:
            raise ValueError(f"Input digest mismatch: {name}")

    os.umask(0o022)
    with tempfile.TemporaryDirectory(prefix="reader-build-", dir=stage) as temporary:
        work = Path(temporary)
        env = environment(work, lock)
        src = build_python(work, inputs, env)
        payload = work / "payload"
        payload.mkdir(mode=0o700)
        stage_files(payload, src, inputs, env, revision)
        remove_signatures(payload)
        receipt = native_receipt(payload)
        write(work / "manifest.json", json_bytes(manifest(payload, revision)))
        pack(payload, work / "seaglass-reader-unsigned.tar.gz")
        write(work / "native-unsigned.json", json_bytes(receipt))
        for name in ("payload", "manifest.json", "seaglass-reader-unsigned.tar.gz", "native-unsigned.json"):
            (work / name).rename(stage / name)
        if args.proof_checker:
            run_proof(stage, work, src, env, args.proof_checker.resolve(strict=True), revision)
    for name in ("manifest.json", "seaglass-reader-unsigned.tar.gz"):
        print(f"{digest(stage / name)}  {name}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Reader build failed: {error}")
