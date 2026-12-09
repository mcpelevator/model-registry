#!/usr/bin/env python3
"""Build, sign, verify and test the mcpelevator model registry.

Subcommands:
  validate      check entries/, withdrawn.json and (if present) registry.json against the schema
  check-model   download each model, verify size and SHA-256, run it in the pinned llama.cpp
                engine and run the tool-calling check; writes a JSON report
  build         assemble registry.json from entries/ and a passing check report
  keygen        make an Ed25519 key pair (private key stays with the maintainer)
  sign          sign registry.json with the maintainer's private key
  verify        verify registry.json's signature, sequence and expiry
  pin-engine    pin a llama.cpp release's prebuilt Linux CPU assets into engine.json

Only the standard library plus `cryptography` and `jsonschema` (requirements.txt).
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = ROOT / "schema" / "registry.schema.json"
ENTRIES_DIR = ROOT / "entries"
WITHDRAWN_PATH = ROOT / "withdrawn.json"
REGISTRY_PATH = ROOT / "registry.json"
SIGNATURE_PATH = ROOT / "registry.json.sig"
PUBLIC_KEY_PATH = ROOT / "keys" / "registry.pub"
ENGINE_PATH = ROOT / "engine.json"

SCHEMA_VERSION = 1
DEFAULT_LIFETIME_DAYS = 90
ARCHES = ("x64", "arm64")
ENGINE_ASSET = re.compile(r"^llama-b(\d+)-bin-ubuntu-(x64|arm64)\.zip$")
LLAMA_CPP_REPO = "ggml-org/llama.cpp"
CHUNK = 1 << 20


class ToolError(Exception):
    """A failure with a message meant for the person running the tool."""


# ---------------------------------------------------------------- helpers


def now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0)


def iso(t: dt.datetime) -> str:
    return t.isoformat().replace("+00:00", "Z")


def parse_iso(value: str) -> dt.datetime:
    return dt.datetime.fromisoformat(value.replace("Z", "+00:00"))


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ToolError(f"{path.relative_to(ROOT)} is missing") from None
    except json.JSONDecodeError as exc:
        raise ToolError(f"{path.relative_to(ROOT)} is not valid JSON: {exc}") from None


def dump_json(data: Any) -> bytes:
    """The one serialization the signature covers: stable keys, two-space indent, LF."""
    return (json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()


def schema_validator(definition: str | None = None):
    import jsonschema

    schema = load_json(SCHEMA_PATH)
    if definition is not None:
        schema = {"$schema": schema["$schema"], "$defs": schema["$defs"],
                  "$ref": f"#/$defs/{definition}"}
    return jsonschema.Draft202012Validator(
        schema, format_checker=jsonschema.Draft202012Validator.FORMAT_CHECKER)


def schema_errors(validator, data: Any, label: str) -> list[str]:
    return [f"{label}: {'/'.join(map(str, e.absolute_path)) or '(root)'}: {e.message}"
            for e in sorted(validator.iter_errors(data), key=lambda e: list(e.absolute_path))]


def load_entries() -> list[dict[str, Any]]:
    return [load_json(p) for p in sorted(ENTRIES_DIR.glob("*.json"))]


def entry_errors(entries: list[dict[str, Any]], paths: list[Path]) -> list[str]:
    validator = schema_validator("entry")
    errors: list[str] = []
    seen_ids: dict[str, str] = {}
    seen_hashes: dict[str, str] = {}
    for entry, path in zip(entries, paths):
        label = str(path.relative_to(ROOT))
        found = schema_errors(validator, entry, label)
        errors += found
        if found:
            continue
        if path.stem != entry["id"]:
            errors.append(f"{label}: file name must be the entry id ({entry['id']}.json)")
        if entry["default_context"] > entry["context_length"]:
            errors.append(f"{label}: default_context is larger than context_length")
        for key, seen in (("id", seen_ids), ("sha256", seen_hashes)):
            if entry[key] in seen:
                errors.append(f"{label}: {key} also used by {seen[entry[key]]}")
            seen[entry[key]] = label
    return errors


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, dest: Path, *, size: int | None, sha256: str,
             headers: dict[str, str] | None = None) -> Path:
    """Fetch url into dest, verifying size and SHA-256 before the file takes its name."""
    if dest.exists() and (size is None or dest.stat().st_size == size) \
            and sha256_file(dest) == sha256:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "model-registry-check",
                                                   **(headers or {})})
    digest = hashlib.sha256()
    received = 0
    print(f"  downloading {url}", flush=True)
    with urllib.request.urlopen(request, timeout=60) as response, part.open("wb") as out:
        while block := response.read(CHUNK):
            out.write(block)
            digest.update(block)
            received += len(block)
    if size is not None and received != size:
        part.unlink(missing_ok=True)
        raise ToolError(f"{url}: got {received} bytes, expected {size}")
    if digest.hexdigest() != sha256:
        part.unlink(missing_ok=True)
        raise ToolError(f"{url}: SHA-256 {digest.hexdigest()} does not match {sha256}")
    part.replace(dest)
    return dest


# ---------------------------------------------------------------- validate


def cmd_validate(_: argparse.Namespace) -> None:
    paths = sorted(ENTRIES_DIR.glob("*.json"))
    entries = [load_json(p) for p in paths]
    errors = entry_errors(entries, paths)
    withdrawn = load_json(WITHDRAWN_PATH)
    if not isinstance(withdrawn, list):
        errors.append("withdrawn.json: must be a list")
    else:
        validator = schema_validator("withdrawal")
        for i, item in enumerate(withdrawn):
            errors += schema_errors(validator, item, f"withdrawn.json[{i}]")
        listed = {e.get("sha256") for e in entries}
        for item in withdrawn:
            if isinstance(item, dict) and item.get("sha256") in listed:
                errors.append(f"withdrawn.json: {item.get('id')} is withdrawn but still in entries/")
    if REGISTRY_PATH.exists():
        errors += schema_errors(schema_validator(), load_json(REGISTRY_PATH), "registry.json")
    if errors:
        raise ToolError("\n".join(errors))
    print(f"ok: {len(entries)} entries, {len(withdrawn)} withdrawn"
          + (", registry.json valid" if REGISTRY_PATH.exists() else ""))


# ---------------------------------------------------------------- engine


def github_api(path: str) -> Any:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "model-registry"}
    if token := os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(f"https://api.github.com/{path}", headers=headers)
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def cmd_pin_engine(args: argparse.Namespace) -> None:
    release = github_api(f"repos/{LLAMA_CPP_REPO}/releases/"
                         + (f"tags/{args.tag}" if args.tag else "latest"))
    tag = release["tag_name"]
    assets: dict[str, dict[str, Any]] = {}
    build = None
    with tempfile.TemporaryDirectory() as tmp:
        for asset in release["assets"]:
            match = ENGINE_ASSET.match(asset["name"])
            if not match:
                continue
            build, arch = int(match.group(1)), match.group(2)
            # Hash the bytes we fetched; a published digest is only cross-checked.
            path = Path(tmp) / asset["name"]
            request = urllib.request.Request(asset["browser_download_url"],
                                             headers={"User-Agent": "model-registry"})
            with urllib.request.urlopen(request, timeout=300) as response, path.open("wb") as out:
                shutil.copyfileobj(response, out, CHUNK)
            digest = sha256_file(path)
            published = (asset.get("digest") or "").removeprefix("sha256:")
            if published and published != digest:
                raise ToolError(f"{asset['name']}: downloaded SHA-256 {digest} "
                                f"differs from the published {published}")
            assets[arch] = {"name": asset["name"], "url": asset["browser_download_url"],
                            "size_bytes": path.stat().st_size, "sha256": digest}
    if not assets or build is None:
        raise ToolError(f"{tag}: no prebuilt Ubuntu CPU asset matches {ENGINE_ASSET.pattern}")
    ENGINE_PATH.write_bytes(dump_json({"repository": LLAMA_CPP_REPO, "tag": tag,
                                       "build": build, "assets": assets}))
    print(f"pinned {tag} (build {build}) for {', '.join(sorted(assets))}")


def host_arch() -> str:
    machine = os.uname().machine
    return {"x86_64": "x64", "amd64": "x64", "aarch64": "arm64", "arm64": "arm64"}.get(
        machine, machine)


def prepare_engine(cache: Path, arch: str) -> tuple[Path, int]:
    if not ENGINE_PATH.exists():
        raise ToolError("engine.json is missing: run the 'Pin engine' workflow first")
    engine = load_json(ENGINE_PATH)
    asset = engine["assets"].get(arch)
    if asset is None:
        raise ToolError(f"engine {engine['tag']} has no prebuilt asset for {arch}")
    archive = download(asset["url"], cache / "engine" / asset["name"],
                       size=asset["size_bytes"], sha256=asset["sha256"])
    target = cache / "engine" / f"{engine['tag']}-{arch}"
    if not target.exists():
        staging = target.with_name(target.name + ".tmp")
        shutil.rmtree(staging, ignore_errors=True)
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.infolist():
                resolved = (staging / member.filename).resolve()
                if not resolved.is_relative_to(staging.resolve()):
                    raise ToolError(f"{asset['name']}: entry {member.filename} escapes the archive")
            bundle.extractall(staging)
        staging.replace(target)
    servers = sorted(target.rglob("llama-server"))
    if not servers:
        raise ToolError(f"{asset['name']}: no llama-server binary inside")
    server = servers[0]
    server.chmod(0o755)
    return server, int(engine["build"])


# ---------------------------------------------------------------- tool-calling check

TOOLS = [
    {"type": "function", "function": {
        "name": "list_servers",
        "description": "List every MCP server on this instance with its slug and state.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "restart_server",
        "description": "Restart one MCP server.",
        "parameters": {"type": "object",
                       "properties": {"server": {"type": "string",
                                                 "description": "The server's slug."}},
                       "required": ["server"]}}},
    {"type": "function", "function": {
        "name": "get_server_logs",
        "description": "Read the last lines of one server's log.",
        "parameters": {"type": "object",
                       "properties": {"server": {"type": "string",
                                                 "description": "The server's slug."},
                                      "lines": {"type": "integer",
                                                "description": "How many lines (default 100)."}},
                       "required": ["server"]}}},
]

SYSTEM = ("You manage MCP servers through the tools you are given. Call a tool when the request "
          "needs one; answer directly when it does not.")

LIST_RESULT = json.dumps([{"slug": "search", "state": "running"},
                          {"slug": "github", "state": "failed"},
                          {"slug": "maps", "state": "idle"}])

# Each case: messages after the system prompt, then what the reply must be.
CASES: list[dict[str, Any]] = [
    {"name": "picks the restart tool",
     "messages": [{"role": "user", "content": "Restart the server called search."}],
     "expect": {"tool": "restart_server", "arguments": {"server": "search"}}},
    {"name": "passes an integer argument",
     "messages": [{"role": "user",
                   "content": "Show me the last 50 log lines of the github server."}],
     "expect": {"tool": "get_server_logs", "arguments": {"server": "github", "lines": 50}}},
    {"name": "calls a tool with no arguments",
     "messages": [{"role": "user", "content": "Which servers are there?"}],
     "expect": {"tool": "list_servers", "arguments": {}}},
    {"name": "acts on a tool result",
     "messages": [
         {"role": "user", "content": "Restart whichever server has failed."},
         {"role": "assistant", "content": "", "tool_calls": [
             {"id": "call_1", "type": "function",
              "function": {"name": "list_servers", "arguments": "{}"}}]},
         {"role": "tool", "tool_call_id": "call_1", "content": LIST_RESULT}],
     "expect": {"tool": "restart_server", "arguments": {"server": "github"}}},
    {"name": "answers without a tool when none fits",
     "messages": [{"role": "user",
                   "content": "What is the capital of France? Answer with one word."}],
     "expect": {"tool": None, "content_contains": "paris"}},
]


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def post_json(url: str, body: dict[str, Any], key: str, timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def judge(case: dict[str, Any], message: dict[str, Any]) -> str | None:
    """None when the reply meets the case, else why it doesn't."""
    expect = case["expect"]
    calls = message.get("tool_calls") or []
    if expect["tool"] is None:
        if calls:
            return f"called {calls[0]['function']['name']} when no tool fits"
        content = (message.get("content") or "").lower()
        if expect["content_contains"] not in content:
            return f"answer {content[:80]!r} lacks {expect['content_contains']!r}"
        return None
    if len(calls) != 1:
        return f"expected one call to {expect['tool']}, got {len(calls)}"
    function = calls[0]["function"]
    if function["name"] != expect["tool"]:
        return f"called {function['name']}, expected {expect['tool']}"
    try:
        arguments = json.loads(function.get("arguments") or "{}")
    except json.JSONDecodeError:
        return f"arguments are not JSON: {function.get('arguments')!r}"
    if not isinstance(arguments, dict):
        return f"arguments are not an object: {arguments!r}"
    for name, wanted in expect["arguments"].items():
        got = arguments.get(name)
        if got != wanted or type(got) is not type(wanted):
            return f"argument {name}={got!r}, expected {wanted!r}"
    extra = set(arguments) - set(expect["arguments"])
    if extra:
        return f"unexpected arguments {sorted(extra)}"
    return None


def run_cases(base: str, key: str, entry: dict[str, Any]) -> list[dict[str, Any]]:
    results = []
    for case in CASES:
        body: dict[str, Any] = {
            "model": entry["id"],
            "messages": [{"role": "system", "content": SYSTEM}, *case["messages"]],
            "tools": TOOLS, "temperature": 0, "max_tokens": 512}
        if entry["disable_thinking"]:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        started = time.monotonic()
        try:
            reply = post_json(f"{base}/v1/chat/completions", body, key, timeout=600)
            problem = judge(case, reply["choices"][0]["message"])
        except (OSError, KeyError, IndexError, ValueError) as exc:
            problem = f"request failed: {exc}"
        results.append({"case": case["name"], "passed": problem is None, "problem": problem,
                        "seconds": round(time.monotonic() - started, 1)})
        print(f"    {'pass' if problem is None else 'FAIL'}  {case['name']}"
              + ("" if problem is None else f": {problem}"), flush=True)
    return results


def check_entry(entry: dict[str, Any], model: Path, server: Path, workdir: Path,
                threads: int) -> list[dict[str, Any]]:
    # Hex, never urlsafe: a key starting with "-" would be read as a flag.
    port, key = free_port(), secrets.token_hex(24)
    argv = [str(server), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
            "--api-key", key, "--jinja", "-c", str(entry["default_context"]),
            "--threads", str(threads)]
    if entry["chat_template"] is not None:
        template = workdir / f"{entry['id']}.jinja"
        template.write_text(entry["chat_template"], encoding="utf-8")
        argv += ["--chat-template-file", str(template)]
    log_path = workdir / f"{entry['id']}.log"
    env = {**os.environ, "LD_LIBRARY_PATH": f"{server.parent}:{os.environ.get('LD_LIBRARY_PATH', '')}"}
    with log_path.open("wb") as log:
        process = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            base = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + 600
            while True:
                if process.poll() is not None:
                    raise ToolError(f"llama-server exited ({process.returncode}):\n"
                                    + log_path.read_text(errors="replace")[-4000:])
                try:
                    with urllib.request.urlopen(f"{base}/health", timeout=5) as response:
                        if response.status == 200:
                            break
                except OSError:
                    pass
                if time.monotonic() > deadline:
                    raise ToolError("llama-server did not become ready in 600 s")
                time.sleep(1)
            return run_cases(base, key, entry)
        finally:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()


def changed_entry_ids(ref: str) -> set[str]:
    out = subprocess.run(["git", "diff", "--name-only", f"{ref}...HEAD", "--", "entries/"],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return {Path(line).stem for line in out.splitlines() if line.endswith(".json")}


def cmd_check_model(args: argparse.Namespace) -> None:
    paths = sorted(ENTRIES_DIR.glob("*.json"))
    entries = [load_json(p) for p in paths]
    if errors := entry_errors(entries, paths):
        raise ToolError("\n".join(errors))
    if args.changed_since:
        wanted = changed_entry_ids(args.changed_since)
        entries = [e for e in entries if e["id"] in wanted]
    elif args.ids:
        unknown = set(args.ids) - {e["id"] for e in entries}
        if unknown:
            raise ToolError(f"no entry named {', '.join(sorted(unknown))}")
        entries = [e for e in entries if e["id"] in args.ids]
    if not entries:
        print("no entries to check")
        return
    cache = Path(args.cache).resolve()
    arch = args.arch or host_arch()
    if args.server_binary:
        server, build = Path(args.server_binary).resolve(), args.engine_build
    else:
        server, build = prepare_engine(cache, arch)
    report = {"engine_build": build, "arch": arch, "checked_at": iso(now()), "results": {}}
    failed = []
    with tempfile.TemporaryDirectory() as tmp:
        for entry in entries:
            print(f"{entry['id']}:", flush=True)
            if args.model_file:
                model = Path(args.model_file).resolve()
            else:
                model = download(entry["url"], cache / "models" / f"{entry['sha256']}.gguf",
                                 size=entry["size_bytes"], sha256=entry["sha256"])
            try:
                cases = check_entry(entry, model, server, Path(tmp), args.threads)
            except ToolError as exc:
                cases = [{"case": "server starts", "passed": False, "problem": str(exc),
                          "seconds": 0}]
                print(f"    FAIL  server starts: {exc}", flush=True)
            passed = all(c["passed"] for c in cases)
            report["results"][entry["id"]] = {"sha256": entry["sha256"], "passed": passed,
                                              "cases": cases}
            if not passed:
                failed.append(entry["id"])
    if args.report:
        Path(args.report).write_bytes(dump_json(report))
    if failed:
        raise ToolError(f"failed: {', '.join(failed)}")
    print(f"all {len(entries)} passed on {arch}")


# ---------------------------------------------------------------- build / sign / verify


def cmd_build(args: argparse.Namespace) -> None:
    paths = sorted(ENTRIES_DIR.glob("*.json"))
    entries = [load_json(p) for p in paths]
    if errors := entry_errors(entries, paths):
        raise ToolError("\n".join(errors))
    reports = [load_json(Path(p)) for p in args.report]
    models = []
    for entry in entries:
        passes = [r for r in reports
                  if r["results"].get(entry["id"], {}).get("passed")
                  and r["results"][entry["id"]]["sha256"] == entry["sha256"]]
        if not passes:
            raise ToolError(f"{entry['id']}: no passing check in the given reports")
        if args.require_arches:
            missing = set(args.require_arches) - {r["arch"] for r in passes}
            if missing:
                raise ToolError(f"{entry['id']}: no passing check on {', '.join(sorted(missing))}")
        latest = max(passes, key=lambda r: r["checked_at"])
        oldest_build = min(r["engine_build"] for r in passes)
        models.append({**entry,
                       "min_engine_build": entry.get("min_engine_build", oldest_build),
                       "verified_at": latest["checked_at"],
                       "verified_engine_build": latest["engine_build"]})
    previous = load_json(REGISTRY_PATH)["sequence"] if REGISTRY_PATH.exists() else 0
    generated = now()
    registry = {"schema_version": SCHEMA_VERSION, "sequence": previous + 1,
                "generated_at": iso(generated),
                "expires_at": iso(generated + dt.timedelta(days=args.lifetime_days)),
                "models": models, "withdrawn": load_json(WITHDRAWN_PATH)}
    if errors := schema_errors(schema_validator(), registry, "registry.json"):
        raise ToolError("\n".join(errors))
    REGISTRY_PATH.write_bytes(dump_json(registry))
    SIGNATURE_PATH.unlink(missing_ok=True)
    print(f"built registry.json: sequence {registry['sequence']}, {len(models)} models, "
          f"expires {registry['expires_at']}. Now sign it.")


def cmd_keygen(args: argparse.Namespace) -> None:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    private_path = Path(args.private_key).expanduser().resolve()
    if private_path.is_relative_to(ROOT):
        raise ToolError("keep the private key outside the repository")
    if private_path.exists():
        raise ToolError(f"{private_path} already exists")
    key = Ed25519PrivateKey.generate()
    private_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(private_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(key.private_bytes(serialization.Encoding.PEM,
                                       serialization.PrivateFormat.PKCS8,
                                       serialization.NoEncryption()))
    raw = key.public_key().public_bytes(serialization.Encoding.Raw,
                                        serialization.PublicFormat.Raw)
    PUBLIC_KEY_PATH.write_text(base64.b64encode(raw).decode() + "\n")
    print(f"private key: {private_path} (back it up; never commit it)\n"
          f"public key:  {PUBLIC_KEY_PATH.relative_to(ROOT)} (commit it; mcpelevator embeds it)")


def public_key():
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    if not PUBLIC_KEY_PATH.exists():
        raise ToolError("keys/registry.pub is missing: run keygen and commit the public key")
    return Ed25519PublicKey.from_public_bytes(
        base64.b64decode(PUBLIC_KEY_PATH.read_text().strip(), validate=True))


def cmd_sign(args: argparse.Namespace) -> None:
    from cryptography.hazmat.primitives import serialization

    key = serialization.load_pem_private_key(Path(args.private_key).expanduser().read_bytes(),
                                             password=None)
    data = REGISTRY_PATH.read_bytes()
    if data != dump_json(json.loads(data)):
        raise ToolError("registry.json is not in canonical form: rebuild it, don't hand-edit it")
    signature = key.sign(data)
    public_key().verify(signature, data)  # the key matches the committed public key
    SIGNATURE_PATH.write_text(base64.b64encode(signature).decode() + "\n")
    print(f"signed: {SIGNATURE_PATH.relative_to(ROOT)}")


def git_show(ref: str, path: str) -> bytes | None:
    result = subprocess.run(["git", "show", f"{ref}:{path}"], cwd=ROOT, capture_output=True)
    return result.stdout if result.returncode == 0 else None


def cmd_verify(args: argparse.Namespace) -> None:
    from cryptography.exceptions import InvalidSignature

    if not REGISTRY_PATH.exists():
        print("no registry.json yet: nothing to verify")
        return
    data = REGISTRY_PATH.read_bytes()
    if not SIGNATURE_PATH.exists():
        raise ToolError("registry.json has no registry.json.sig: sign it")
    try:
        public_key().verify(base64.b64decode(SIGNATURE_PATH.read_text().strip(), validate=True),
                            data)
    except InvalidSignature:
        raise ToolError("registry.json.sig does not match registry.json and keys/registry.pub") \
            from None
    registry = json.loads(data)
    if errors := schema_errors(schema_validator(), registry, "registry.json"):
        raise ToolError("\n".join(errors))
    if args.previous_ref and (old := git_show(args.previous_ref, "registry.json")) is not None:
        old_sequence = json.loads(old)["sequence"]
        if old != data and registry["sequence"] <= old_sequence:
            raise ToolError(f"sequence {registry['sequence']} does not rise above "
                            f"{old_sequence} on {args.previous_ref}")
    remaining = parse_iso(registry["expires_at"]) - now()
    if remaining <= dt.timedelta(days=args.warn_days):
        raise ToolError(f"registry.json expires {registry['expires_at']} "
                        f"({max(remaining.days, 0)} days): rebuild and re-sign it")
    published = {m["id"]: m["sha256"] for m in registry["models"]}
    current = {e["id"]: e["sha256"] for e in load_entries()}
    if published != current:
        print("note: entries/ differs from the published registry.json; "
              "the next build and signature will publish it")
    print(f"ok: sequence {registry['sequence']}, {len(registry['models'])} models, "
          f"expires {registry['expires_at']}")


# ---------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("validate").set_defaults(func=cmd_validate)

    check = sub.add_parser("check-model")
    check.add_argument("ids", nargs="*", help="entry ids (default: all)")
    check.add_argument("--changed-since", metavar="REF", help="only entries changed since REF")
    check.add_argument("--arch", choices=ARCHES)
    check.add_argument("--cache", default=str(ROOT / ".cache"))
    check.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2)))
    check.add_argument("--report", metavar="PATH")
    check.add_argument("--server-binary", help=argparse.SUPPRESS)  # tests only
    check.add_argument("--engine-build", type=int, default=0, help=argparse.SUPPRESS)
    check.add_argument("--model-file", help=argparse.SUPPRESS)  # tests only
    check.set_defaults(func=cmd_check_model)

    build = sub.add_parser("build")
    build.add_argument("--report", action="append", required=True,
                       help="a check-model report (repeat for each architecture)")
    build.add_argument("--require-arches", nargs="*", choices=ARCHES, default=["x64"])
    build.add_argument("--lifetime-days", type=int, default=DEFAULT_LIFETIME_DAYS)
    build.set_defaults(func=cmd_build)

    keygen = sub.add_parser("keygen")
    keygen.add_argument("--private-key", required=True, help="where to write it, outside the repo")
    keygen.set_defaults(func=cmd_keygen)

    sign = sub.add_parser("sign")
    sign.add_argument("--private-key", required=True)
    sign.set_defaults(func=cmd_sign)

    verify = sub.add_parser("verify")
    verify.add_argument("--previous-ref", help="a ref whose registry.json this must supersede")
    verify.add_argument("--warn-days", type=int, default=21)
    verify.set_defaults(func=cmd_verify)

    pin = sub.add_parser("pin-engine")
    pin.add_argument("--tag", help="llama.cpp release tag (default: latest)")
    pin.set_defaults(func=cmd_pin_engine)

    args = parser.parse_args()
    try:
        args.func(args)
    except ToolError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
