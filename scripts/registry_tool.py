#!/usr/bin/env python3
"""Validate, check, build and verify the mcpelevator model registry.

Subcommands:
  validate      check entries/, withdrawn.json and (if present) registry.json
  schema        write schema/registry.schema.json from the data model (--check: fail if stale)
  check-model   download each model, verify size and SHA-256, run it in the pinned llama.cpp
                engine and run the tool-calling check; writes a JSON report
  build         assemble registry.json from entries/ and passing check reports
  verify        verify registry.json's Sigstore bundle, sequence and expiry
  pin-engine    pin a llama.cpp release's prebuilt Ubuntu CPU builds into engine.json

Signing happens in the Release workflow with the sigstore CLI; there is no key to keep.
"""

from __future__ import annotations

import argparse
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
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter, ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent))
from registry_models import (SCHEMA_VERSION, Engine, Entry, Model, Registry,  # noqa: E402
                             Withdrawal, json_schema, listing_problems)

ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = ROOT / "schema" / "registry.schema.json"
ENTRIES_DIR = ROOT / "entries"
WITHDRAWN_PATH = ROOT / "withdrawn.json"
REGISTRY_PATH = ROOT / "registry.json"
BUNDLE_PATH = ROOT / "registry.json.sigstore.json"
ENGINE_PATH = ROOT / "engine.json"

SIGNER_IDENTITY = ("https://github.com/mcpelevator/model-registry/.github/workflows/"
                   "release.yml@refs/heads/main")
SIGNER_ISSUER = "https://token.actions.githubusercontent.com"
DEFAULT_LIFETIME_DAYS = 90
ARCHES = ("x64", "arm64")
ENGINE_ASSET = re.compile(r"^llama-b(\d+)-bin-ubuntu-(x64|arm64)\.tar\.gz$")
LLAMA_CPP_REPO = "ggml-org/llama.cpp"
WITHDRAWN = TypeAdapter(list[Withdrawal])


class ToolError(Exception):
    """A failure with a message meant for the person running the tool."""


def now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0)


def dump_json(data: Any) -> bytes:
    return (json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()


def describe(error: ValidationError, label: str) -> list[str]:
    return [f"{label}: {'/'.join(map(str, e['loc'])) or '(root)'}: {e['msg']}"
            for e in error.errors()]


def parse(kind: Any, path: Path) -> Any:
    """Read path as kind (a model class or TypeAdapter), with readable errors."""
    if not path.exists():
        raise ToolError(f"{path.name} is missing")
    data = path.read_bytes()
    try:
        return kind.validate_json(data) if isinstance(kind, TypeAdapter) \
            else kind.model_validate_json(data)
    except ValidationError as exc:
        raise ToolError("\n".join(describe(exc, path.name))) from None


def load_listing() -> tuple[list[Entry], list[Withdrawal]]:
    """Every entry and withdrawal, or a ToolError naming every problem."""
    entries, errors = [], []
    for path in sorted(ENTRIES_DIR.glob("*.json")):
        label = f"entries/{path.name}"
        try:
            entry = Entry.model_validate_json(path.read_bytes())
        except ValidationError as exc:
            errors += describe(exc, label)
            continue
        if path.stem != entry.id:
            errors.append(f"{label}: file name must be the entry id ({entry.id}.json)")
        entries.append(entry)
    try:
        withdrawn = parse(WITHDRAWN, WITHDRAWN_PATH)
    except ToolError as exc:
        errors.append(str(exc))
        withdrawn = []
    errors += listing_problems(entries, withdrawn)
    if errors:
        raise ToolError("\n".join(errors))
    return entries, withdrawn


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def check_file(path: Path, size: int, sha256: str) -> None:
    if path.stat().st_size != size:
        raise ToolError(f"{path.name}: {path.stat().st_size} bytes, expected {size}")
    if (digest := sha256_file(path)) != sha256:
        raise ToolError(f"{path.name}: SHA-256 {digest}, expected {sha256}")


def fetch(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "model-registry"})
    with urllib.request.urlopen(request, timeout=300) as response, dest.open("wb") as out:
        shutil.copyfileobj(response, out, 1 << 20)
    return dest


# ---------------------------------------------------------------- validate / schema


def cmd_validate(_: argparse.Namespace) -> None:
    entries, withdrawn = load_listing()
    if REGISTRY_PATH.exists():
        parse(Registry, REGISTRY_PATH)
    print(f"ok: {len(entries)} entries, {len(withdrawn)} withdrawn"
          + (", registry.json valid" if REGISTRY_PATH.exists() else ""))


def cmd_schema(args: argparse.Namespace) -> None:
    generated = dump_json(json_schema())
    if args.check:
        if not SCHEMA_PATH.exists() or SCHEMA_PATH.read_bytes() != generated:
            raise ToolError("schema/registry.schema.json is stale: run "
                            "python scripts/registry_tool.py schema and commit it")
        print("ok: schema/registry.schema.json is current")
        return
    SCHEMA_PATH.write_bytes(generated)
    print("wrote schema/registry.schema.json")


# ---------------------------------------------------------------- engine


def github_api(path: str) -> Any:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "model-registry"}
    if token := os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(f"https://api.github.com/{path}", headers=headers)
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def release_assets(release: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {m.group(2): a for a in release.get("assets", [])
            if (m := ENGINE_ASSET.match(a["name"]))}


def cmd_pin_engine(args: argparse.Namespace) -> None:
    path = f"repos/{LLAMA_CPP_REPO}/releases/"
    release = github_api(path + (f"tags/{args.tag}" if args.tag else "latest"))
    build_release = release
    if not release_assets(release):
        # Semver releases (v1.1.1) name the nightly build release (bNNNNN) that holds the files.
        match = re.search(rf"github\.com/{re.escape(LLAMA_CPP_REPO)}/releases/tag/(b\d+)",
                          release.get("body") or "")
        if not match:
            raise ToolError(f"{release['tag_name']}: no Ubuntu CPU assets and no build release "
                            "named")
        build_release = github_api(path + f"tags/{match.group(1)}")
    found = release_assets(build_release)
    if not found:
        raise ToolError(f"{build_release['tag_name']}: no asset matches {ENGINE_ASSET.pattern}")
    builds = {int(ENGINE_ASSET.match(a["name"]).group(1)) for a in found.values()}
    if len(builds) != 1:
        raise ToolError(f"{build_release['tag_name']}: assets from several builds {sorted(builds)}")
    downloads = Path(args.download_dir or tempfile.mkdtemp())
    assets = {}
    for arch, asset in sorted(found.items()):
        # Pin the hash of the bytes downloaded; GitHub's published digest is a cross-check.
        file = fetch(asset["browser_download_url"], downloads / asset["name"])
        digest = sha256_file(file)
        published = (asset.get("digest") or "").removeprefix("sha256:")
        if published and published != digest:
            raise ToolError(f"{asset['name']}: downloaded SHA-256 {digest} differs from the "
                            f"published {published}")
        assets[arch] = {"name": asset["name"], "url": asset["browser_download_url"],
                        "size_bytes": file.stat().st_size, "sha256": digest}
        print(f"  {arch}: {asset['name']} {digest}"
              + ("" if published else " (no published digest to compare)"))
    engine = Engine(repository=LLAMA_CPP_REPO, tag=release["tag_name"],
                    build_tag=build_release["tag_name"], build=builds.pop(), assets=assets)
    ENGINE_PATH.write_bytes(dump_json(engine.model_dump(mode="json")))
    print(f"pinned {engine.tag} (build {engine.build_tag}) for {', '.join(sorted(assets))}; "
          f"files in {downloads}")


def host_arch() -> str:
    machine = os.uname().machine
    return {"x86_64": "x64", "amd64": "x64", "aarch64": "arm64"}.get(machine, machine)


def prepare_engine(cache: Path, arch: str) -> tuple[Path, int]:
    if not ENGINE_PATH.exists():
        raise ToolError("engine.json is missing: run the 'Pin engine' workflow first")
    engine = parse(Engine, ENGINE_PATH)
    asset = engine.assets.get(arch)
    if asset is None:
        raise ToolError(f"engine {engine.tag} has no prebuilt asset for {arch}")
    archive = cache / "engine" / asset.name
    if not (archive.exists() and archive.stat().st_size == asset.size_bytes
            and sha256_file(archive) == asset.sha256):
        print(f"  downloading {asset.url}", flush=True)
        part = fetch(asset.url, archive.with_name(asset.name + ".part"))
        check_file(part, asset.size_bytes, asset.sha256)
        part.replace(archive)
    target = cache / "engine" / f"{engine.build_tag}-{arch}"
    if not target.exists():
        staging = target.with_name(target.name + ".tmp")
        shutil.rmtree(staging, ignore_errors=True)
        with tarfile.open(archive) as bundle:
            bundle.extractall(staging, filter="data")  # refuses links and paths out of staging
        staging.replace(target)
    servers = sorted(target.rglob("llama-server"))
    if not servers:
        raise ToolError(f"{asset.name}: no llama-server binary inside")
    return servers[0], engine.build


# ---------------------------------------------------------------- check-model


def download_model(entry: Entry, cache: Path) -> Path:
    from huggingface_hub import hf_hub_download

    print(f"  fetching {entry.hf.repo}@{entry.hf.revision}/{entry.hf.filename}", flush=True)
    path = Path(hf_hub_download(entry.hf.repo, entry.hf.filename, revision=entry.hf.revision,
                                cache_dir=cache / "hf"))
    check_file(path, entry.size_bytes, entry.sha256)  # hf_hub_download only checks the size
    return path


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def check_entry(entry: Entry, model: Path, server: Path, workdir: Path,
                threads: int) -> list[dict[str, Any]]:
    import tool_check

    # Hex, never urlsafe: a key starting with "-" would be read as a flag.
    port, key = free_port(), secrets.token_hex(24)
    argv = [str(server), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
            "--api-key", key, "--jinja", "-c", str(entry.default_context),
            "--threads", str(threads)]
    if entry.chat_template is not None:
        template = workdir / f"{entry.id}.jinja"
        template.write_text(entry.chat_template, encoding="utf-8")
        argv += ["--chat-template-file", str(template)]
    log_path = workdir / f"{entry.id}.log"
    env = {**os.environ,
           "LD_LIBRARY_PATH": f"{server.parent}:{os.environ.get('LD_LIBRARY_PATH', '')}"}
    base = f"http://127.0.0.1:{port}"
    with log_path.open("wb") as log:
        process = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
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
            return tool_check.run(f"{base}/v1", key, entry.id, entry.disable_thinking)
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
    entries, _ = load_listing()
    if args.changed_since:
        wanted = changed_entry_ids(args.changed_since)
        entries = [e for e in entries if e.id in wanted]
    elif args.ids:
        if unknown := set(args.ids) - {e.id for e in entries}:
            raise ToolError(f"no entry named {', '.join(sorted(unknown))}")
        entries = [e for e in entries if e.id in args.ids]
    if not entries:
        print("no entries to check")
        return
    cache = Path(args.cache).resolve()
    arch = args.arch or host_arch()
    server, build = prepare_engine(cache, arch)
    report: dict[str, Any] = {"engine_build": build, "arch": arch,
                              "checked_at": now().isoformat().replace("+00:00", "Z"),
                              "results": {}}
    failed = []
    with tempfile.TemporaryDirectory() as tmp:
        for entry in entries:
            print(f"{entry.id}:", flush=True)
            model = Path(args.model_file).resolve() if args.model_file \
                else download_model(entry, cache)
            started = time.monotonic()
            try:
                cases = check_entry(entry, model, server, Path(tmp), args.threads)
            except ToolError as exc:
                cases = [{"case": "server starts", "passed": False, "problem": str(exc),
                          "seconds": None}]
            for case in cases:
                print(f"    {'pass' if case['passed'] else 'FAIL'}  {case['case']}"
                      f" ({case['seconds']} s)"
                      + ("" if case["passed"] else f": {case['problem']}"), flush=True)
            passed = all(c["passed"] for c in cases)
            report["results"][entry.id] = {"sha256": entry.sha256, "passed": passed,
                                           "seconds": round(time.monotonic() - started, 1),
                                           "cases": cases}
            if not passed:
                failed.append(entry.id)
    if args.report:
        Path(args.report).write_bytes(dump_json(report))
    if failed:
        raise ToolError(f"failed: {', '.join(failed)}")
    print(f"all {len(entries)} passed on {arch}")


# ---------------------------------------------------------------- build / verify


def cmd_build(args: argparse.Namespace) -> None:
    entries, withdrawn = load_listing()
    reports = [json.loads(Path(p).read_text()) for p in args.report]
    models = []
    for entry in entries:
        passes = [r for r in reports if (res := r["results"].get(entry.id))
                  and res["passed"] and res["sha256"] == entry.sha256]
        missing = set(args.require_arches) - {r["arch"] for r in passes}
        if not passes or missing:
            raise ToolError(f"{entry.id}: no passing check on "
                            f"{', '.join(sorted(missing)) or 'any architecture'}")
        latest = max(passes, key=lambda r: r["checked_at"])
        models.append(Model.model_validate_json(json.dumps({
            **entry.model_dump(mode="json"),
            "min_engine_build": entry.min_engine_build or min(r["engine_build"] for r in passes),
            "verified_at": latest["checked_at"],
            "verified_engine_build": latest["engine_build"]})))
    previous = parse(Registry, REGISTRY_PATH).sequence if REGISTRY_PATH.exists() else 0
    generated = now()
    registry = Registry(schema_version=SCHEMA_VERSION, sequence=previous + 1,
                        generated_at=generated,
                        expires_at=generated + dt.timedelta(days=args.lifetime_days),
                        models=models, withdrawn=withdrawn)
    REGISTRY_PATH.write_bytes(dump_json(registry.model_dump(mode="json")))
    BUNDLE_PATH.unlink(missing_ok=True)
    print(f"built registry.json: sequence {registry.sequence}, {len(models)} models, "
          f"expires {registry.expires_at:%Y-%m-%d}")


def verify_signature(data: bytes, bundle: bytes) -> None:
    """Raise unless bundle is a valid Sigstore signature of data by the Release workflow."""
    from sigstore.errors import Error
    from sigstore.models import Bundle
    from sigstore.verify import Verifier, policy

    try:
        parsed = Bundle.from_json(bundle)
        Verifier.production().verify_artifact(
            data, parsed, policy.Identity(identity=SIGNER_IDENTITY, issuer=SIGNER_ISSUER))
    except Error as exc:
        raise ToolError(f"registry.json.sigstore.json does not verify: {exc}") from None


def git_show(ref: str, path: str) -> bytes | None:
    result = subprocess.run(["git", "show", f"{ref}:{path}"], cwd=ROOT, capture_output=True)
    return result.stdout if result.returncode == 0 else None


def cmd_verify(args: argparse.Namespace) -> None:
    if not REGISTRY_PATH.exists():
        print("no registry.json yet: nothing to verify")
        return
    data = REGISTRY_PATH.read_bytes()
    if not BUNDLE_PATH.exists():
        raise ToolError("registry.json has no registry.json.sigstore.json: "
                        "run the Release workflow")
    verify_signature(data, BUNDLE_PATH.read_bytes())
    registry = parse(Registry, REGISTRY_PATH)
    if args.previous_ref and (old := git_show(args.previous_ref, "registry.json")) is not None:
        old_sequence = json.loads(old)["sequence"]
        if old != data and registry.sequence <= old_sequence:
            raise ToolError(f"sequence {registry.sequence} does not rise above "
                            f"{old_sequence} on {args.previous_ref}")
    remaining = registry.expires_at - now()
    if remaining <= dt.timedelta(days=args.warn_days):
        raise ToolError(f"registry.json expires {registry.expires_at:%Y-%m-%d} "
                        f"({max(remaining.days, 0)} days): run the Release workflow")
    entries, _ = load_listing()
    if {m.id: m.sha256 for m in registry.models} != {e.id: e.sha256 for e in entries}:
        print("note: entries/ differs from the published registry.json; the next release "
              "publishes it")
    print(f"ok: sequence {registry.sequence}, {len(registry.models)} models, "
          f"expires {registry.expires_at:%Y-%m-%d}")


# ---------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("validate").set_defaults(func=cmd_validate)

    schema = sub.add_parser("schema")
    schema.add_argument("--check", action="store_true", help="fail if the committed file is stale")
    schema.set_defaults(func=cmd_schema)

    check = sub.add_parser("check-model")
    check.add_argument("ids", nargs="*", help="entry ids (default: all)")
    check.add_argument("--changed-since", metavar="REF", help="only entries changed since REF")
    check.add_argument("--arch", choices=ARCHES)
    check.add_argument("--cache", default=str(ROOT / ".cache"))
    check.add_argument("--threads", type=int, default=max(1, os.cpu_count() or 2))
    check.add_argument("--report", metavar="PATH")
    check.add_argument("--model-file", help=argparse.SUPPRESS)  # tests only
    check.set_defaults(func=cmd_check_model)

    build = sub.add_parser("build")
    build.add_argument("--report", action="append", default=[],
                       help="a check-model report (repeat for each architecture); none is "
                            "needed when entries/ is empty, as in a release that withdraws "
                            "every model")
    build.add_argument("--require-arches", nargs="*", choices=ARCHES, default=["x64"])
    build.add_argument("--lifetime-days", type=int, default=DEFAULT_LIFETIME_DAYS)
    build.set_defaults(func=cmd_build)

    verify = sub.add_parser("verify")
    verify.add_argument("--previous-ref", help="a ref whose registry.json this must supersede")
    verify.add_argument("--warn-days", type=int, default=21)
    verify.set_defaults(func=cmd_verify)

    pin = sub.add_parser("pin-engine")
    pin.add_argument("--tag", help="llama.cpp release tag (default: latest)")
    pin.add_argument("--download-dir", help="keep the downloaded assets here (for attestation)")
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
