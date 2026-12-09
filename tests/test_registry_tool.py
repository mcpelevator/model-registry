"""Tests for scripts/registry_tool.py. Run: python -m unittest discover -s tests

Offline and fast: the check runs against tests/fake_llama_server.py, and verify's Sigstore
check is stubbed (a real bundle needs the Release workflow's identity).
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FAKE_SERVER = REPO / "tests" / "fake_llama_server.py"
# Replaces the signature check, so verify's other rules can be tested.
UNSIGNED = "t.verify_signature = lambda data, bundle: None"
# Replaces GitHub: a semver release that names its build release, as llama.cpp's do.
FAKE_GITHUB = """
import hashlib
url = 'https://example.invalid/'
releases = {
    'latest': {'tag_name': 'v1.0.0', 'assets': [], 'body': 'Nightly build: '
               '[b5000](https://github.com/ggml-org/llama.cpp/releases/tag/b5000)'},
    'tags/b5000': {'tag_name': 'b5000', 'assets': [
        {'name': 'llama-b5000-bin-ubuntu-x64.tar.gz', 'browser_download_url': url + 'x64',
         'digest': 'sha256:' + hashlib.sha256((url + DIGEST_OF).encode()).hexdigest()},
        {'name': 'llama-b5000-bin-ubuntu-arm64.tar.gz', 'browser_download_url': url + 'arm64'},
        {'name': 'llama-b5000-bin-ubuntu-vulkan-x64.tar.gz', 'browser_download_url': url}]}}
t.github_api = lambda path: releases[path.split('releases/')[1]]
def fetch(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(source.encode())
    return dest
t.fetch = fetch
"""


class RegistryToolTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.root = self.tmp / "repo"
        shutil.copytree(REPO, self.root, ignore=shutil.ignore_patterns(
            ".git", ".cache", "__pycache__", "registry.json", "registry.json.sigstore.json"))
        self.git("init", "-q", "-b", "main")
        self.commit("base")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def git(self, *args):
        subprocess.run(["git", *args], cwd=self.root, check=True, capture_output=True)

    def commit(self, message):
        self.git("add", "-A")
        self.git("-c", "user.name=t", "-c", "user.email=t@example.invalid",
                 "commit", "-qm", message)

    def tool(self, *args, env=None, ok=True, patch=None):
        command = [str(self.root / "scripts" / "registry_tool.py")]
        if patch:  # run it with some of its functions replaced
            command = ["-c", "import sys; sys.path.insert(0, 'scripts'); import registry_tool as t"
                             f"\n{patch}\nsys.exit(t.main())"]
        result = subprocess.run([sys.executable, *command, *args], cwd=self.root,
                                capture_output=True, text=True,
                                env={**os.environ, "PYDANTIC_AI_NO_BANNER": "1", **(env or {})})
        if ok and result.returncode != 0:
            self.fail(f"{args} failed:\n{result.stdout}\n{result.stderr}")
        if not ok and result.returncode == 0:
            self.fail(f"{args} should have failed:\n{result.stdout}")
        return result

    def pin_fake_engine(self):
        """An engine.json whose x64 archive (already in the cache) holds the fake server."""
        wrapper = self.tmp / "llama-server"
        wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} {FAKE_SERVER} \"$@\"\n")
        wrapper.chmod(0o755)
        archive = self.tmp / ".cache" / "engine" / "llama-b5000-bin-ubuntu-x64.tar.gz"
        archive.parent.mkdir(parents=True)
        with tarfile.open(archive, "w:gz") as bundle:
            bundle.add(wrapper, "llama-b5000/llama-server")
        (self.root / "engine.json").write_text(json.dumps({
            "repository": "ggml-org/llama.cpp", "tag": "v1.0.0", "build_tag": "b5000",
            "build": 5000, "assets": {"x64": {
                "name": archive.name, "url": "https://example.invalid/engine.tar.gz",
                "size_bytes": archive.stat().st_size,
                "sha256": hashlib.sha256(archive.read_bytes()).hexdigest()}}}))

    def check(self, mode="good", ok=True, report="report.json"):
        if not (self.root / "engine.json").exists():
            self.pin_fake_engine()
        model = self.tmp / "model.gguf"
        model.write_bytes(b"not a real model")
        return self.tool("check-model", "--cache", str(self.tmp / ".cache"),
                         "--model-file", str(model), "--arch", "x64",
                         "--report", str(self.tmp / report), env={"FAKE_MODE": mode}, ok=ok)

    def entry(self):
        return json.loads((self.root / "entries" / "qwen3-1.7b-q8_0.json").read_text())

    def write_entry(self, data, name="qwen3-1.7b-q8_0.json"):
        (self.root / "entries" / name).write_text(json.dumps(data))

    def build(self, *extra, bundle=None):
        self.check()
        self.tool("build", "--report", str(self.tmp / "report.json"), *extra)
        if bundle is not None:
            (self.root / "registry.json.sigstore.json").write_text(bundle)

    # ------------------------------------------------------------ schema

    def test_seed_entries_are_valid(self):
        self.tool("validate")

    def test_schema_file_is_current(self):
        self.tool("schema", "--check")
        path = self.root / "schema" / "registry.schema.json"
        path.write_text(path.read_text().replace('"minimum": 512', '"minimum": 1'))
        self.assertIn("stale", self.tool("schema", "--check", ok=False).stderr)

    def test_entry_cannot_carry_command_line_arguments(self):
        self.write_entry({**self.entry(), "args": ["--host", "0.0.0.0"]})
        self.assertIn("args", self.tool("validate", ok=False).stderr)

    def test_license_url_must_be_https(self):
        entry = self.entry()
        entry["license"]["url"] = "http://example.com/license"
        self.write_entry(entry)
        self.assertIn("license/url", self.tool("validate", ok=False).stderr)

    def test_model_must_be_a_pinned_hugging_face_file(self):
        entry = self.entry()
        entry["hf"]["revision"] = "main"
        self.write_entry(entry)
        self.assertIn("hf/revision", self.tool("validate", ok=False).stderr)
        entry["hf"] = {**self.entry()["hf"], "filename": "../../etc/passwd.gguf"}
        self.write_entry(entry)
        self.assertIn("hf/filename", self.tool("validate", ok=False).stderr)

    def test_text_fields_reject_markup(self):
        self.write_entry({**self.entry(), "good_for": "<img src=x onerror=alert(1)>"})
        self.assertIn("good_for", self.tool("validate", ok=False).stderr)

    def test_default_context_fits_the_context_length(self):
        self.write_entry({**self.entry(), "default_context": 65536})
        self.assertIn("default_context", self.tool("validate", ok=False).stderr)

    def test_file_name_is_the_id(self):
        (self.root / "entries" / "qwen3-1.7b-q8_0.json").rename(
            self.root / "entries" / "other.json")
        self.assertIn("file name", self.tool("validate", ok=False).stderr)

    def test_withdrawn_model_cannot_stay_listed(self):
        entry = self.entry()
        (self.root / "withdrawn.json").write_text(json.dumps(
            [{"id": entry["id"], "sha256": entry["sha256"], "reason": "Bad tool calls"}]))
        self.assertIn("still listed", self.tool("validate", ok=False).stderr)

    # ------------------------------------------------------------ check

    def test_check_passes_a_model_that_calls_tools_correctly(self):
        self.check()
        report = json.loads((self.tmp / "report.json").read_text())
        self.assertEqual(len(report["results"]), 2)
        for result in report["results"].values():
            self.assertEqual([c["passed"] for c in result["cases"]], [True] * 5, result)

    def test_check_fails_a_model_that_calls_the_wrong_tool(self):
        result = self.check(mode="bad", ok=False)
        self.assertIn("FAIL  picks the restart tool", result.stdout)
        report = json.loads((self.tmp / "report.json").read_text())
        cases = report["results"]["qwen3-1.7b-q8_0"]["cases"]
        self.assertEqual([c["passed"] for c in cases], [False, False, True, False, False])

    def acts_on_a_tool_result(self, mode, ok):
        self.check(mode=mode, ok=ok)
        report = json.loads((self.tmp / "report.json").read_text())
        return next(c for c in report["results"]["qwen3-1.7b-q8_0"]["cases"]
                    if c["case"] == "acts on a tool result")

    def test_check_lets_a_model_read_logs_before_it_restarts(self):
        self.assertTrue(self.acts_on_a_tool_result("reads_first", ok=True)["passed"])

    def test_check_fails_a_model_that_restarts_a_second_server(self):
        case = self.acts_on_a_tool_result("restarts_twice", ok=False)
        self.assertFalse(case["passed"])
        self.assertIn("nothing after it", case["problem"])

    # ------------------------------------------------------------ engine

    def pin(self, digest_of, ok=True):
        return self.tool("pin-engine", "--download-dir", str(self.tmp / "dl"), ok=ok,
                         patch=FAKE_GITHUB.replace("DIGEST_OF", repr(digest_of)))

    def test_pin_engine_follows_a_release_to_its_build(self):
        self.pin("x64")
        engine = json.loads((self.root / "engine.json").read_text())
        self.assertEqual((engine["tag"], engine["build_tag"], engine["build"]),
                         ("v1.0.0", "b5000", 5000))
        self.assertEqual(sorted(engine["assets"]), ["arm64", "x64"])
        self.assertEqual(engine["assets"]["arm64"]["sha256"],
                         hashlib.sha256(b"https://example.invalid/arm64").hexdigest())

    def test_pin_engine_refuses_bytes_that_differ_from_the_published_digest(self):
        self.assertIn("differs from the published", self.pin("other", ok=False).stderr)

    # ------------------------------------------------------------ build / verify

    def test_build_stamps_entries_from_the_report(self):
        self.build()
        self.tool("validate")
        registry = json.loads((self.root / "registry.json").read_text())
        self.assertEqual(registry["sequence"], 1)
        self.assertEqual(registry["models"][0]["min_engine_build"], 5000)
        self.assertEqual(registry["models"][0]["verified_engine_build"], 5000)

    def test_build_refuses_an_entry_without_a_passing_check(self):
        self.check(mode="bad", ok=False)
        self.tool("build", "--report", str(self.tmp / "report.json"), ok=False)

    def test_build_requires_an_x64_pass(self):
        self.check()
        report = self.tmp / "report.json"
        report.write_text(report.read_text().replace('"x64"', '"arm64"'))
        self.assertIn("x64", self.tool("build", "--report", str(report), ok=False).stderr)

    def test_build_publishes_a_withdrawal_of_every_model(self):
        withdrawn = []
        for path in sorted((self.root / "entries").glob("*.json")):
            entry = json.loads(path.read_text())
            withdrawn.append({"id": entry["id"], "sha256": entry["sha256"],
                              "reason": "pulled for testing"})
            path.unlink()
        (self.root / "withdrawn.json").write_text(json.dumps(withdrawn))
        self.tool("build")
        registry = json.loads((self.root / "registry.json").read_text())
        self.assertEqual(registry["models"], [])
        self.assertEqual(len(registry["withdrawn"]), 2)

    def test_verify_needs_a_bundle(self):
        self.build()
        self.assertIn("sigstore.json", self.tool("verify", ok=False).stderr)

    def test_verify_rejects_a_bundle_that_is_not_sigstore(self):
        self.build(bundle="{}")
        self.assertIn("does not verify", self.tool("verify", ok=False).stderr)

    def test_verify_accepts_a_fresh_rising_registry(self):
        self.build(bundle="{}")
        self.tool("verify", "--previous-ref", "HEAD", patch=UNSIGNED)

    def test_verify_rejects_a_sequence_that_does_not_rise(self):
        self.build(bundle="{}")
        self.commit("publish 1")
        # A different document with the same sequence: a replay or a forgotten bump.
        path = self.root / "registry.json"
        registry = json.loads(path.read_text())
        registry["expires_at"] = "2099-01-01T00:00:00Z"
        path.write_text(json.dumps(registry, indent=2))
        result = self.tool("verify", "--previous-ref", "HEAD", ok=False, patch=UNSIGNED)
        self.assertIn("does not rise", result.stderr)

    def test_verify_warns_before_expiry(self):
        self.build("--lifetime-days", "10", bundle="{}")
        self.assertIn("expires", self.tool("verify", ok=False, patch=UNSIGNED).stderr)


if __name__ == "__main__":
    unittest.main()
