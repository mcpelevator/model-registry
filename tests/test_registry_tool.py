"""Tests for scripts/registry_tool.py. Run: python -m unittest discover -s tests"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FAKE_SERVER = REPO / "tests" / "fake_llama_server.py"


class RegistryToolTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.root = self.tmp / "repo"
        shutil.copytree(REPO, self.root,
                        ignore=shutil.ignore_patterns(".git", ".cache", "__pycache__",
                                                      "registry.json", "registry.json.sig",
                                                      "registry.pub"))
        self.key = self.tmp / "maintainer.key"
        self.git("init", "-q", "-b", "main")
        self.git("add", "-A")
        self.git("-c", "user.name=t", "-c", "user.email=t@example.invalid",
                 "commit", "-qm", "base")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def git(self, *args):
        subprocess.run(["git", *args], cwd=self.root, check=True, capture_output=True)

    def tool(self, *args, env=None, ok=True):
        result = subprocess.run([sys.executable, str(self.root / "scripts" / "registry_tool.py"),
                                 *args], cwd=self.root, capture_output=True, text=True,
                                env={**os.environ, **(env or {})})
        if ok and result.returncode != 0:
            self.fail(f"{args} failed:\n{result.stdout}\n{result.stderr}")
        if not ok and result.returncode == 0:
            self.fail(f"{args} should have failed:\n{result.stdout}")
        return result

    def fake_server(self):
        wrapper = self.tmp / "llama-server"
        wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} {FAKE_SERVER} \"$@\"\n")
        wrapper.chmod(0o755)
        model = self.tmp / "model.gguf"
        model.write_bytes(b"not a real model")
        return ["--server-binary", str(wrapper), "--engine-build", "5000",
                "--model-file", str(model)]

    def check(self, mode="good", ok=True, report="report.json"):
        return self.tool("check-model", *self.fake_server(), "--arch", "x64",
                         "--report", str(self.tmp / report), env={"FAKE_MODE": mode}, ok=ok)

    def write_entry(self, name, data):
        (self.root / "entries" / name).write_text(json.dumps(data))

    def entry(self):
        return json.loads((self.root / "entries" / "qwen3-1.7b-q8_0.json").read_text())

    # ------------------------------------------------------------ schema

    def test_seed_entries_are_valid(self):
        self.tool("validate")

    def test_entry_cannot_carry_command_line_arguments(self):
        entry = self.entry()
        entry["args"] = ["--host", "0.0.0.0"]
        self.write_entry("qwen3-1.7b-q8_0.json", entry)
        self.assertIn("args", self.tool("validate", ok=False).stderr)

    def test_entry_url_must_be_https(self):
        entry = self.entry()
        entry["url"] = "http://example.com/model.gguf"
        self.write_entry("qwen3-1.7b-q8_0.json", entry)
        self.tool("validate", ok=False)

    def test_text_fields_reject_markup(self):
        entry = self.entry()
        entry["good_for"] = "<img src=x onerror=alert(1)>"
        self.write_entry("qwen3-1.7b-q8_0.json", entry)
        self.tool("validate", ok=False)

    def test_withdrawn_model_cannot_stay_listed(self):
        entry = self.entry()
        (self.root / "withdrawn.json").write_text(json.dumps(
            [{"id": entry["id"], "sha256": entry["sha256"], "reason": "Bad tool calls"}]))
        self.assertIn("still in entries", self.tool("validate", ok=False).stderr)

    # ------------------------------------------------------------ check

    def test_check_passes_a_model_that_calls_tools_correctly(self):
        self.check()
        report = json.loads((self.tmp / "report.json").read_text())
        self.assertTrue(all(r["passed"] for r in report["results"].values()))
        self.assertEqual(len(report["results"]), 2)

    def test_check_fails_a_model_that_calls_the_wrong_tool(self):
        result = self.check(mode="bad", ok=False)
        self.assertIn("FAIL", result.stdout)

    # ------------------------------------------------------------ build / sign / verify

    def publish(self):
        self.check()
        self.tool("build", "--report", str(self.tmp / "report.json"))
        self.tool("sign", "--private-key", str(self.key))

    def test_build_sign_verify(self):
        self.tool("keygen", "--private-key", str(self.key))
        self.publish()
        registry = json.loads((self.root / "registry.json").read_text())
        self.assertEqual(registry["sequence"], 1)
        self.assertEqual(registry["models"][0]["min_engine_build"], 5000)
        self.tool("verify")

    def test_build_refuses_an_entry_without_a_passing_check(self):
        self.check(mode="bad", ok=False)
        self.tool("build", "--report", str(self.tmp / "report.json"), ok=False)

    def test_verify_rejects_a_tampered_registry(self):
        self.tool("keygen", "--private-key", str(self.key))
        self.publish()
        path = self.root / "registry.json"
        path.write_text(path.read_text().replace('"sequence": 1', '"sequence": 99'))
        self.assertIn("does not match", self.tool("verify", ok=False).stderr)

    def test_verify_rejects_a_sequence_that_does_not_rise(self):
        self.tool("keygen", "--private-key", str(self.key))
        self.publish()
        self.git("add", "-A")
        self.git("-c", "user.name=t", "-c", "user.email=t@example.invalid",
                 "commit", "-qm", "publish 1")
        # A different document signed with the same sequence: a replay or a forgotten bump.
        registry = json.loads((self.root / "registry.json").read_text())
        registry["expires_at"] = "2099-01-01T00:00:00Z"
        (self.root / "registry.json").write_bytes(
            (json.dumps(registry, indent=2, sort_keys=True) + "\n").encode())
        self.tool("sign", "--private-key", str(self.key))
        self.assertIn("does not rise",
                      self.tool("verify", "--previous-ref", "HEAD", ok=False).stderr)

    def test_verify_warns_before_expiry(self):
        self.tool("keygen", "--private-key", str(self.key))
        self.check()
        self.tool("build", "--report", str(self.tmp / "report.json"), "--lifetime-days", "10")
        self.tool("sign", "--private-key", str(self.key))
        self.assertIn("expires", self.tool("verify", ok=False).stderr)

    def test_keygen_refuses_a_private_key_inside_the_repo(self):
        self.tool("keygen", "--private-key", str(self.root / "my.key"), ok=False)


if __name__ == "__main__":
    unittest.main()
