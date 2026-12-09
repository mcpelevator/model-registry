#!/usr/bin/env python3
"""A stand-in for llama-server, for testing registry_tool's check logic offline.

FAKE_MODE=good answers every check case correctly; FAKE_MODE=bad calls the wrong tool.
It requires the API key it was started with, like the real server.
"""

import argparse
import json
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

parser = argparse.ArgumentParser()
parser.add_argument("-m")
parser.add_argument("--host")
parser.add_argument("--port", type=int)
parser.add_argument("--api-key")
parser.add_argument("--jinja", action="store_true")
parser.add_argument("-c")
parser.add_argument("--threads")
parser.add_argument("--chat-template-file")
args = parser.parse_args()
MODE = os.environ.get("FAKE_MODE", "good")


def call(name, arguments):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": "call_x", "type": "function",
         "function": {"name": name, "arguments": json.dumps(arguments)}}]}


def answer(messages):
    last = messages[-1]
    if MODE == "bad":
        return call("list_servers", {})
    if last["role"] == "tool":
        failed = [s["slug"] for s in json.loads(last["content"]) if s["state"] == "failed"]
        return call("restart_server", {"server": failed[0]})
    text = last["content"]
    if text.startswith("Restart the server called"):
        return call("restart_server", {"server": re.search(r"called (\w+)", text).group(1)})
    if "log lines" in text:
        return call("get_server_logs", {"server": "github", "lines": 50})
    if text.startswith("Which servers"):
        return call("list_servers", {})
    return {"role": "assistant", "content": "Paris"}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply(200 if self.path == "/health" else 404, {"status": "ok"})

    def do_POST(self):
        if self.headers.get("Authorization") != f"Bearer {args.api_key}":
            return self.reply(401, {"error": "bad key"})
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.reply(200, {"choices": [{"message": answer(body["messages"])}]})


ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
