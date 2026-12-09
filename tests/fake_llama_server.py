#!/usr/bin/env python3
"""A stand-in for llama-server, for testing the check offline.

Speaks just enough OpenAI Chat Completions for pydantic-ai. FAKE_MODE=good answers every
case correctly; FAKE_MODE=bad calls the wrong tool. Once it has the server list,
FAKE_MODE=reads_first reads github's logs before restarting it, and FAKE_MODE=restarts_twice
restarts github and then search. Like the real server it requires its
API key, and it refuses a request that doesn't turn thinking off (the seed entries ask for it).
"""

import argparse
import json
import os
import re
import time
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
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": f"call_{time.monotonic_ns()}", "type": "function",
         "function": {"name": name, "arguments": json.dumps(arguments)}}]}


def text(content):
    return {"role": "assistant", "content": content}


def answer(messages):
    last = messages[-1]
    asked = next(m["content"] for m in messages if m["role"] == "user")
    if last["role"] == "tool":
        result = last["content"]
        if MODE == "bad" or not asked.startswith("Restart whichever"):
            return text("Done.")
        if '"slug"' in result:
            failed = [s["slug"] for s in json.loads(result) if s["state"] == "failed"]
            if MODE == "reads_first":
                return call("get_server_logs", {"server": failed[0]})
            return call("restart_server", {"server": failed[0]})
        if MODE == "reads_first" and result.startswith("[github]"):
            return call("restart_server", {"server": "github"})
        if MODE == "restarts_twice" and result == "Restarted github.":
            return call("restart_server", {"server": "search"})
        return text("Done.")
    if MODE == "bad":
        return call("list_servers", {})
    prompt = last["content"]
    if prompt.startswith("Restart the server called"):
        return call("restart_server", {"server": re.search(r"called (\w+)", prompt).group(1)})
    if "log lines" in prompt:
        return call("get_server_logs", {"server": "github", "lines": 50})
    if prompt.startswith("Which servers"):
        return call("list_servers", {})
    return text("Paris")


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
            return self.reply(401, {"error": {"message": "bad key"}})
        if self.path != "/v1/chat/completions":
            return self.reply(404, {"error": {"message": "not found"}})
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body.get("chat_template_kwargs") != {"enable_thinking": False}:
            return self.reply(400, {"error": {"message": "thinking was not turned off"}})
        message = answer(body["messages"])
        self.reply(200, {
            "id": "chatcmpl-fake", "object": "chat.completion", "created": int(time.time()),
            "model": body.get("model", "fake"),
            "choices": [{"index": 0, "message": message,
                         "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})


ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
