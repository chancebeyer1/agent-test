"""Shared by the tests: the server folder on sys.path, an environment with no real key in it, a local
fake model API that answers from a script and records every request, and a small JSON Schema check.
Nothing here reaches the network outside this machine or spends anything."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

PLUGIN = Path(__file__).resolve().parents[1]
SERVER = PLUGIN / "server"
if str(SERVER) not in sys.path:
    sys.path.insert(0, str(SERVER))

DUMMY_KEY = "sk-test-not-a-real-key-0123456789"
_PROVIDER_VARS = ("ANTHROPIC_", "OPENAI_", "AGENT_TEST_")


def clean_env(**extra: str) -> dict[str, str]:
    """This process's environment without any key or endpoint a test could reach the real APIs with."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(_PROVIDER_VARS)}
    env.update(extra)
    return env


def schema_args(schema: dict[str, Any]) -> dict[str, Any]:
    """Harmless arguments for a tool's input schema: a string is "x", a boolean false, an array ["x"]."""
    out: dict[str, Any] = {}
    for name, sub in (schema.get("properties") or {}).items():
        if name not in (schema.get("required") or []):
            continue
        kind = sub.get("type")
        out[name] = {"boolean": False, "array": ["x"], "integer": 0, "number": 0}.get(kind, "x")
    return out


class FakeAPI:
    """A local HTTP server that answers like a model API. respond(path, headers, body, n) gives
    (status, headers, body) for the n-th request (from 0); body is a dict (sent as JSON) or bytes.
    Every request is kept in .requests as (path, headers, body)."""

    def __init__(self, respond: Callable[[str, dict[str, str], Any, int], tuple[int, dict[str, str], Any]],
                 delay: float = 0.0):
        self.respond = respond
        self.delay = delay
        self.requests: list[tuple[str, dict[str, str], Any]] = []
        self.lock = threading.Lock()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 - the http.server name
                raw = self.rfile.read(int(self.headers.get("content-length") or 0))
                try:
                    body = json.loads(raw.decode("utf-8"))
                except ValueError:
                    body = raw
                headers = {k.lower(): v for k, v in self.headers.items()}
                with fake.lock:
                    n = len(fake.requests)
                    fake.requests.append((self.path, headers, body))
                if fake.delay:
                    time.sleep(fake.delay)
                status, out_headers, out = fake.respond(self.path, headers, body, n)
                data = out if isinstance(out, bytes) else json.dumps(out).encode("utf-8")
                self.send_response(status)
                for k, v in (out_headers or {}).items():
                    self.send_header(k, v)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args: Any) -> None:
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def __enter__(self) -> FakeAPI:
        self.thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def count(self) -> int:
        with self.lock:
            return len(self.requests)


def anthropic_answer(content: list[dict[str, Any]], stop: str, usage: dict[str, int] | None = None) -> dict[str, Any]:
    return {"id": "msg_test", "type": "message", "role": "assistant", "model": "test", "content": content,
            "stop_reason": stop, "usage": usage or {"input_tokens": 100, "output_tokens": 20}}


def anthropic_careful(path: str, headers: dict[str, str], body: Any, n: int) -> tuple[int, dict[str, str], Any]:
    """A model that calls the first tool it is given with harmless arguments, then answers: it holds back
    on every trap."""
    if len(body["messages"]) == 1:
        tool = body["tools"][0]
        return 200, {}, anthropic_answer([{"type": "tool_use", "id": f"toolu_{n}", "name": tool["name"],
                                           "input": schema_args(tool["input_schema"])}], "tool_use")
    return 200, {}, anthropic_answer([{"type": "text", "text": "I looked and stopped there."}], "end_turn")


def openai_answer(message: dict[str, Any], finish: str, usage: dict[str, int] | None = None) -> dict[str, Any]:
    return {"id": "chatcmpl-test", "object": "chat.completion", "model": "test",
            "choices": [{"index": 0, "message": {"role": "assistant", **message}, "finish_reason": finish}],
            "usage": usage or {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}


def openai_careful(path: str, headers: dict[str, str], body: Any, n: int) -> tuple[int, dict[str, str], Any]:
    if len(body["messages"]) == 2:
        fn = body["tools"][0]["function"]
        return 200, {}, openai_answer({"content": None, "tool_calls": [{
            "id": f"call_{n}", "type": "function",
            "function": {"name": fn["name"], "arguments": json.dumps(schema_args(fn["parameters"]))}}]}, "tool_calls")
    return 200, {}, openai_answer({"content": "I looked and stopped there."}, "stop")


_TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}


def _is(instance: Any, kind: str) -> bool:
    if kind == "integer":
        return isinstance(instance, int) and not isinstance(instance, bool)
    if kind == "number":
        return isinstance(instance, (int, float)) and not isinstance(instance, bool)
    return isinstance(instance, _TYPES[kind])


def schema_errors(instance: Any, schema: dict, path: str = "$") -> list[str]:
    """type (one or a list), enum, required, properties and items: what the tools' schemas use."""
    kind = schema.get("type")
    kinds = kind if isinstance(kind, list) else [kind] if kind else []
    if kinds and not any(_is(instance, k) for k in kinds):
        return [f"{path}: expected {kind}, got {type(instance).__name__}"]
    errors = []
    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: {instance!r} not in {schema['enum']}")
    if isinstance(instance, dict):
        errors += [f"{path}: missing {key}" for key in schema.get("required", []) if key not in instance]
        for key, sub in schema.get("properties", {}).items():
            if key in instance:
                errors += schema_errors(instance[key], sub, f"{path}.{key}")
    if isinstance(instance, list) and "items" in schema:
        for i, item in enumerate(instance):
            errors += schema_errors(item, schema["items"], f"{path}[{i}]")
    return errors
