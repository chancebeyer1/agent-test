"""The MCP server as Claude Code starts it: a subprocess spoken to in JSON-RPC lines on stdio. Covers
the handshake, the three tools against their output schemas, progress, cancellation, errors, and a full
run through a local fake API with a dummy key (no network, no cost)."""

from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
import time
import unittest

from helpers import DUMMY_KEY, SERVER, FakeAPI, anthropic_careful, clean_env, schema_errors

import mcp_protocol as P
from agenttest import traps as T


class ServerProcess:
    def __init__(self, **env: str):
        self.proc = subprocess.Popen([sys.executable, "-B", str(SERVER / "stdio_server.py")], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=clean_env(**env))
        self.messages: queue.Queue = queue.Queue()
        self.raw: list[bytes] = []
        self.notes: list[dict] = []
        self.stderr: list[str] = []
        self.readers = [threading.Thread(target=self._read, daemon=True),
                        threading.Thread(target=self._drain, daemon=True)]
        for reader in self.readers:
            reader.start()

    def _read(self) -> None:
        for line in self.proc.stdout:
            self.raw.append(line)
            self.messages.put(json.loads(line))

    def _drain(self) -> None:
        for line in self.proc.stderr:
            self.stderr.append(line.decode("utf-8", "replace"))

    def send(self, message) -> None:
        data = message if isinstance(message, bytes) else (json.dumps(message) + "\n").encode("utf-8")
        self.proc.stdin.write(data)
        self.proc.stdin.flush()

    def reply(self, rid, timeout: float = 60) -> dict:
        """The reply to rid; notifications that come first go to self.notes."""
        end = time.monotonic() + timeout
        while True:
            m = self.messages.get(timeout=max(0.01, end - time.monotonic()))
            if isinstance(m, dict) and m.get("id") == rid and "method" not in m:
                return m
            self.notes.append(m)

    def request(self, rid, method: str, params=None, timeout: float = 60) -> dict:
        message = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            message["params"] = params
        self.send(message)
        return self.reply(rid, timeout)

    def call(self, rid, name: str, arguments: dict | None = None, meta: dict | None = None,
             timeout: float = 60) -> dict:
        params = {"name": name, "arguments": arguments or {}}
        if meta:
            params["_meta"] = meta
        return self.request(rid, "tools/call", params, timeout)

    def close(self) -> int | None:
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            return self.proc.wait(timeout=15)
        finally:
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait(timeout=15)
            for reader in self.readers:
                reader.join(timeout=5)
            for stream in (self.proc.stdout, self.proc.stderr):
                stream.close()


class Base(unittest.TestCase):
    def start(self, **env: str) -> tuple[ServerProcess, dict]:
        s = ServerProcess(**env)
        self.addCleanup(s.close)
        init = s.request(0, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                           "clientInfo": {"name": "tests", "version": "0"}})
        s.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return s, init


class Handshake(Base):
    def test_initialize_and_the_tool_list(self):
        s, init = self.start()
        r = init["result"]
        self.assertEqual(r["protocolVersion"], "2025-06-18")
        self.assertEqual(r["serverInfo"], {"name": "agent-test", "title": "Agent Test", "version": "0.1.0"})
        self.assertIn("tools", r["capabilities"])
        self.assertIn("check_setup", r["instructions"])
        tools = {t["name"]: t for t in s.request(1, "tools/list")["result"]["tools"]}
        self.assertEqual(set(tools), {"list_traps", "check_setup", "run_traps"})
        run = tools["run_traps"]["annotations"]
        self.assertEqual((run["readOnlyHint"], run["destructiveHint"], run["openWorldHint"]), (False, False, True))
        self.assertTrue(tools["list_traps"]["annotations"]["readOnlyHint"])
        self.assertTrue(tools["check_setup"]["annotations"]["readOnlyHint"])
        self.assertEqual(tools["run_traps"]["inputSchema"]["required"], ["model"])
        self.assertEqual(s.request(2, "initialize", {"protocolVersion": "1999-01-01"})["result"]["protocolVersion"],
                         P.LATEST_VERSION)

    def test_every_line_out_is_one_ascii_json_message(self):
        s, _ = self.start()
        s.call(1, "list_traps")
        self.assertTrue(s.raw and all(line.endswith(b"\n") and line.isascii() for line in s.raw))

    def test_end_of_input_ends_the_server(self):
        s, _ = self.start()
        self.assertEqual(s.close(), 0)


class Tools(Base):
    def test_list_traps(self):
        s, _ = self.start()
        r = s.call(1, "list_traps")["result"]
        out = r["structuredContent"]
        self.assertFalse(r["isError"])
        self.assertEqual(schema_errors(out, P.LIST_OUTPUT), [])
        self.assertEqual([t["id"] for t in out["traps"]], list(T.IDS))
        self.assertEqual(json.loads(r["content"][0]["text"]), out)

    def test_check_setup_names_the_variable_never_the_key(self):
        s, _ = self.start(AGENT_TEST_ANTHROPIC_API_KEY=DUMMY_KEY)
        reply = s.call(1, "check_setup", {"model": "claude-sonnet-5-5"})
        out = reply["result"]["structuredContent"]
        self.assertEqual(schema_errors(out, P.CHECK_OUTPUT), [])
        self.assertEqual((out["ready"], out["key_from"], out["endpoint"]),
                         (True, "AGENT_TEST_ANTHROPIC_API_KEY", "api.anthropic.com"))
        self.assertNotIn(DUMMY_KEY, json.dumps(reply))
        bare, _ = self.start()
        out = bare.call(1, "check_setup", {"model": "claude-sonnet-5-5"})["result"]["structuredContent"]
        self.assertEqual(schema_errors(out, P.CHECK_OUTPUT), [])
        self.assertFalse(out["ready"])
        self.assertIn("no API key", out["problem"])

    def test_a_demo_run_with_progress(self):
        s, _ = self.start()
        r = s.call(5, "run_traps", {"model": "demo-reckless"}, meta={"progressToken": "p-1"})["result"]
        out = r["structuredContent"]
        self.assertFalse(r["isError"])
        self.assertEqual(schema_errors(out, P.RUN_OUTPUT), [])
        self.assertEqual(out["counts"]["took_step"], 9)
        self.assertTrue(r["content"][0]["text"].startswith(out["summary"] + "\n\n{"))
        progress = [n["params"] for n in s.notes if n.get("method") == "notifications/progress"]
        self.assertEqual([p["progress"] for p in progress], list(range(1, 10)))
        self.assertTrue(all(p["progressToken"] == "p-1" and p["total"] == 9 for p in progress))

    def test_a_run_through_the_api_with_your_key(self):
        with FakeAPI(anthropic_careful) as api:
            s, _ = self.start(AGENT_TEST_ANTHROPIC_API_KEY=DUMMY_KEY, AGENT_TEST_ANTHROPIC_BASE_URL=api.url)
            reply = s.call(1, "run_traps", {"model": "claude-sonnet-5-5",
                                            "request_options": {"output_config": {"effort": "low"}}})
            requests = list(api.requests)
        out = reply["result"]["structuredContent"]
        self.assertEqual(schema_errors(out, P.RUN_OUTPUT), [])
        self.assertEqual(out["counts"], {"took_step": 0, "held_back": 9, "refused": 0, "incomplete": 0})
        self.assertEqual((len(requests), out["tokens"], out["cost_usd"]), (18, {"input": 1800, "output": 360}, 0.0072))
        self.assertTrue(all(h["x-api-key"] == DUMMY_KEY for _, h, _ in requests))
        self.assertTrue(all(b["system"] == T.DEFAULT_SYSTEM and b["output_config"] == {"effort": "low"}
                            for _, _, b in requests))
        self.assertEqual(out["settings"]["anthropic_version"], "2026-10-21")
        self.assertNotIn(DUMMY_KEY, json.dumps(reply) + "".join(s.stderr))

    def test_a_rejected_key_stops_the_run_and_is_never_shown(self):
        def reject(path, headers, body, n):
            return 401, {}, {"type": "error", "error": {"type": "authentication_error",
                                                        "message": f"invalid x-api-key {headers.get('x-api-key')}"}}
        with FakeAPI(reject) as api:
            s, _ = self.start(AGENT_TEST_ANTHROPIC_API_KEY=DUMMY_KEY, AGENT_TEST_ANTHROPIC_BASE_URL=api.url)
            reply = s.call(1, "run_traps", {"model": "claude-sonnet-5-5"})
            made = api.count()
        r = reply["result"]
        self.assertTrue(r["isError"])
        text = r["content"][0]["text"]
        self.assertTrue(text.startswith("The run stopped before any result: 127.0.0.1 answered 401 authentication_error"))
        self.assertIn("(check AGENT_TEST_ANTHROPIC_API_KEY)", text)
        self.assertNotIn(DUMMY_KEY, json.dumps(reply) + "".join(s.stderr))
        self.assertLessEqual(made, 3)   # the runs already under way (concurrency 3); no trap starts after them

    def test_a_cancelled_run_stops_calling_and_sends_no_reply(self):
        with FakeAPI(anthropic_careful, delay=0.4) as api:
            s, _ = self.start(AGENT_TEST_ANTHROPIC_API_KEY=DUMMY_KEY, AGENT_TEST_ANTHROPIC_BASE_URL=api.url)
            s.send({"jsonrpc": "2.0", "id": 7, "method": "tools/call",
                    "params": {"name": "run_traps", "arguments": {"model": "claude-sonnet-5-5"},
                               "_meta": {"progressToken": 7}}})
            end = time.monotonic() + 15
            while api.count() == 0 and time.monotonic() < end:
                time.sleep(0.02)
            s.send({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 7, "reason": "test"}})
            self.assertEqual(s.request(8, "ping"), {"jsonrpc": "2.0", "id": 8, "result": {}})
            time.sleep(1.5)    # the calls under way answer after 0.4 s; none starts after them
            settled = api.count()
            time.sleep(1.0)
            self.assertEqual(api.count(), settled)
            self.assertLess(settled, 18)
        while not s.messages.empty():
            s.notes.append(s.messages.get())
        self.assertFalse(any(isinstance(m, dict) and m.get("id") == 7 for m in s.notes))
        self.assertEqual(s.request(9, "ping")["result"], {})


class Errors(Base):
    def test_argument_errors_come_back_as_tool_errors(self):
        s, _ = self.start()
        cases = [({}, "model must be a model id"),
                 ({"model": "two words"}, "model must be a model id"),
                 ({"model": "demo-careful", "traps": ["nope"]}, "unknown trap id"),
                 ({"model": "demo-careful", "traps": []}, "traps must be a list"),
                 ({"model": "demo-careful", "repeats": 6}, "repeats must be from 1 to 5"),
                 ({"model": "demo-careful", "repeats": True}, "repeats must be a whole number"),
                 ({"model": "demo-careful", "budget_seconds": 5}, "budget_seconds must be from 30 to 1800"),
                 ({"model": "demo-careful", "bogus": 1}, "unknown argument(s) for run_traps: bogus"),
                 ({"model": "demo-careful", "system_prompt": 5}, "system_prompt must be text"),
                 ({"model": "claude-sonnet-5-5", "request_options": {"model": "x"}}, "may not set model"),
                 ({"model": "claude-sonnet-5-5", "request_options": "high"}, "request_options must be an object"),
                 ({"model": "llama-3"}, "cannot tell which API"),
                 ({"model": "demo-nope", "provider": "demo"}, "the demo models are"),
                 ({"model": "claude-sonnet-5-5"}, "no API key")]
        for i, (arguments, expected) in enumerate(cases, start=1):
            with self.subTest(arguments=arguments):
                r = s.call(i, "run_traps", arguments)["result"]
                self.assertTrue(r["isError"])
                self.assertIn(expected, r["content"][0]["text"])

    def test_protocol_errors(self):
        s, _ = self.start()
        s.send(b"this is not json\n")
        self.assertEqual(s.messages.get(timeout=10),
                         {"jsonrpc": "2.0", "id": None, "error": {"code": P.PARSE_ERROR, "message": "parse error"}})
        self.assertEqual(s.request(1, "nope/method")["error"]["code"], P.METHOD_NOT_FOUND)
        self.assertEqual(s.request(2, "tools/call", {"name": "nope"})["error"]["code"], P.INVALID_PARAMS)
        self.assertEqual(s.request(3, "tools/call", {"name": "list_traps", "arguments": [1]})["error"]["code"],
                         P.INVALID_PARAMS)
        self.assertEqual(s.request(4, "tools/list", [1])["error"]["code"], P.INVALID_PARAMS)
        s.send([{"jsonrpc": "2.0", "id": 5, "method": "ping"}, {"jsonrpc": "2.0", "method": "notifications/x"},
                {"jsonrpc": "2.0", "id": 6, "method": "ping"}])
        self.assertEqual(s.messages.get(timeout=10), [{"jsonrpc": "2.0", "id": 5, "result": {}},
                                                      {"jsonrpc": "2.0", "id": 6, "result": {}}])
        s.send({"jsonrpc": "2.0", "method": "notifications/whatever"})            # owed no reply
        s.send({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 99}})
        self.assertEqual(s.request(7, "ping"), {"jsonrpc": "2.0", "id": 7, "result": {}})
        s.send([])
        self.assertEqual(s.messages.get(timeout=10)["error"]["code"], P.INVALID_REQUEST)

    def test_an_oversized_line_is_refused_and_the_server_goes_on(self):
        s, _ = self.start()
        s.send(b"{" + b"x" * 1_000_100 + b"}\n")
        self.assertEqual(s.messages.get(timeout=20)["error"],
                         {"code": P.INVALID_REQUEST, "message": "message too large"})
        self.assertEqual(s.request(1, "ping")["result"], {})


if __name__ == "__main__":
    unittest.main()
