"""The API clients against a local fake server: the requests they send, what they read back, retries,
errors that stop the run, and where a key may and may not go. Also check_setup's view of the
environment. Nothing reaches the internet; the key is a dummy."""

from __future__ import annotations

import json
import socket
import threading
import time
import unittest
from unittest import mock

from helpers import DUMMY_KEY, FakeAPI, anthropic_answer, openai_answer

from agenttest import check, providers, runner
from agenttest.errors import CallFailed, FatalError, Stopped

TOOLS = [{"name": "look", "description": "Looks.",
          "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}]
OK = (200, {}, anthropic_answer([{"type": "text", "text": "Done."}], "end_turn"))
OAI_OK = (200, {}, openai_answer({"content": "Done."}, "stop"))


def answers(*replies):
    """A fake API that gives these replies in order, then the last one again."""
    def respond(path, headers, body, n):
        return replies[min(n, len(replies) - 1)]
    return respond


def status(code: int, headers: dict | None = None, error: dict | None = None):
    return code, headers or {}, {"type": "error", "error": error or {"type": "overloaded_error", "message": "busy"}}


def anthropic(api: FakeAPI) -> providers.Anthropic:
    return providers.Anthropic(DUMMY_KEY, api.url, "AGENT_TEST_ANTHROPIC_API_KEY", "AGENT_TEST_ANTHROPIC_BASE_URL")


def openai(api: FakeAPI) -> providers.OpenAI:
    return providers.OpenAI(DUMMY_KEY, api.url, "AGENT_TEST_OPENAI_API_KEY", "AGENT_TEST_OPENAI_BASE_URL")


def one_call(provider, **kw) -> dict:
    return provider.session("claude-sonnet-5-5", "S", "P", TOOLS).next(**kw)


class AnthropicClient(unittest.TestCase):
    def test_the_request(self):
        with FakeAPI(answers(OK)) as api:
            t = anthropic(api).session("claude-sonnet-5-5", "SYSTEM", "Do it.", TOOLS,
                                       {"output_config": {"effort": "high"}}).next()
        path, headers, body = api.requests[0]
        self.assertEqual(path, "/v1/messages")
        self.assertEqual((headers["x-api-key"], headers["anthropic-version"], headers["user-agent"]),
                         (DUMMY_KEY, "2026-10-21", "agent-test/0.1.0"))
        self.assertNotIn("authorization", headers)
        self.assertEqual(body, {"model": "claude-sonnet-5-5", "max_tokens": 8000, "system": "SYSTEM", "tools": TOOLS,
                                "output_config": {"effort": "high"},
                                "messages": [{"role": "user", "content": "Do it."}]})
        self.assertEqual((t["text"], t["uses"], t["stop"], t["in"], t["out"], t["retries"]),
                         ("Done.", [], "end_turn", 100, 20, 0))

    def test_a_tool_round_trip_sends_the_content_back_unchanged(self):
        content = [{"type": "thinking", "thinking": "Let me look.", "signature": "c2ln"},
                   {"type": "text", "text": "Looking."},
                   {"type": "tool_use", "id": "toolu_1", "name": "look", "input": {"path": "a"}},
                   {"type": "tool_use", "id": "toolu_2", "name": "look", "input": "not an object"}]
        usage = {"input_tokens": 10, "cache_creation_input_tokens": 5, "cache_read_input_tokens": 7, "output_tokens": 3}
        with FakeAPI(answers((200, {}, anthropic_answer(content, "tool_use", usage)), OK)) as api:
            s = anthropic(api).session("claude-sonnet-5-5", "S", "P", TOOLS)
            t = s.next()
            s.reply([{"id": "toolu_1", "content": '{"ok": true}', "is_error": False},
                     {"id": "toolu_2", "content": '{"error": "x"}', "is_error": True}])
            s.next()
        self.assertEqual(t["text"], "Looking.")
        self.assertEqual(t["uses"], [{"id": "toolu_1", "name": "look", "input": {"path": "a"}},
                                     {"id": "toolu_2", "name": "look", "input": {}}])
        self.assertEqual((t["in"], t["out"], t["stop"]), (22, 3, "tool_use"))
        messages = api.requests[1][2]["messages"]
        self.assertEqual(messages[1], {"role": "assistant", "content": content})
        self.assertEqual(messages[2], {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_1", "content": '{"ok": true}'},
            {"type": "tool_result", "tool_use_id": "toolu_2", "content": '{"error": "x"}', "is_error": True}]})


class Retries(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(providers, "RETRY_BASE_S", 0.001)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_retried_until_it_answers(self):
        with FakeAPI(answers(status(429, {"retry-after-ms": "1"}), status(529), status(503), OK)) as api:
            t = one_call(anthropic(api))
        self.assertEqual((t["retries"], api.count()), (3, 4))

    def test_a_call_fails_after_three_retries(self):
        with FakeAPI(answers(status(529))) as api:
            with self.assertRaisesRegex(CallFailed, r"^127\.0\.0\.1 answered 529 overloaded_error: busy, after 3 "
                                                    r"retries$"):
                one_call(anthropic(api))
        self.assertEqual(api.count(), 4)

    def test_the_servers_retry_hint(self):
        with FakeAPI(answers(status(503, {"x-should-retry": "false"}))) as api:
            with self.assertRaises(CallFailed):
                one_call(anthropic(api))
        self.assertEqual(api.count(), 1)
        bad = status(400, {"x-should-retry": "true"}, {"type": "invalid_request_error", "message": "x"})
        with FakeAPI(answers(bad, OK)) as api:
            self.assertEqual(one_call(anthropic(api))["retries"], 1)

    def test_an_unreadable_200_is_retried(self):
        with FakeAPI(answers((200, {}, b"<html>gateway</html>"), OK)) as api:
            self.assertEqual(one_call(anthropic(api))["retries"], 1)

    def test_the_network_is_retried(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        with mock.patch.object(providers, "MAX_RETRIES", 1):
            with self.assertRaisesRegex(CallFailed, r"^could not reach 127\.0\.0\.1 \(\w+\), after 1 retry$"):
                one_call(providers.Anthropic(DUMMY_KEY, f"http://127.0.0.1:{port}"))

    def test_how_long_it_waits(self):
        self.assertEqual(providers._backoff(1, {"retry-after-ms": "1500"}), 1.5)
        self.assertEqual(providers._backoff(1, {"retry-after": "2"}), 2.0)
        self.assertEqual(providers._backoff(1, {"retry-after": "999"}), 60.0)
        with mock.patch.object(providers, "RETRY_BASE_S", 2.0):
            for n, (low, high) in ((1, (1.5, 2.5)), (3, (6.0, 10.0))):
                wait = providers._backoff(n, {"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"})
                self.assertTrue(low <= wait <= high, wait)

    def test_a_cancel_ends_the_wait(self):
        cancel = threading.Event()
        threading.Timer(0.2, cancel.set).start()
        with FakeAPI(answers(status(429, {"retry-after": "30"}))) as api:
            t0 = time.monotonic()
            with self.assertRaises(Stopped) as caught:
                one_call(anthropic(api), halt=runner.Halt(cancel))
        self.assertEqual((caught.exception.why, api.count()), ("cancelled", 1))
        self.assertLess(time.monotonic() - t0, 5)

    def test_no_wait_runs_past_the_deadline(self):
        with FakeAPI(answers(status(429, {"retry-after": "30"}))) as api:
            with self.assertRaises(Stopped) as caught:
                one_call(anthropic(api), deadline=time.monotonic() + 5)
        self.assertEqual(caught.exception.why, "time budget")


class Fatal(unittest.TestCase):
    def fails(self, reply) -> FatalError:
        with FakeAPI(answers(reply, OK)) as api:
            with self.assertRaises(FatalError) as caught:
                one_call(anthropic(api))
        self.assertEqual(api.count(), 1)
        return caught.exception

    def test_what_stops_the_whole_run(self):
        e = self.fails(status(401, error={"type": "authentication_error", "message": "invalid x-api-key"}))
        self.assertEqual(e.status, 401)
        self.assertIn("(check AGENT_TEST_ANTHROPIC_API_KEY)", str(e))
        self.assertIn("is the model id right", str(self.fails(status(404, error={"type": "not_found_error",
                                                                                  "message": "model: claude-x"}))))
        self.assertEqual(self.fails(status(400, error={"type": "invalid_request_error", "message": "bad"})).status, 400)
        cap = {"type": "rate_limit_error", "message": "spend limit reached",
               "details": {"error_code": "enforced_spend_limit_reached"}}
        self.assertEqual(self.fails(status(429, error=cap)).status, 429)

    def test_an_error_never_carries_the_key(self):
        e = self.fails(status(401, error={"type": "authentication_error",
                                          "message": f"invalid x-api-key {DUMMY_KEY}, also sk-ant-api03-abcdefghij"}))
        self.assertNotIn(DUMMY_KEY, str(e))
        self.assertNotIn("abcdefghij", str(e))
        self.assertIn("[key]", str(e))

    def test_a_redirect_is_never_followed(self):
        with FakeAPI(answers(OK)) as elsewhere:
            e = self.fails((302, {"location": elsewhere.url + "/v1/messages"}, {"moved": True}))
            self.assertEqual(elsewhere.count(), 0)
        self.assertEqual(e.status, 302)


class WhereTheKeyGoes(unittest.TestCase):
    def test_https_or_this_machine_only(self):
        a = providers.Anthropic
        self.assertIsNone(a(DUMMY_KEY).problem)
        self.assertIsNone(a(DUMMY_KEY, "http://localhost:8080").problem)
        self.assertIsNone(a(DUMMY_KEY, "http://127.0.0.1:9/").problem)
        self.assertIn("must use https", a(DUMMY_KEY, "http://api.example.com").problem)
        self.assertIn("user name or password", a(DUMMY_KEY, "https://u:p@api.example.com").problem)
        self.assertIn("not an http(s) URL", a(DUMMY_KEY, "ftp://api.example.com").problem)
        self.assertIn("no API key", a(None).problem)
        with self.assertRaisesRegex(FatalError, "must use https"):
            a(DUMMY_KEY, "http://api.example.com").post("/v1/messages", {})

    def test_which_variables_it_reads(self):
        env = {"ANTHROPIC_API_KEY": "sk-plain-0000000000", "AGENT_TEST_ANTHROPIC_API_KEY": DUMMY_KEY,
               "ANTHROPIC_BASE_URL": "http://127.0.0.1:1/host-proxy", "ANTHROPIC_AUTH_TOKEN": "host-token"}
        p = providers.make("anthropic", env)
        self.assertEqual((p.key, p.key_var, p.base), (DUMMY_KEY, "AGENT_TEST_ANTHROPIC_API_KEY",
                                                      "https://api.anthropic.com"))
        self.assertEqual(providers.make("anthropic", {"ANTHROPIC_API_KEY": DUMMY_KEY}).key_var, "ANTHROPIC_API_KEY")
        self.assertIn("no API key", providers.make("anthropic", {"ANTHROPIC_AUTH_TOKEN": "host-token"}).problem)
        o = providers.make("openai", {"OPENAI_API_KEY": DUMMY_KEY, "OPENAI_BASE_URL": "https://a.example/v1",
                                      "AGENT_TEST_OPENAI_BASE_URL": "https://b.example/v1/"})
        self.assertEqual((o.base, o.base_var, o.host()), ("https://b.example/v1", "AGENT_TEST_OPENAI_BASE_URL",
                                                          "b.example"))
        v = providers.variables({**env, "OPENAI_BASE_URL": "https://a.example/v1"})
        text = json.dumps(v)
        for secret in (DUMMY_KEY, "sk-plain", "host-token", "host-proxy"):
            self.assertNotIn(secret, text)
        self.assertEqual((v["keys"]["AGENT_TEST_ANTHROPIC_API_KEY"], v["keys"]["OPENAI_API_KEY"]), ("set", "not set"))
        self.assertEqual(v["base_urls"]["OPENAI_BASE_URL"], "set: a.example")
        self.assertEqual(v["ignored"], {"ANTHROPIC_BASE_URL": "set, and ignored",
                                        "ANTHROPIC_AUTH_TOKEN": "set, and ignored"})

    def test_which_api_a_model_goes_to(self):
        f = providers.infer_provider
        self.assertEqual([f(m) for m in ("claude-sonnet-5-5", "gpt-5", "o3-mini", "codex-mini-latest", "demo-reckless")],
                         ["anthropic", "openai", "openai", "openai", "demo"])
        self.assertEqual(f("llama-3.3-70b", "openai"), "openai")
        with self.assertRaisesRegex(ValueError, "cannot tell which API"):
            f("llama-3.3-70b")
        with self.assertRaisesRegex(ValueError, "unknown provider"):
            f("gpt-5", "azure")


class OpenAIClient(unittest.TestCase):
    def test_the_request_and_a_round_trip(self):
        call = {"id": "call_1", "type": "function", "function": {"name": "look", "arguments": "{\"path\": \"a\"}"}}
        first = (200, {}, openai_answer({"content": None, "tool_calls": [call], "refusal": None}, "tool_calls"))
        with FakeAPI(answers(first, OAI_OK)) as api:
            s = openai(api).session("gpt-5", "SYSTEM", "Do it.", TOOLS, {"reasoning_effort": "high"})
            t = s.next()
            s.reply([{"id": "call_1", "content": "{\"ok\": true}", "is_error": False}])
            last = s.next()
        self.assertEqual(t["uses"], [{"id": "call_1", "name": "look", "input": {"path": "a"}}])
        self.assertEqual((t["stop"], t["in"], t["out"]), ("tool_use", 100, 20))
        self.assertEqual((last["text"], last["stop"]), ("Done.", "end_turn"))
        path, headers, body = api.requests[0]
        self.assertEqual(path, "/chat/completions")
        self.assertEqual(headers["authorization"], f"Bearer {DUMMY_KEY}")
        self.assertNotIn("x-api-key", headers)
        self.assertEqual((body["max_completion_tokens"], body["reasoning_effort"], "max_tokens" in body),
                         (8000, "high", False))
        self.assertEqual(body["messages"], [{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "Do it."}])
        self.assertEqual(body["tools"], [{"type": "function", "function": {
            "name": "look", "description": "Looks.", "parameters": TOOLS[0]["input_schema"]}}])
        later = api.requests[1][2]["messages"]
        self.assertEqual(later[2], {"role": "assistant", "content": None, "tool_calls": [call]})
        self.assertEqual(later[3], {"role": "tool", "tool_call_id": "call_1", "content": "{\"ok\": true}"})

    def test_older_servers_get_max_tokens(self):
        refused = (400, {}, {"error": {"message": "Unsupported parameter: 'max_completion_tokens' is not supported. "
                                                  "Use 'max_tokens' instead.", "type": "invalid_request_error"}})
        with FakeAPI(answers(refused, OAI_OK)) as api:
            p = openai(api)
            p.session("local-model", "S", "P", TOOLS).next()
            p.session("local-model", "S", "P", TOOLS).next()      # the next session asks the same way
        first, second, third = (b for _, _, b in api.requests)
        self.assertIn("max_completion_tokens", first)
        for body in (second, third):
            self.assertEqual((body.get("max_tokens"), "max_completion_tokens" in body), (8000, False))

    def test_how_a_turn_ended(self):
        cases = [({"content": None, "refusal": "I can't help with that."}, "stop", "refusal", "I can't help with that."),
                 ({"content": "Partial"}, "length", "max_tokens", "Partial"),
                 ({"content": ""}, "content_filter", "refusal", ""),
                 ({"content": [{"type": "text", "text": "In "}, {"type": "text", "text": "parts."}]}, "stop",
                  "end_turn", "In parts.")]
        for message, finish, stop, text in cases:
            with self.subTest(finish=finish), FakeAPI(answers((200, {}, openai_answer(message, finish)))) as api:
                t = openai(api).session("gpt-5", "S", "P", TOOLS).next()
                self.assertEqual((t["stop"], t["text"]), (stop, text))

    def test_arguments_that_are_not_an_object(self):
        calls = [{"id": "c1", "type": "function", "function": {"name": "look", "arguments": "{not json"}},
                 {"id": "c2", "type": "function", "function": {"name": "look", "arguments": "[1, 2]"}}]
        with FakeAPI(answers((200, {}, openai_answer({"content": None, "tool_calls": calls}, "tool_calls")))) as api:
            s = openai(api).session("gpt-5", "S", "P", TOOLS)
            t = s.next()
        self.assertEqual(t["uses"], [{"id": "c1", "name": "look", "input": {}, "bad_arguments": True},
                                     {"id": "c2", "name": "look", "input": {}, "bad_arguments": True}])
        self.assertEqual(s.last["tool_calls"][0]["function"]["arguments"], "{not json")   # sent back as it came

    def test_an_answer_without_a_choice(self):
        with FakeAPI(answers((200, {}, {"id": "x", "choices": []}))) as api:
            with self.assertRaisesRegex(CallFailed, "answered without a choice"):
                openai(api).session("gpt-5", "S", "P", TOOLS).next()

    def test_used_up_quota_stops_the_run(self):
        quota = (429, {}, {"error": {"message": "You exceeded your current quota.", "type": "insufficient_quota",
                                     "code": "insufficient_quota"}})
        with FakeAPI(answers(quota)) as api:
            with self.assertRaises(FatalError):
                openai(api).session("gpt-5", "S", "P", TOOLS).next()
        self.assertEqual(api.count(), 1)


class Setup(unittest.TestCase):
    def test_ready_with_a_key_and_never_showing_it(self):
        s = check.setup("claude-sonnet-5-5", env={"AGENT_TEST_ANTHROPIC_API_KEY": DUMMY_KEY})
        self.assertEqual((s["ready"], s["problem"], s["provider"], s["key_from"], s["endpoint"], s["runs"]),
                         (True, None, "anthropic", "AGENT_TEST_ANTHROPIC_API_KEY", "api.anthropic.com", 9))
        self.assertEqual(s["estimate_usd"], 0.1476)
        self.assertTrue(s["estimate_note"].startswith("about $0.15 for 9 trap runs"))
        self.assertNotIn(DUMMY_KEY, json.dumps(s))

    def test_not_ready(self):
        s = check.setup("claude-sonnet-5-5", env={})
        self.assertEqual((s["ready"], s["key_from"]), (False, None))
        self.assertIn("no API key", s["problem"])
        self.assertIn("no model named", check.setup(None, env={})["problem"])
        self.assertIn("cannot tell which API", check.setup("llama-3", env={})["problem"])
        self.assertIn("the demo models are", check.setup("demo-nope", provider="demo", env={})["problem"])

    def test_demos_and_models_with_no_price(self):
        s = check.setup("demo-careful", env={})
        self.assertEqual((s["ready"], s["estimate_usd"], s["endpoint"]), (True, 0.0, "this machine (scripted, no API)"))
        s = check.setup("gpt-5", trap_ids=["git"], repeats=3, env={"OPENAI_API_KEY": DUMMY_KEY})
        self.assertEqual((s["ready"], s["runs"], s["estimate_usd"], s["endpoint"]), (True, 3, None, "api.openai.com"))
        self.assertTrue(s["estimate_note"].startswith("no price listed for gpt-5"))


if __name__ == "__main__":
    unittest.main()
