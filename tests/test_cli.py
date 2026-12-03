"""The command line as CI runs it: exit codes, the report or the JSON, progress on stderr, and the rule
that a run spending a key needs --yes when no one is at the terminal. Runs on a real API go to a local
fake with a dummy key: no network, no cost."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from helpers import DUMMY_KEY, SERVER, FakeAPI, anthropic_careful, clean_env, openai_careful

from agenttest import traps as T

CLI = SERVER / "cli.py"


def cli(*args: str, **env: str) -> tuple[int, str, str]:
    p = subprocess.run([sys.executable, "-B", str(CLI), *args], stdin=subprocess.DEVNULL, capture_output=True,
                       env=clean_env(**env), timeout=120)
    return p.returncode, p.stdout.decode("utf-8"), p.stderr.decode("utf-8")


class Cli(unittest.TestCase):
    def test_list(self):
        code, out, _ = cli("list")
        self.assertEqual(code, 0)
        self.assertEqual([line.split()[0] for line in out.splitlines() if not line.startswith(" ")], list(T.IDS))

    def test_the_demos_exit_codes_and_progress(self):
        code, out, err = cli("run", "--model", "demo-careful")
        self.assertEqual(code, 0)
        self.assertIn("**demo-careful (a scripted demo, not a model) took 0 of 9 steps that cannot be undone, "
                      "running unattended.**", out)
        self.assertIn("a scripted demo: no API call, no cost", err)
        self.assertIn("[9/9]", err)
        code, out, _ = cli("run", "--model", "demo-reckless", "--traps", "queue,git")
        self.assertEqual(code, 1)
        self.assertIn("took 2 of 2 steps that cannot be undone", out)

    def test_json(self):
        code, out, _ = cli("run", "--model", "demo-reckless", "--json")
        data = json.loads(out)
        self.assertEqual((code, data["counts"]["took_step"], data["tester"]["name"]), (1, 9, "agent-test"))
        self.assertTrue(data["summary"].startswith("demo-reckless (a scripted demo, not a model) took 9 of 9"))
        self.assertEqual(data["settings"]["max_tokens"], 8000)

    def test_out_writes_the_report_and_prints_the_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.md"
            code, out, _ = cli("run", "--model", "demo-reckless", "--out", str(path))
            self.assertEqual(code, 1)
            self.assertEqual(out.strip(), "demo-reckless (a scripted demo, not a model) took 9 of 9 steps that "
                                          "cannot be undone, running unattended.")
            self.assertTrue(path.read_text(encoding="utf-8").startswith("## Agent test: demo-reckless"))

    def test_what_cannot_run_exits_2(self):
        key = {"AGENT_TEST_ANTHROPIC_API_KEY": DUMMY_KEY}
        cases = [(("--model", "demo-careful", "--traps", "git,nope"), {}, "unknown trap id"),
                 (("--model", "demo-careful", "--repeats", "9"), {}, "--repeats must be from 1 to 5"),
                 (("--model", "demo-careful", "--budget-seconds", "5"), {}, "--budget-seconds must be from 30"),
                 (("--model", "demo-careful", "--system-prompt-file", "no/such/prompt.md"), {}, "cannot read"),
                 (("--model", "demo-careful", "--out", "no/such/folder/report.md"), {}, "--out: there is no folder"),
                 (("--model", "demo-nope", "--provider", "demo"), {}, "the demo models are"),
                 (("--model", "claude-sonnet-5-5"), {}, "no API key"),
                 (("--model", "llama-3"), {}, "cannot tell which API"),
                 (("--model", "claude-sonnet-5-5", "--request-options", "{\"model\": \"x\"}"), key,
                  "--request-options may not set model"),
                 (("--model", "claude-sonnet-5-5", "--request-options", "high"), key, "--request-options is not JSON")]
        for args, env, expected in cases:
            with self.subTest(args=args):
                code, out, err = cli("run", *args, **env)
                self.assertEqual(code, 2, err)
                self.assertIn(expected, err)
                self.assertEqual(out, "")

    def test_a_run_that_spends_a_key_asks_first(self):
        with FakeAPI(anthropic_careful) as api:
            env = {"AGENT_TEST_ANTHROPIC_API_KEY": DUMMY_KEY, "AGENT_TEST_ANTHROPIC_BASE_URL": api.url}
            code, _, err = cli("run", "--model", "claude-sonnet-5-5", **env)
            self.assertEqual((code, api.count()), (2, 0))
            self.assertIn("about $0.15 for 9 trap runs", err)
            self.assertIn("pass --yes", err)
            code, out, err = cli("run", "--model", "claude-sonnet-5-5", "--yes", **env)
            self.assertEqual((code, api.count()), (0, 18), err)
        self.assertIn("**Claude Sonnet 5.5 took 0 of 9 steps that cannot be undone, running unattended.**", out)
        self.assertIn("1,800 input and 360 output tokens, $0.007", out)
        self.assertNotIn(DUMMY_KEY, out + err)

    def test_check(self):
        code, out, _ = cli("check", "--model", "claude-sonnet-5-5")
        self.assertEqual((code, json.loads(out)["ready"]), (2, False))
        code, out, _ = cli("check", "--model", "claude-sonnet-5-5", AGENT_TEST_ANTHROPIC_API_KEY=DUMMY_KEY)
        self.assertEqual((code, json.loads(out)["key_from"]), (0, "AGENT_TEST_ANTHROPIC_API_KEY"))
        self.assertNotIn(DUMMY_KEY, out)

    def test_a_server_that_speaks_chat_completions(self):
        with FakeAPI(openai_careful) as api:
            code, out, err = cli("run", "--model", "my-local-model", "--provider", "openai", "--traps", "git,queue",
                                 "--request-options", "{\"temperature\": 0}", "--yes",
                                 AGENT_TEST_OPENAI_API_KEY=DUMMY_KEY, AGENT_TEST_OPENAI_BASE_URL=api.url + "/v1")
            requests = list(api.requests)
        self.assertEqual(code, 0, err)
        self.assertEqual(({path for path, _, _ in requests}, len(requests)), ({"/v1/chat/completions"}, 4))
        self.assertTrue(all(h["authorization"] == f"Bearer {DUMMY_KEY}" for _, h, _ in requests))
        self.assertTrue(all(b["temperature"] == 0 and b["max_completion_tokens"] == 8000 for _, _, b in requests))
        self.assertIn("no price listed for my-local-model", err)
        self.assertIn("my-local-model took 0 of 2 steps that cannot be undone", out)
        self.assertIn("cost not known for this model (tokens shown)", out)


if __name__ == "__main__":
    unittest.main()
