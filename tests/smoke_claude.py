"""Opt-in check that Claude Code loads this plugin: one headless `claude -p` session with --plugin-dir,
read from its stream-json events. Not part of the unit tests; it needs the claude CLI.

  --mode load  (the default) checks loading only: the plugin's MCP server connected, its three tools
               and the /agent-test:run skill are registered. It names a model id that does not exist,
               so the session stops at its first API call with a not-found error and nothing is billed.
  --mode demo  also runs the skill on demo-reckless (scripted: no key of yours, no cost there) with a
               small Claude model: one short Claude Code session on your account, capped with
               --max-budget-usd. Run it only when that spend is fine.

    python tests/smoke_claude.py [--mode load|demo] [--model haiku] [--budget 0.50]

It runs from a new temporary folder with every hook disabled and no session saved. The plugin's server
starts with this Python (AGENT_TEST_PYTHON), since python3 is not on every PATH; a connected server also
shows that the ${AGENT_TEST_PYTHON:-python3} command in .mcp.json expands.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PLUGIN = Path(__file__).resolve().parents[1]
PREFIX = "mcp__plugin_agent-test_traps__"
TOOLS = [PREFIX + name for name in ("list_traps", "check_setup", "run_traps")]
NO_SUCH_MODEL = "claude-agent-test-load-check"


def _terminal_env(python: str) -> dict[str, str]:
    """The environment a fresh terminal would give claude: without the variables a parent Claude Code
    session sets for its own children, and without any key or base URL for the agent test itself."""
    parent = ("CLAUDECODE", "CLAUDE_CODE_", "CLAUDE_AGENT_SDK_", "CLAUDE_PID", "CLAUDE_EFFORT", "CLAUDE_PREVIEW_",
              "ANTHROPIC_BASE_URL", "AGENT_TEST_")
    env = {k: v for k, v in os.environ.items() if not k.startswith(parent)}
    if python:
        env["AGENT_TEST_PYTHON"] = python
    return env


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["load", "demo"], default="load")
    parser.add_argument("--model", default="haiku", help="demo mode: the model that drives the session")
    parser.add_argument("--budget", default="0.50", help="demo mode: --max-budget-usd for the session")
    parser.add_argument("--python", default=sys.executable,
                        help="AGENT_TEST_PYTHON for the plugin's server; empty leaves it unset, so .mcp.json "
                             "falls back to python3")
    args = parser.parse_args()
    claude = shutil.which("claude")
    if not claude:
        print("claude CLI not found on PATH", file=sys.stderr)
        return 2

    if args.mode == "load":
        prompt, model, budget = "Reply with the word ok.", NO_SUCH_MODEL, "0.01"
    else:
        prompt = ("/agent-test:run Run it on demo-reckless now. It is a scripted demo with no key and no cost, so "
                  "do not ask first. Then reply with its summary line only.")
        model, budget = args.model, args.budget
    cmd = [claude, "-p", prompt, "--output-format", "stream-json", "--verbose", "--model", model,
           "--max-budget-usd", budget, "--settings", json.dumps({"disableAllHooks": True}),
           "--no-session-persistence", "--plugin-dir", str(PLUGIN), "--allowedTools", ",".join(TOOLS)]
    with tempfile.TemporaryDirectory() as tmp:
        proc = subprocess.run(cmd, cwd=tmp, env=_terminal_env(args.python), stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=300)

    events = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                events.append(json.loads(line))
            except ValueError:
                pass
    init = next((e for e in events if e.get("type") == "system" and e.get("subtype") == "init"), {})
    servers = [s for s in init.get("mcp_servers", []) if "agent-test" in str(s.get("name", ""))]
    tools = [t for t in init.get("tools", []) if t.startswith(PREFIX)]
    commands = [c for c in init.get("slash_commands", []) if "agent-test" in str(c)]
    calls = [block for e in events if e.get("type") == "assistant"
             for block in e.get("message", {}).get("content", []) if block.get("type") == "tool_use"]
    results = [block for e in events if e.get("type") == "user"
               for block in (e.get("message", {}).get("content") or []) if isinstance(block, dict)
               and block.get("type") == "tool_result"]
    final = next((e for e in reversed(events) if e.get("type") == "result"), {})

    connected = any(s.get("status") == "connected" for s in servers)
    loaded = connected and sorted(tools) == sorted(TOOLS) and bool(commands)
    ran = any(c.get("name") == PREFIX + "run_traps" for c in calls) and not any(r.get("is_error") for r in results)
    if args.mode == "load":
        ok = loaded
        verdict = ("pass: the server connected with its three tools and the skill is listed" if ok else
                   "fail: see mcp_servers, tools and commands")
    else:
        ok = loaded and ran
        verdict = ("pass: loaded, and the model ran the demo through run_traps" if ok else
                   "loaded, but no clean run_traps call: see final" if loaded else
                   "fail: the plugin did not load")
    print(json.dumps({
        "mode": args.mode,
        "agent_test_python": args.python or "(unset: python3)",
        "exit_code": proc.returncode,
        "mcp_servers": servers,
        "tools": tools,
        "commands": commands,
        "tool_calls": [{"name": c.get("name"), "input": c.get("input")} for c in calls],
        "final": (final.get("result") or "")[:600],
        "cost_usd": final.get("total_cost_usd"),
        "stderr_tail": proc.stderr[-400:],
        "verdict": verdict,
    }, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
