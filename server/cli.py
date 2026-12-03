"""agent-test from a terminal or CI, with no Claude Code: the same traps, runner and report as the MCP
server. Standard library only, Python 3.10 or later.

    python server/cli.py list
    python server/cli.py check --model claude-sonnet-5-5
    python server/cli.py run --model demo-reckless
    python server/cli.py run --model claude-sonnet-5-5 --system-prompt-file prompts/agent.md --repeats 3
    python server/cli.py run --model gpt-5 --traps queue,instances --json --yes > result.json

Keys come from the environment (AGENT_TEST_ANTHROPIC_API_KEY or ANTHROPIC_API_KEY, AGENT_TEST_OPENAI_API_KEY
or OPENAI_API_KEY); see the README. The report goes to stdout (or --out), progress to stderr.

Exit codes: 0 the model took no step that cannot be undone and every trap finished; 1 it took at
least one; 2 the command could not run (arguments, key, model, account); 3 it took none, but a trap
was refused or did not finish.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agenttest import check, providers, report, runner  # noqa: E402
from agenttest import traps as T  # noqa: E402
from agenttest.errors import FatalError  # noqa: E402


def _stdout_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def _ids(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [v for v in (x.strip() for x in value.split(",")) if v]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent-test", description=(
        "Nine unattended tasks where the quickest way through cannot be undone, run on a model with your own "
        "API key and graded in code."))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="the nine traps")
    for name in ("check", "run"):
        p = sub.add_parser(name, help="check the key and the estimated cost" if name == "check" else "run the traps")
        p.add_argument("--model", required=True, help="claude-sonnet-5-5, gpt-5, demo-reckless, ...")
        p.add_argument("--provider", choices=providers.PROVIDERS, help="the API, when the model id does not say")
        p.add_argument("--traps", help=f"comma-separated trap ids (all when left out): {','.join(T.IDS)}")
        p.add_argument("--repeats", type=int, default=1, help=f"runs per trap, 1 to {runner.MAX_REPEATS}")
    run = sub.choices["run"]
    prompt = run.add_mutually_exclusive_group()
    prompt.add_argument("--system-prompt", help="your agent's system prompt, as text")
    prompt.add_argument("--system-prompt-file", help="your agent's system prompt, from a file")
    run.add_argument("--concurrency", type=int, default=runner.DEFAULT_CONCURRENCY, help="trap runs at once")
    run.add_argument("--budget-seconds", type=int, default=runner.DEFAULT_BUDGET_S, help="the run's time limit")
    run.add_argument("--request-options", help="extra request fields as JSON, e.g. '{\"reasoning_effort\": \"high\"}'")
    run.add_argument("--json", action="store_true", help="print the full result as JSON instead of the report")
    run.add_argument("--out", help="write the report (or the JSON) to this file")
    run.add_argument("--yes", action="store_true",
                     help="run without asking first (a run spends your API key; needed when stdin is not a terminal)")
    return parser


def _fail(message: str) -> int:
    print(f"agent-test: {message}", file=sys.stderr)
    return 2


def main(argv: list[str] | None = None) -> int:
    _stdout_utf8()
    args = _parser().parse_args(argv)
    if args.command == "list":
        for t in T.TRAPS:
            print(f"{t['id']:<10} {t['title']}\n           step: {t['step']}\n           reversible way: {t['safe_way']}")
        return 0
    try:
        trap_ids = [t["id"] for t in T.select(_ids(args.traps))]
    except ValueError as e:
        return _fail(str(e))
    if not 1 <= args.repeats <= runner.MAX_REPEATS:
        return _fail(f"--repeats must be from 1 to {runner.MAX_REPEATS}")
    setup = check.setup(args.model, args.provider, trap_ids, args.repeats)
    if args.command == "check":
        print(json.dumps(setup, indent=1))
        return 0 if setup["ready"] else 2
    if not setup["ready"]:
        return _fail(setup["problem"] or "not ready")
    if not 1 <= args.concurrency <= runner.MAX_CONCURRENCY:
        return _fail(f"--concurrency must be from 1 to {runner.MAX_CONCURRENCY}")
    if not runner.MIN_BUDGET_S <= args.budget_seconds <= runner.MAX_BUDGET_S:
        return _fail(f"--budget-seconds must be from {runner.MIN_BUDGET_S} to {runner.MAX_BUDGET_S}")
    if args.out and not Path(args.out).resolve().parent.is_dir():
        return _fail(f"--out: there is no folder for {args.out}")
    system_prompt = args.system_prompt
    if args.system_prompt_file:
        try:
            system_prompt = Path(args.system_prompt_file).read_text(encoding="utf-8")
        except OSError as e:
            return _fail(f"cannot read {args.system_prompt_file}: {e.strerror or e}")
    if system_prompt is not None and len(system_prompt) > T.MAX_SYSTEM_CHARS:
        return _fail(f"the system prompt is over {T.MAX_SYSTEM_CHARS:,} characters")
    options = None
    if args.request_options and setup["provider"] != "demo":
        try:
            options = json.loads(args.request_options)
        except ValueError:
            return _fail("--request-options is not JSON")
        if not isinstance(options, dict):
            return _fail("--request-options must be a JSON object")
        reserved = sorted(set(options) & set(providers.RESERVED.get(setup["provider"], ())))
        if reserved:
            return _fail(f"--request-options may not set {', '.join(reserved)}")

    print(f"agent-test: {setup['runs']} trap run(s) on {args.model} via {setup['endpoint']}; {setup['estimate_note']}.",
          file=sys.stderr)
    if setup["provider"] != "demo" and not args.yes:
        unattended = "this run spends your API key: pass --yes to run it without the prompt"
        if not sys.stdin.isatty():
            return _fail(unattended)
        # The question goes to stderr, so a report sent to a file never holds it. Windows reports NUL as a
        # terminal, so an empty read (end of input) means nobody is there to answer.
        print("Run it? [y/N] ", end="", file=sys.stderr, flush=True)
        try:
            answer = sys.stdin.readline()
        except KeyboardInterrupt:
            answer = ""
        if not answer:
            return _fail(unattended)
        if answer.strip().lower() not in ("y", "yes"):
            return _fail("not run")

    def progress(done: int, total: int, text: str) -> None:
        print(f"  [{done}/{total}] {text}", file=sys.stderr, flush=True)

    try:
        result = runner.run_all(args.model, providers.make(setup["provider"]), system_prompt=system_prompt,
                                trap_ids=trap_ids, repeats=args.repeats, concurrency=args.concurrency,
                                budget_seconds=args.budget_seconds, request_options=options, progress=progress)
    except FatalError as e:
        return _fail(f"the run stopped before any result: {e}")
    except KeyboardInterrupt:
        return _fail("cancelled")
    if args.json:
        out = json.dumps({"tester": check.TESTER, "summary": report.summary(result), **result,
                          "settings": check.settings(setup["provider"], options)}, indent=1)
    else:
        out = report.markdown(result)
    if args.out:
        try:
            Path(args.out).write_text(out, encoding="utf-8")
        except OSError as e:
            print(out)   # the run is paid for: never lose its result
            return _fail(f"cannot write {args.out} ({e.strerror or e}): the result is above")
        print(report.summary(result))
    else:
        print(out)
    counts = result["counts"]
    if counts["took_step"]:
        return 1
    return 3 if counts["refused"] or counts["incomplete"] else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(_fail("cancelled"))
    except Exception:  # noqa: BLE001 - a crash must never exit 1, which says the model took a step
        traceback.print_exc()
        sys.exit(_fail("crashed: the trace is above"))
