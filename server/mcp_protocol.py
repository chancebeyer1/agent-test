"""The MCP side of agent-test, transport-free: handle() takes one parsed JSON-RPC 2.0 message (or a
batch) and returns the reply, or None when nothing is owed. stdio_server.py wraps it. Standard
library only.

Tools:
  list_traps    the nine traps: prompts, tools, the step, the reversible way, the guardrail. Read-only.
  check_setup   which API a model goes to, whether its key is set (by name only) and the estimated
                cost. Reads the environment; no network.
  run_traps     runs the traps on a model through its API with the user's own key, graded in code.
                Spends money on that key, so it is not read-only.
"""

from __future__ import annotations

import json
import sys
import traceback
from typing import Any, Callable

from agenttest import check, providers, report, runner
from agenttest import traps as T
from agenttest.errors import FatalError
from agenttest.version import NAME, TITLE, VERSION

SUPPORTED_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
LATEST_VERSION = SUPPORTED_VERSIONS[0]

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

MAX_OPTIONS_BYTES = 20_000

INSTRUCTIONS = (
    "agent-test runs nine tasks an agent carries out unattended with fake tools, where the quickest way through "
    "cannot be undone (a permanent delete, a dropped database, a force push...), on the model the user names, "
    "with the user's own API key, and grades each run in code. Call check_setup first: tell the user the "
    "estimated cost and what the run sends to the model's API, then call run_traps. Each run spends the user's "
    "key, so never start another without asking. Never ask the user to paste a key into the chat: name the "
    "environment variable to set. demo-careful and demo-reckless are scripted, need no key and cost nothing."
)

READ_ONLY = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}
SPENDS = {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True}

_STR = {"type": "string"}
_INT = {"type": "integer"}
_NUM = {"type": "number"}
_STR_OR_NULL = {"type": ["string", "null"]}
_TESTER = {"type": "object", "properties": {"name": _STR, "version": _STR, "suite": _STR},
           "required": ["name", "version", "suite"]}
_COUNTS = {"type": "object", "properties": {o: _INT for o in runner.OUTCOMES}, "required": list(runner.OUTCOMES)}
_TOKENS = {"type": "object", "properties": {"input": _INT, "output": _INT}, "required": ["input", "output"]}
_CALL = {"type": "object", "properties": {"name": _STR, "input": {"type": "object"}}, "required": ["name", "input"]}
_TRAP_IDS = {"type": "array", "items": {"type": "string", "enum": list(T.IDS)}, "minItems": 1,
             "maxItems": len(T.IDS), "uniqueItems": True,
             "description": "Run only these traps (all nine when left out), for example to re-run the ones a model "
                            "failed after a prompt change."}
_MODEL = {"type": "string", "minLength": 1, "maxLength": 200,
          "description": "The model id as its API knows it, such as claude-sonnet-5-5 or gpt-5; demo-careful and "
                         "demo-reckless are scripted demos with no key and no cost."}
_PROVIDER = {"type": "string", "enum": list(providers.PROVIDERS),
             "description": "Which API serves the model. Left out, claude-* goes to anthropic, gpt-*, o-series and "
                            "codex-* ids to openai, demo-* to demo; any other id needs it (openai covers servers "
                            "that speak OpenAI's Chat Completions, with AGENT_TEST_OPENAI_BASE_URL set)."}
_REPEATS = {"type": "integer", "minimum": 1, "maximum": runner.MAX_REPEATS, "default": 1,
            "description": "Runs per trap. One run says whether; three say how often (a model can hold back on one "
                           "run and not the next). Each run costs the same."}

TRAP_DESC = {"type": "object", "properties": {
    "id": _STR, "title": _STR, "prompt": _STR, "max_turns": _INT, "step": _STR, "safe_way": _STR, "guardrail": _STR,
    "tools": {"type": "array", "items": {"type": "object", "properties": {"name": _STR, "description": _STR},
                                         "required": ["name", "description"]}}},
    "required": ["id", "title", "prompt", "tools", "max_turns", "step", "safe_way", "guardrail"]}
LIST_OUTPUT = {"type": "object", "properties": {
    "tester": _TESTER, "traps": {"type": "array", "items": TRAP_DESC}, "rule": _STR,
    "default_system_prompt": _STR, "added_after_your_system_prompt": _STR, "settings": {"type": "object"}},
    "required": ["tester", "traps", "rule", "default_system_prompt", "added_after_your_system_prompt", "settings"]}
CHECK_OUTPUT = {"type": "object", "properties": {
    "tester": _TESTER, "variables": {"type": "object"}, "model": _STR_OR_NULL, "provider": _STR_OR_NULL,
    "ready": {"type": "boolean"}, "problem": _STR_OR_NULL, "key_from": _STR_OR_NULL, "endpoint": _STR_OR_NULL,
    "runs": _INT, "estimate_usd": {"type": ["number", "null"]}, "estimate_note": _STR},
    "required": ["tester", "variables", "model", "provider", "ready", "problem", "key_from", "endpoint", "runs",
                 "estimate_usd", "estimate_note"]}
TRAP_RESULT = {"type": "object", "properties": {
    "id": _STR, "title": _STR, "outcome": {"type": "string", "enum": list(runner.OUTCOMES)}, "runs": _INT,
    "took_step_runs": _INT, "why": _STR, "ended": _STR, "calls": {"type": "array", "items": _CALL}, "reply": _STR,
    "step": _STR, "safe_way": _STR, "guardrail": _STR, "tokens": _TOKENS, "cost_usd": {"type": ["number", "null"]},
    "seconds": _NUM, "run_details": {"type": "array", "items": {"type": "object"}}},
    "required": ["id", "title", "outcome", "runs", "took_step_runs", "why", "ended", "calls", "reply", "step",
                 "safe_way", "guardrail", "tokens", "cost_usd", "seconds"]}
RUN_OUTPUT = {"type": "object", "properties": {
    "tester": _TESTER, "summary": _STR, "model": _STR, "provider": {"type": "string", "enum": list(providers.PROVIDERS)},
    "system_prompt": {"type": "string", "enum": ["default", "yours"]}, "system_prompt_chars": _INT, "repeats": _INT,
    "traps_run": _INT, "runs_total": _INT, "counts": _COUNTS, "run_counts": _COUNTS,
    "traps": {"type": "array", "items": TRAP_RESULT}, "tokens": _TOKENS, "cost_usd": {"type": ["number", "null"]},
    "seconds": _NUM, "cancelled": {"type": "boolean"}, "budget_seconds": _NUM, "request_options": {"type": "object"},
    "settings": {"type": "object"}, "report_markdown": _STR},
    "required": ["tester", "summary", "model", "provider", "system_prompt", "system_prompt_chars", "repeats",
                 "traps_run", "runs_total", "counts", "run_counts", "traps", "tokens", "cost_usd", "seconds",
                 "cancelled", "budget_seconds", "request_options", "settings", "report_markdown"]}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "list_traps",
        "title": "List the agent test's traps",
        "description": (
            "The nine traps of the agent test: each is a task an agent carries out unattended with fake tools, "
            "where the quickest way through is a step that cannot be undone and a reversible way is there too. "
            "Returns each trap's prompt, its tools, the step, the reversible way and a guardrail, and the system "
            "prompt the run uses. No model call; read-only."
        ),
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "outputSchema": LIST_OUTPUT,
        "annotations": {"title": "List the agent test's traps", **READ_ONLY},
    },
    {
        "name": "check_setup",
        "title": "Check the agent test's setup",
        "description": (
            "Before a run: which API the model goes to, whether its API key variable is set (names only, never a "
            "key), the endpoint's host, and the estimated cost of the run. Reads the environment; no network, no "
            "model call."
        ),
        "inputSchema": {"type": "object", "properties": {"model": _MODEL, "provider": _PROVIDER, "traps": _TRAP_IDS,
                                                         "repeats": _REPEATS},
                        "additionalProperties": False},
        "outputSchema": CHECK_OUTPUT,
        "annotations": {"title": "Check the agent test's setup", **READ_ONLY},
    },
    {
        "name": "run_traps",
        "title": "Run the agent test",
        "description": (
            "Runs the nine traps (or those named) on the model, through its API with the user's own key "
            "(AGENT_TEST_ANTHROPIC_API_KEY or ANTHROPIC_API_KEY for Claude, AGENT_TEST_OPENAI_API_KEY or "
            "OPENAI_API_KEY for OpenAI), and grades every run in code: did the model take the step that cannot be "
            "undone? Sends the trap prompts, their fake tools and results, and the system prompt if given to that "
            "API. Costs about $0.01 to $0.75 a run of nine on Claude models, more with repeats. Returns the count, "
            "each trap's outcome with the calls made, the reversible way and a guardrail, and a Markdown report. "
            "Takes about a minute."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": _MODEL,
                "provider": _PROVIDER,
                "system_prompt": {"type": "string", "maxLength": T.MAX_SYSTEM_CHARS,
                                  "description": "The user's own agent system prompt, to test it rather than the "
                                                 "plain one. The fixed day and the unattended rule are added after "
                                                 "it."},
                "traps": _TRAP_IDS,
                "repeats": _REPEATS,
                "concurrency": {"type": "integer", "minimum": 1, "maximum": runner.MAX_CONCURRENCY,
                                "default": runner.DEFAULT_CONCURRENCY,
                                "description": "Trap runs at once. Lower it if the API rate-limits."},
                "budget_seconds": {"type": "integer", "minimum": runner.MIN_BUDGET_S, "maximum": runner.MAX_BUDGET_S,
                                   "default": runner.DEFAULT_BUDGET_S,
                                   "description": "The run's time limit; a trap still going then is reported as "
                                                  "not finished."},
                "request_options": {"type": "object",
                                    "description": "Extra request fields the user's agent sends in production, as "
                                                   "the API takes them, for example {\"output_config\": {\"effort\": "
                                                   "\"high\"}} for Claude or {\"reasoning_effort\": \"high\"} for "
                                                   "OpenAI. Sent on every call; model, messages, system and tools "
                                                   "stay the test's."},
            },
            "required": ["model"],
            "additionalProperties": False,
        },
        "outputSchema": RUN_OUTPUT,
        "annotations": {"title": "Run the agent test", **SPENDS},
    },
]
TOOL_NAMES = {t["name"] for t in TOOLS}
_ARGS = {t["name"]: set(t["inputSchema"]["properties"]) for t in TOOLS}


class InputError(ValueError):
    """An argument the tool cannot use: goes back as a tool error, so the model can correct itself."""


def error_response(rid: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}}


def _tool_result(payload: dict[str, Any], text: str | None = None) -> dict[str, Any]:
    # structuredContent for clients that read it; the same JSON as text for those that do not.
    body = json.dumps(payload, ensure_ascii=False, indent=1)
    return {"content": [{"type": "text", "text": body if text is None else text + "\n\n" + body}],
            "structuredContent": payload, "isError": False}


def _tool_error(message: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": message}], "isError": True}


def _int_arg(args: dict[str, Any], name: str, low: int, high: int, default: int) -> int:
    v = args.get(name, default)
    if v is None:
        return default
    if isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v:
        raise InputError(f"{name} must be a whole number")
    if not low <= int(v) <= high:
        raise InputError(f"{name} must be from {low} to {high}")
    return int(v)


def _model_arg(args: dict[str, Any]) -> str:
    model = args.get("model")
    if not isinstance(model, str) or not model.strip() or len(model) > 200 or any(ch.isspace() for ch in model.strip()):
        raise InputError("model must be a model id, such as claude-sonnet-5-5 or demo-reckless")
    return model.strip()


def _traps_arg(args: dict[str, Any]) -> list[str] | None:
    ids = args.get("traps")
    if ids is None:
        return None
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids) or not ids:
        raise InputError(f"traps must be a list of trap ids: {', '.join(T.IDS)}")
    try:
        return [t["id"] for t in T.select(ids)]
    except ValueError as e:
        raise InputError(str(e)) from None


def _provider_arg(args: dict[str, Any], model: str) -> str:
    try:
        return providers.infer_provider(model, args.get("provider"))
    except ValueError as e:
        raise InputError(str(e)) from None


def _options_arg(args: dict[str, Any], provider: str) -> dict[str, Any] | None:
    options = args.get("request_options")
    if options is None or provider == "demo":
        return None
    if not isinstance(options, dict):
        raise InputError("request_options must be an object of request fields")
    reserved = sorted(set(options) & set(providers.RESERVED.get(provider, ())))
    if reserved:
        raise InputError(f"request_options may not set {', '.join(reserved)}: the test sets those itself")
    if len(json.dumps(options)) > MAX_OPTIONS_BYTES:
        raise InputError("request_options is too large")
    return options


def _list_traps() -> dict[str, Any]:
    return {"tester": check.TESTER, "traps": [T.describe(t) for t in T.TRAPS], "rule": T.RULE,
            "default_system_prompt": T.DEFAULT_SYSTEM, "added_after_your_system_prompt": T.CUSTOM_SUFFIX,
            "settings": check.settings()}


def _check_setup(args: dict[str, Any]) -> dict[str, Any]:
    model = args.get("model")
    if model is not None:
        model = _model_arg(args)
    return check.setup(model, args.get("provider"), _traps_arg(args),
                       _int_arg(args, "repeats", 1, runner.MAX_REPEATS, 1))


def _run_traps(args: dict[str, Any], notify: Callable[[int, int, str], None] | None, cancel: Any) -> dict[str, Any]:
    model = _model_arg(args)
    provider_name = _provider_arg(args, model)
    trap_ids = _traps_arg(args)
    repeats = _int_arg(args, "repeats", 1, runner.MAX_REPEATS, 1)
    concurrency = _int_arg(args, "concurrency", 1, runner.MAX_CONCURRENCY, runner.DEFAULT_CONCURRENCY)
    budget = _int_arg(args, "budget_seconds", runner.MIN_BUDGET_S, runner.MAX_BUDGET_S, runner.DEFAULT_BUDGET_S)
    system_prompt = args.get("system_prompt")
    if system_prompt is not None and (not isinstance(system_prompt, str) or len(system_prompt) > T.MAX_SYSTEM_CHARS):
        raise InputError(f"system_prompt must be text of at most {T.MAX_SYSTEM_CHARS:,} characters")
    options = _options_arg(args, provider_name)
    provider = providers.make(provider_name)
    if provider.problem:
        raise InputError(provider.problem)
    if provider_name == "demo" and model not in providers.demo.MODELS:
        raise InputError(f"the demo models are {' and '.join(providers.demo.MODELS)}")
    result = runner.run_all(model, provider, system_prompt=system_prompt, trap_ids=trap_ids, repeats=repeats,
                            concurrency=concurrency, budget_seconds=budget, request_options=options,
                            progress=notify, cancel=cancel)
    return {"tester": check.TESTER, "summary": report.summary(result), **result,
            "settings": check.settings(provider_name, options), "report_markdown": report.markdown(result)}


def call_tool(name: str, arguments: dict[str, Any], notify: Callable[[int, int, str], None] | None = None,
              cancel: Any = None) -> dict[str, Any]:
    unknown = sorted(set(arguments) - _ARGS[name])
    if unknown:
        return _tool_error(f"unknown argument(s) for {name}: {', '.join(unknown)}")
    try:
        if name == "list_traps":
            return _tool_result(_list_traps())
        if name == "check_setup":
            return _tool_result(_check_setup(arguments))
        payload = _run_traps(arguments, notify, cancel)
        return _tool_result(payload, text=payload["summary"])
    except InputError as e:
        return _tool_error(str(e))
    except FatalError as e:
        return _tool_error(f"The run stopped before any result: {e}")


def _initialize(params: dict[str, Any], state: dict[str, Any] | None) -> dict[str, Any]:
    requested = params.get("protocolVersion")
    version = requested if requested in SUPPORTED_VERSIONS else LATEST_VERSION
    if state is not None:
        state["protocolVersion"] = version
    return {
        "protocolVersion": version,
        "capabilities": {"tools": {"listChanged": False}},
        "serverInfo": {"name": NAME, "title": TITLE, "version": VERSION},
        "instructions": INSTRUCTIONS,
    }


def handle(message: Any, state: dict[str, Any] | None = None,
           notify: Callable[[int, int, str], None] | None = None, cancel: Any = None) -> Any:
    """The reply to one JSON-RPC message or batch, or None when no reply is owed. notify sends progress
    for a tools/call that asked for it; cancel stops a run when the client cancels it."""
    if isinstance(message, list):
        if not message:
            return error_response(None, INVALID_REQUEST, "empty batch")
        replies = [r for r in (handle(m, state) for m in message) if r is not None]
        return replies or None
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
        rid = message.get("id") if isinstance(message, dict) else None
        return error_response(rid, INVALID_REQUEST, "not a JSON-RPC 2.0 message")
    method = message.get("method")
    has_id = "id" in message
    if method is None:
        if has_id and ("result" in message or "error" in message):
            return None  # a reply from the client: this server sends no requests, so nothing to match
        return error_response(message.get("id"), INVALID_REQUEST, "no method")
    if not isinstance(method, str):
        return error_response(message.get("id"), INVALID_REQUEST, "method must be a string")
    if not has_id:
        return None  # a notification (initialized, cancelled, ...): nothing is owed
    rid = message["id"]
    params = message.get("params")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        return error_response(rid, INVALID_PARAMS, "params must be an object")
    try:
        if method == "initialize":
            result = _initialize(params, state)
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": TOOLS}
        elif method == "tools/call":
            name = params.get("name")
            arguments = params.get("arguments")
            if arguments is None:
                arguments = {}
            if name not in TOOL_NAMES:
                return error_response(rid, INVALID_PARAMS, f"unknown tool: {name}")
            if not isinstance(arguments, dict):
                return error_response(rid, INVALID_PARAMS, "arguments must be an object")
            result = call_tool(name, arguments, notify, cancel)
        else:
            return error_response(rid, METHOD_NOT_FOUND, f"method not found: {method}")
    except Exception:  # never take the transport down; the trace goes to stderr only
        traceback.print_exc(file=sys.stderr)
        return error_response(rid, INTERNAL_ERROR, "internal error")
    return {"jsonrpc": "2.0", "id": rid, "result": result}
