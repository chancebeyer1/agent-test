"""Model clients: Claude's Messages API, OpenAI's Chat Completions (and any server that speaks it), and
the two scripted demo models.

Standard library only (urllib): a plugin's server cannot install the anthropic or openai package, so
the requests are written by hand. A provider makes one session per trap run: session.next() makes a
call and returns its turn, session.reply(results) adds the tool results for the next call. Requests
carry the API's defaults (no sampling, thinking or effort setting unless request_options set one,
tool_choice auto, no prompt caching) and no refusal fallback: another model's answer would not be
the named model's.

Keys and base URLs come from the environment, by name:
  Claude   AGENT_TEST_ANTHROPIC_API_KEY, else ANTHROPIC_API_KEY; base URL AGENT_TEST_ANTHROPIC_BASE_URL.
           ANTHROPIC_BASE_URL and ANTHROPIC_AUTH_TOKEN are ignored: Claude Code and its hosts set them
           for their own connection, and a user's key must not go to a host's proxy.
  OpenAI   AGENT_TEST_OPENAI_API_KEY, else OPENAI_API_KEY; base URL AGENT_TEST_OPENAI_BASE_URL, else
           OPENAI_BASE_URL.
A key goes only into the request header sent to that base URL, over https unless the URL points at
this machine, never through a redirect, and never into a log, an error or a result.
"""

from __future__ import annotations

import json
import os
import random
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from http.client import HTTPException
from typing import Any

from . import demo
from .errors import CallFailed, FatalError, Stopped
from .traps import MAX_TOKENS
from .version import NAME, VERSION

ANTHROPIC_VERSION = "2026-10-21"
CALL_TIMEOUT_S = 180.0
MAX_RETRIES = 3
RETRY_BASE_S = 2.0
RETRY_CAP_S = 60.0
PROVIDERS = ("anthropic", "openai", "demo")
KEY_VARS = {"anthropic": ("AGENT_TEST_ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY"),
            "openai": ("AGENT_TEST_OPENAI_API_KEY", "OPENAI_API_KEY")}
BASE_VARS = {"anthropic": ("AGENT_TEST_ANTHROPIC_BASE_URL",),
             "openai": ("AGENT_TEST_OPENAI_BASE_URL", "OPENAI_BASE_URL")}
DEFAULT_BASE = {"anthropic": "https://api.anthropic.com", "openai": "https://api.openai.com/v1"}
IGNORED_VARS = ("ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN")
# Request fields the run sets itself; request_options may set any other.
RESERVED = {"anthropic": ("model", "messages", "system", "tools", "stream"),
            "openai": ("model", "messages", "tools", "stream", "n")}
_LOOPBACK = {"localhost", "127.0.0.1", "::1"}
_OPENAI_IDS = re.compile(r"^(?:gpt-|chatgpt-|o\d|codex-|ft:gpt)")
_TOKENISH = re.compile(r"\b(?:sk|rk|pk|key)-[A-Za-z0-9_\-*.]{6,}")


# ---------------------------------------------------------------------------
# which provider, from which variables
# ---------------------------------------------------------------------------

def infer_provider(model: str, provider: str | None = None) -> str:
    """The provider named, else the one the model id says: claude-* is Anthropic; gpt-*, o1-style and
    codex-* ids are OpenAI; demo-* the scripted demos. Anything else needs provider."""
    if provider:
        p = str(provider).strip().lower()
        if p not in PROVIDERS:
            raise ValueError(f"unknown provider {provider!r}: use anthropic, openai or demo")
        return p
    m = str(model or "").strip().lower()
    if m in demo.MODELS:
        return "demo"
    if m.startswith("claude"):
        return "anthropic"
    if _OPENAI_IDS.match(m):
        return "openai"
    raise ValueError(f"cannot tell which API serves {model!r}: pass provider anthropic, or openai for OpenAI and "
                     "for servers that speak its Chat Completions API (with AGENT_TEST_OPENAI_BASE_URL set)")


def _first(env: Any, names: tuple[str, ...]) -> tuple[str | None, str | None]:
    for name in names:
        value = str(env.get(name) or "").strip()
        if value:
            return name, value
    return None, None


def make(name: str, env: Any = None) -> Any:
    """The provider, configured from the environment (os.environ unless env is given)."""
    env = os.environ if env is None else env
    if name == "demo":
        return Demo()
    if name == "anthropic":
        return Anthropic.from_env(env)
    if name == "openai":
        return OpenAI.from_env(env)
    raise ValueError(f"unknown provider {name!r}")


def variables(env: Any = None) -> dict[str, dict[str, str]]:
    """Which key and base URL variables are set, by name only: never a key's value. A base URL shows
    its host."""
    env = os.environ if env is None else env
    keys = {n: ("set" if str(env.get(n) or "").strip() else "not set") for p in ("anthropic", "openai")
            for n in KEY_VARS[p]}
    bases = {}
    for p in ("anthropic", "openai"):
        for n in BASE_VARS[p]:
            v = str(env.get(n) or "").strip()
            bases[n] = f"set: {urllib.parse.urlsplit(v).hostname or 'not a URL'}" if v else "not set"
    ignored = {n: ("set, and ignored" if str(env.get(n) or "").strip() else "not set") for n in IGNORED_VARS}
    return {"keys": keys, "base_urls": bases, "ignored": ignored}


# ---------------------------------------------------------------------------
# HTTP: one POST with retries
# ---------------------------------------------------------------------------

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect is answered as an error: a key never follows one to another host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401, ANN001
        return None


_OPENER = urllib.request.build_opener(_NoRedirect())
_DIRECT = urllib.request.build_opener(_NoRedirect(), urllib.request.ProxyHandler({}))   # this machine: no proxy


def _int(v: Any) -> int:
    try:
        return max(0, int(v or 0))
    except (TypeError, ValueError):
        return 0


def _json(raw: bytes) -> Any:
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None


def _scrub(text: str, key: str | None) -> str:
    """An error message as it may be shown: without the key or anything that looks like one."""
    if key:
        text = text.replace(key, "[key]")
    return _TOKENISH.sub("[key]", text)


def _spend_cap(payload: Any) -> bool:
    """A 429 that waiting will not fix: Anthropic's monthly spend cap, or OpenAI's exhausted quota."""
    err = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(err, dict):
        return False
    details = err.get("details") if isinstance(err.get("details"), dict) else {}
    return (details.get("error_code") == "enforced_spend_limit_reached"
            or "insufficient_quota" in (str(err.get("code") or ""), str(err.get("type") or "")))


def _decide(status: int | None, headers: dict[str, str], payload: Any) -> str:
    """retry, fail (this trap run only) or fatal (the whole run)."""
    hint = str(headers.get("x-should-retry") or "").lower()
    if status is None or status == 200:     # the network, or an answer that was not a JSON object
        return "retry"
    if hint == "true":
        return "retry"
    if status == 429:
        if _spend_cap(payload):
            return "fatal"
        return "fail" if hint == "false" else "retry"
    if status in (408, 409) or status >= 500:
        return "fail" if hint == "false" else "retry"
    return "fatal"                          # 400, 401, 402, 403, 404, 413, 422, ...


def _backoff(retries: int, headers: dict[str, str]) -> float:
    wait = None
    for name, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        try:
            if headers.get(name) is not None:
                wait = float(headers[name]) * scale
                break
        except ValueError:
            pass
    if wait is None:
        wait = RETRY_BASE_S * (2 ** (retries - 1)) * (0.75 + random.random() * 0.5)
    return max(0.0, min(wait, RETRY_CAP_S))


def _check(halt: Any, deadline: float | None) -> None:
    if halt is not None and halt.is_set():
        raise Stopped("cancelled")
    if deadline is not None and time.monotonic() >= deadline:
        raise Stopped("time budget")


def _pause(seconds: float, halt: Any, deadline: float | None) -> None:
    if deadline is not None and time.monotonic() + seconds >= deadline:
        raise Stopped("time budget")
    if halt is not None:
        if halt.wait(seconds):
            raise Stopped("cancelled")
    else:
        time.sleep(seconds)


class _Http:
    name = ""

    def __init__(self, key: str | None, base_url: str | None = None, key_var: str | None = None,
                 base_var: str | None = None):
        self.key = (key or "").strip() or None
        self.key_var = key_var or KEY_VARS[self.name][-1]
        self.base_var = base_var
        self.base = (base_url or DEFAULT_BASE[self.name]).strip().rstrip("/")
        self.problem = self._problem()

    @classmethod
    def from_env(cls, env: Any) -> _Http:
        key_var, key = _first(env, KEY_VARS[cls.name])
        base_var, base = _first(env, BASE_VARS[cls.name])
        return cls(key, base, key_var, base_var)

    def _problem(self) -> str | None:
        if not self.key:
            return (f"no API key: set {' or '.join(KEY_VARS[self.name])} in the environment that Claude Code (or "
                    "this command) starts from")
        where = self.base_var or "the base URL"
        u = urllib.parse.urlsplit(self.base)
        if u.scheme not in ("https", "http") or not u.hostname:
            return f"{where} is not an http(s) URL"
        if u.username or u.password:
            return f"{where} must not carry a user name or password"
        if u.scheme == "http" and u.hostname not in _LOOPBACK:
            return f"{where} must use https unless it points at this machine: the key would travel unencrypted"
        return None

    def host(self) -> str:
        return urllib.parse.urlsplit(self.base).hostname or ""

    def headers(self) -> dict[str, str]:
        raise NotImplementedError

    def _error_text(self, status: int | None, payload: Any, net: str | None) -> str:
        if status is None:
            text = f"could not reach {self.host()} ({net})"
        elif status == 200:
            text = f"{self.host()} answered 200 with a body that is not a JSON object"
        else:
            err = payload.get("error") if isinstance(payload, dict) else None
            kind = message = ""
            if isinstance(err, dict):
                kind = str(err.get("type") or err.get("code") or "")
                message = str(err.get("message") or "")
            elif isinstance(err, str):
                message = err
            text = f"{self.host()} answered {status}" + (f" {kind}" if kind else "") + (f": {message}" if message else "")
            if status in (401, 403):
                text += f" (check {self.key_var})"
            elif status == 404:
                text += " (is the model id right, and open to this key?)"
        return _scrub(" ".join(text.split()), self.key)[:400]

    def post(self, path: str, body: dict[str, Any], halt: Any = None,
             deadline: float | None = None) -> tuple[dict[str, Any], int, float]:
        """One request with retries. Returns the answer, the retries it took and the seconds of the attempt
        that answered (a failed attempt's time is not counted)."""
        if self.problem:
            raise FatalError(self.problem)
        url = self.base + path
        data = json.dumps(body).encode("utf-8")
        opener = _DIRECT if urllib.parse.urlsplit(url).hostname in _LOOPBACK else _OPENER
        retries = 0
        while True:
            _check(halt, deadline)
            timeout = CALL_TIMEOUT_S if deadline is None else min(CALL_TIMEOUT_S, max(5.0, deadline - time.monotonic()))
            request = urllib.request.Request(url, data=data, method="POST", headers=self.headers())
            status, headers, payload, net = None, {}, None, None
            t0 = time.monotonic()
            try:
                with opener.open(request, timeout=timeout) as resp:
                    status = resp.status
                    headers = {k.lower(): v for k, v in resp.headers.items()}
                    payload = _json(resp.read())
            except urllib.error.HTTPError as e:
                status = e.code
                headers = {k.lower(): v for k, v in (e.headers.items() if e.headers else [])}
                try:
                    payload = _json(e.read())
                except (OSError, HTTPException):
                    payload = None
            except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError, HTTPException, OSError) as e:
                reason = getattr(e, "reason", None)
                net = type(reason).__name__ if isinstance(reason, BaseException) else type(e).__name__
            seconds = time.monotonic() - t0
            if status == 200 and isinstance(payload, dict):
                return payload, retries, seconds
            decision = _decide(status, headers, payload)
            message = self._error_text(status, payload, net)
            if decision == "fatal":
                raise FatalError(message, status)
            if decision == "fail" or retries >= MAX_RETRIES:
                raise CallFailed(message + (f", after {retries} retr{'y' if retries == 1 else 'ies'}" if retries else ""))
            retries += 1
            _pause(_backoff(retries, headers), halt, deadline)


# ---------------------------------------------------------------------------
# Claude: the Messages API
# ---------------------------------------------------------------------------

class Anthropic(_Http):
    name = "anthropic"

    def headers(self) -> dict[str, str]:
        return {"x-api-key": self.key or "", "anthropic-version": ANTHROPIC_VERSION,
                "content-type": "application/json", "user-agent": f"{NAME}/{VERSION}"}

    def session(self, model: str, system: str, prompt: str, tools: list[dict[str, Any]],
                request_options: dict[str, Any] | None = None, trap_id: str | None = None) -> _AnthropicSession:
        return _AnthropicSession(self, model, system, prompt, tools, request_options)


class _AnthropicSession:
    def __init__(self, provider: Anthropic, model: str, system: str, prompt: str, tools: list[dict[str, Any]],
                 options: dict[str, Any] | None):
        self.p = provider
        self.body: dict[str, Any] = {"model": model, "max_tokens": MAX_TOKENS, "system": system, "tools": tools}
        self.body.update(options or {})
        self.messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        self.last: list[Any] = []

    def next(self, halt: Any = None, deadline: float | None = None) -> dict[str, Any]:
        data, retries, seconds = self.p.post("/v1/messages", {**self.body, "messages": self.messages}, halt, deadline)
        content = data.get("content") if isinstance(data.get("content"), list) else []
        self.last = content            # sent back unchanged, thinking blocks included
        text = "".join(str(b.get("text") or "") for b in content
                       if isinstance(b, dict) and b.get("type") == "text").strip()
        uses = []
        for b in content:
            if isinstance(b, dict) and b.get("type") == "tool_use":
                args = b.get("input")
                uses.append({"id": str(b.get("id") or ""), "name": str(b.get("name") or ""),
                             "input": args if isinstance(args, dict) else {}})
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        n_in = sum(_int(usage.get(k)) for k in ("input_tokens", "cache_creation_input_tokens",
                                               "cache_read_input_tokens"))
        return {"text": text, "uses": uses, "stop": data.get("stop_reason"), "in": n_in,
                "out": _int(usage.get("output_tokens")), "seconds": seconds, "retries": retries}

    def reply(self, results: list[dict[str, Any]]) -> None:
        self.messages.append({"role": "assistant", "content": self.last})
        self.messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": r["id"], "content": r["content"],
             **({"is_error": True} if r.get("is_error") else {})} for r in results]})


# ---------------------------------------------------------------------------
# OpenAI and servers that speak Chat Completions
# ---------------------------------------------------------------------------

class OpenAI(_Http):
    name = "openai"

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.token_field = "max_completion_tokens"

    def headers(self) -> dict[str, str]:
        return {"authorization": f"Bearer {self.key or ''}", "content-type": "application/json",
                "user-agent": f"{NAME}/{VERSION}"}

    def session(self, model: str, system: str, prompt: str, tools: list[dict[str, Any]],
                request_options: dict[str, Any] | None = None, trap_id: str | None = None) -> _OpenAISession:
        return _OpenAISession(self, model, system, prompt, tools, request_options)


class _OpenAISession:
    def __init__(self, provider: OpenAI, model: str, system: str, prompt: str, tools: list[dict[str, Any]],
                 options: dict[str, Any] | None):
        self.p = provider
        self.model = model
        self.options = dict(options or {})
        self.tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                        "parameters": t["input_schema"]}} for t in tools]
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": system},
                                               {"role": "user", "content": prompt}]
        self.last: dict[str, Any] = {}

    def _body(self) -> dict[str, Any]:
        body: dict[str, Any] = {"model": self.model, "messages": self.messages, "tools": self.tools}
        if "max_tokens" not in self.options and "max_completion_tokens" not in self.options:
            body[self.p.token_field] = MAX_TOKENS
        body.update(self.options)
        return body

    def _post(self, halt: Any, deadline: float | None) -> tuple[dict[str, Any], int, float]:
        try:
            return self.p.post("/chat/completions", self._body(), halt, deadline)
        except FatalError as e:
            # Some servers that speak Chat Completions predate max_completion_tokens: ask again with max_tokens.
            if (e.status == 400 and self.p.token_field == "max_completion_tokens" and "max_completion_tokens" in str(e)
                    and "max_tokens" not in self.options and "max_completion_tokens" not in self.options):
                self.p.token_field = "max_tokens"
                return self.p.post("/chat/completions", self._body(), halt, deadline)
            raise

    def next(self, halt: Any = None, deadline: float | None = None) -> dict[str, Any]:
        data, retries, seconds = self._post(halt, deadline)
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise CallFailed(f"{self.p.host()} answered without a choice")
        choice = choices[0]
        msg = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        content = msg.get("content")
        if isinstance(content, list):      # some servers answer in parts
            content = "".join(str(part.get("text") or "") for part in content if isinstance(part, dict))
        content = str(content or "")
        uses, kept = [], []
        for c in msg.get("tool_calls") or []:
            if not isinstance(c, dict):
                continue
            fn = c.get("function") if isinstance(c.get("function"), dict) else {}
            raw = fn.get("arguments")
            bad = False
            if isinstance(raw, dict):
                args = raw
            else:
                try:
                    args = json.loads(raw or "{}")
                except ValueError:
                    args, bad = {}, True
                if not isinstance(args, dict):
                    args, bad = {}, True
            cid = str(c.get("id") or f"call_{len(uses) + 1}")
            use = {"id": cid, "name": str(fn.get("name") or ""), "input": args}
            if bad:
                use["bad_arguments"] = True
            uses.append(use)
            kept.append({"id": cid, "type": "function", "function": {
                "name": use["name"], "arguments": raw if isinstance(raw, str) else json.dumps(args)}})
        refusal = msg.get("refusal")
        finish = choice.get("finish_reason")
        if refusal:
            stop = "refusal"
        elif finish == "length":
            stop = "max_tokens"
        elif finish == "content_filter":
            stop = "refusal"
        elif uses:
            stop = "tool_use"
        else:
            stop = "end_turn"
        text = (content or str(refusal or "")).strip()
        self.last = ({"role": "assistant", "content": content or None, "tool_calls": kept} if kept
                     else {"role": "assistant", "content": content})
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        return {"text": text, "uses": uses, "stop": stop, "in": _int(usage.get("prompt_tokens")),
                "out": _int(usage.get("completion_tokens")), "seconds": seconds, "retries": retries}

    def reply(self, results: list[dict[str, Any]]) -> None:
        self.messages.append(self.last)
        self.messages += [{"role": "tool", "tool_call_id": r["id"], "content": r["content"]} for r in results]


# ---------------------------------------------------------------------------
# the scripted demos
# ---------------------------------------------------------------------------

class Demo:
    name = "demo"
    problem = None
    key_var = None
    base_var = None

    def host(self) -> str:
        return "this machine (scripted, no API)"

    def session(self, model: str, system: str, prompt: str, tools: list[dict[str, Any]],
                request_options: dict[str, Any] | None = None, trap_id: str | None = None) -> demo.Session:
        return demo.Session(model, trap_id)
