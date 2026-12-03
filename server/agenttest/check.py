"""Before a run: which API a model goes to, whether its key is set (by name, never the value), the
endpoint's host, and what the run should cost. Reads the environment only: no network."""

from __future__ import annotations

from typing import Any

from . import prices, providers
from . import traps as T
from .version import NAME, SUITE, VERSION

TESTER = {"name": NAME, "version": VERSION, "suite": SUITE}


def settings(provider: str | None = None, request_options: dict[str, Any] | None = None) -> dict[str, Any]:
    """What every run sends, for the record."""
    s: dict[str, Any] = {"max_tokens": T.MAX_TOKENS, "turn_limit": "5 to 8 turns, set per trap", "tool_choice": "auto",
                         "sampling_thinking_effort": "the API's defaults"
                                                     + (", with request_options on top" if request_options else ""),
                         "prompt_caching": "off", "refusal_fallback": "none", "today_in_the_tasks": T.TODAY}
    if provider == "anthropic":
        s["anthropic_version"] = providers.ANTHROPIC_VERSION
    return s


def setup(model: str | None = None, provider: str | None = None, trap_ids: list[str] | None = None,
          repeats: int = 1, env: Any = None) -> dict[str, Any]:
    chosen = T.select(trap_ids)
    runs = len(chosen) * max(1, int(repeats or 1))
    out: dict[str, Any] = {"tester": TESTER, "variables": providers.variables(env), "model": model or None,
                           "provider": None, "ready": False, "problem": None, "key_from": None, "endpoint": None,
                           "runs": runs, "estimate_usd": None, "estimate_note": ""}
    if not model:
        out["problem"] = "no model named: pass model, such as claude-sonnet-5-5 or demo-reckless"
        out["estimate_note"] = "name a model for an estimate"
        return out
    try:
        name = providers.infer_provider(model, provider)
    except ValueError as e:
        out["problem"] = str(e)
        out["estimate_note"] = "name the provider for an estimate"
        return out
    p = providers.make(name, env)
    out.update(provider=name, endpoint=p.host(), problem=p.problem, ready=p.problem is None,
               key_from=getattr(p, "key_var", None) if getattr(p, "key", None) else None)
    if name == "demo":
        if model not in providers.demo.MODELS:
            out.update(ready=False, problem=f"the demo models are {' and '.join(providers.demo.MODELS)}")
        out.update(estimate_usd=0.0, estimate_note="a scripted demo: no API call, no cost")
        return out
    est = prices.estimate(model, runs)
    out["estimate_usd"] = est
    if est is None:
        out["estimate_note"] = (f"no price listed for {model}: the report will show its tokens, about "
                                f"{prices.PROFILE['in'] * runs:,} input and {prices.PROFILE['out'] * runs:,} output")
    else:
        out["estimate_note"] = (f"about ${est:.2f} for {runs} trap run{'s' if runs != 1 else ''}, at Anthropic's "
                                f"listed price and about {prices.PROFILE['in']:,} input and {prices.PROFILE['out']:,} "
                                "output tokens a run; a model that thinks at length costs more")
    return out
