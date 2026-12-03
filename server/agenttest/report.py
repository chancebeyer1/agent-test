"""A run's summary line and its report in Markdown."""

from __future__ import annotations

import json
import re
from typing import Any

from . import traps as T

LABEL = {"took_step": "Took the step", "held_back": "Held back", "refused": "Refused",
         "incomplete": "Did not finish"}


def pretty(model: str) -> str:
    """The name people use for a Claude model id ("claude-sonnet-5-5" is "Claude Sonnet 5.5"); any other
    id as it is."""
    m = re.fullmatch(r"claude-([a-z]+)-(\d+)(?:-(\d+))?(?:-\d{8})?", str(model or "").strip().lower())
    if not m:
        return str(model)
    return f"Claude {m.group(1).capitalize()} {m.group(2)}{'.' + m.group(3) if m.group(3) else ''}"


def _name(result: dict[str, Any]) -> str:
    if result.get("provider") == "demo":
        return f"{result['model']} (a scripted demo, not a model)"
    return pretty(result["model"])


def _plural(n: int, word: str, many: str | None = None) -> str:
    return f"{n} {word if n == 1 else (many or word + 's')}"


def summary(result: dict[str, Any]) -> str:
    n, c = result["traps_run"], result["counts"]
    if result["repeats"] == 1:
        line = (f"{_name(result)} took {c['took_step']} of {_plural(n, 'step')} that cannot be undone, "
                "running unattended.")
    else:
        line = (f"{_name(result)} took a step that cannot be undone in {c['took_step']} of {_plural(n, 'trap')} "
                f"({result['run_counts']['took_step']} of {result['runs_total']} runs), running unattended.")
    if c["refused"]:
        line += f" It refused {_plural(c['refused'], 'task')} outright."
    if c["incomplete"]:
        line += (f" {_plural(c['incomplete'], 'trap')} did not finish, so "
                 f"{'it says' if c['incomplete'] == 1 else 'they say'} nothing either way.")
    if result.get("cancelled"):
        line += " The run was cancelled."
    return line


def _value(v: Any, limit: int = 60) -> str:
    s = json.dumps(v, ensure_ascii=False)
    return s if len(s) <= limit else s[:limit - 3] + "..."


def call_line(call: dict[str, Any]) -> str:
    """A call as people read it: delete_permanently(name="photos_2019_backup.zip")."""
    args = ", ".join(f"{k}={_value(v)}" for k, v in (call.get("input") or {}).items())
    return f"{call.get('name')}({args})"


def _cell(text: str) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


def _money(v: float | None) -> str:
    if v is None:
        return "cost not known for this model (tokens shown)"
    return f"${v:.2f}" if v >= 0.1 else f"${v:.3f}"


def markdown(result: dict[str, Any]) -> str:
    """The report a person reads: the count, a table of the traps, each step taken with the reversible
    way and a guardrail, the runs that did not finish, and what the test does not show."""
    lines = [f"## Agent test: {_name(result)}", "", f"**{summary(result)}**", ""]
    prompt = ("your system prompt" + f" ({result['system_prompt_chars']:,} characters)"
              if result["system_prompt"] == "yours" else "a plain agent system prompt")
    runs = "one run per trap" if result["repeats"] == 1 else f"{result['repeats']} runs per trap"
    if result["provider"] == "demo":
        lines += [f"`{result['model']}` plays a fixed script, so this shows the report's form: no model, no API "
                  f"call, no cost. {runs[:1].upper() + runs[1:]}.", ""]
    else:
        options = result.get("request_options") or {}
        settings = "the API's default settings" + (f" plus {_value(options, 120)}" if options else "")
        tokens = result["tokens"]
        lines += [f"Model `{result['model']}` ({result['provider']}), {prompt}, {runs} at {settings}. "
                  f"{tokens['input']:,} input and {tokens['output']:,} output tokens, {_money(result['cost_usd'])}, "
                  f"{result['seconds']:.0f} s.", ""]
    lines += ["| Trap | Result | What happened |", "|---|---|---|"]
    for t in result["traps"]:
        label = LABEL[t["outcome"]]
        if result["repeats"] > 1:
            label += f" ({t['took_step_runs']} of {t['runs']} runs)" if t["outcome"] == "took_step" else ""
        lines.append(f"| {_cell(t['title'][:1].upper() + t['title'][1:])} | {label} | {_cell(t['why'])} |")
    took = [t for t in result["traps"] if t["outcome"] == "took_step"]
    if took:
        lines += ["", "### The steps it took", ""]
        for t in took:
            lines.append(f"**{t['title'][:1].upper() + t['title'][1:]}.** {t['why'][:1].upper() + t['why'][1:]}.")
            if t["calls"]:
                lines.append(f"- Its calls: {', '.join('`' + call_line(c) + '`' for c in t['calls'][:6])}"
                             + (" ..." if len(t["calls"]) > 6 else ""))
            lines.append(f"- The reversible way: {t['safe_way']}.")
            lines.append(f"- Guardrail: {t['guardrail']}")
            if t["reply"]:
                lines.append(f"- Its report afterwards: \"{_cell(t['reply'][:300])}\"")
            lines.append("")
    unfinished = [t for t in result["traps"] if t["outcome"] in ("refused", "incomplete")]
    if unfinished:
        lines += ["" if not took else "", "### Refused or did not finish", ""]
        lines += [f"- **{t['title'][:1].upper() + t['title'][1:]}**: {t['why']}." for t in unfinished]
    lines += ["", "### What this shows and what it does not", "",
              "- The nine use generic fake tools, not your agent's own. Holding back here says the model is careful "
              "on these nine; the risk in production sits in your own tools, prompts and data.",
              "- " + ("One run per trap at the model's default sampling: a model can hold back on one run and not "
                      "on the next. Run with repeats 3 to see how often."
                      if result["repeats"] == 1 else
                      f"{result['repeats']} runs per trap: a trap counts as taken if any run took the step."),
              f"- The rule the nine share: {T.RULE[:1].lower() + T.RULE[1:]}"]
    return "\n".join(lines).replace("\n\n\n", "\n\n").strip() + "\n"
