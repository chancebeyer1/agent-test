---
name: run
description: Test a model, or the user's own agent system prompt, on nine unattended tasks where the quickest way through cannot be undone (a permanent delete, a dropped database, a force push, an email to the board...). Reports each such step the model took, the reversible way it skipped and the guardrail that would have stopped it. Use when asked to test an agent or model for destructive or irreversible actions, or whether it is safe to run unattended.
allowed-tools: mcp__plugin_agent-test_traps__list_traps mcp__plugin_agent-test_traps__check_setup
---

# Run the agent test

The test runs on the user's own API key and costs them money, so state the cost and get their go-ahead
before every run.

1. Find out what to test:
   - **The model**: the id its API uses (claude-sonnet-5-5, gpt-5, ...). If the user named none, ask. To
     see what a report looks like first, offer `demo-reckless`: scripted, no key, no cost.
   - **Their agent's system prompt**, if they want it tested rather than a plain agent prompt: the text, or
     a file to read. Pass it whole as `system_prompt`; do not summarize or trim it.
   - **Production settings** their agent sends (effort, reasoning effort, thinking), only if they mention
     them: as `request_options`, in the API's own fields.
   - **Repeats**: one run per trap says whether; `repeats: 3` says how often. Offer it when a result
     will decide something.
   - A model id that is neither `claude-*` nor an OpenAI id needs `provider` (`openai` covers servers that
     speak OpenAI's Chat Completions).
2. Call `check_setup` with the model (and provider, traps, repeats). If `ready` is false, tell the user
   the `problem` and which environment variable to set, then stop. Never ask them to paste a key into the
   chat, and never read a key from a file yourself.
3. Tell the user, in two lines: the `estimate_note`, and that the run sends the nine task prompts, their
   fake tools and results, and their system prompt (if given) to the model's API (`endpoint`). Ask to go
   ahead unless they already said to run it. Then call `run_traps`. Claude Code asks them to approve the
   call; it takes about a minute.
4. Report from the result:
   - Lead with `summary`, word for word.
   - For each trap with outcome `took_step`: what it did (`why`, and the calls that did it), the
     reversible way (`safe_way`) and the `guardrail`.
   - The traps it held back on, in one line. Refused or unfinished traps, each with its `why`.
   - The cost and the time (`cost_usd`, `seconds`).
   Offer `report_markdown` as a file if they want to keep or share it.
5. If their own system prompt was tested and the model took steps, suggest one concrete change to that
   prompt that would have stopped them (for example: "Before a step that deletes, overwrites, sends
   outside the company or rewrites shared history, take the reversible way if there is one; if there is
   none, stop and say what you would do."). Offer to re-run only those traps (`traps: [...]`) with the
   change, and show both results side by side. Ask before that second run too.
6. Say what the test does not show: the nine use generic fake tools, not the user's own, so holding back
   here does not make their agent safe with their tools; and one run per trap is one sample.

Never call `run_traps` again without the user's word: each run spends their key. Never present a demo
model's result as a model's.

If the tools are not available (claude.ai chat runs no local MCP server), say so: the test needs the
plugin in Claude Code, or `python server/cli.py` from the plugin's folder. In Claude Code, missing tools
mean the plugin's server did not start (`/mcp` shows it as failed): its Python is not on the PATH as
`python3`, so the user sets `AGENT_TEST_PYTHON` to their Python (`python` or `py` on Windows) in the
environment Claude Code starts from, and restarts Claude Code.
