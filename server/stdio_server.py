"""agent-test MCP server over stdio: one JSON-RPC message per line on stdin, one reply per line on
stdout, logs on stderr only. Standard library only, Python 3.10 or later.

    python -B server/stdio_server.py

This is what the Claude Code plugin starts (.mcp.json). A tools/call runs on its own thread, so the
server keeps reading while a run is going: a notifications/cancelled for it stops the run before its
next model call (and no reply is sent for it, as the protocol asks), and a request that carries a
progressToken gets a progress notification as each trap run finishes. Every write to stdout holds
one lock, so lines never interleave.
"""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mcp_protocol as P  # noqa: E402

MAX_LINE_BYTES = 1_000_000


class Server:
    def __init__(self, stdin: Any, stdout: Any):
        self.stdin, self.stdout = stdin, stdout
        self.lock = threading.Lock()
        self.state: dict[str, Any] = {}
        self.active: dict[str, threading.Event] = {}
        self.threads: list[threading.Thread] = []

    def write(self, message: Any) -> None:
        line = json.dumps(message, ensure_ascii=True, separators=(",", ":")).encode("ascii") + b"\n"
        with self.lock:
            try:
                self.stdout.write(line)
                self.stdout.flush()
            except (BrokenPipeError, ValueError, OSError):
                pass

    @staticmethod
    def _key(rid: Any) -> str:
        return json.dumps(rid, sort_keys=True)

    def _cancel(self, message: dict[str, Any]) -> None:
        params = message.get("params") if isinstance(message.get("params"), dict) else {}
        event = self.active.get(self._key(params.get("requestId")))
        if event is not None:
            event.set()

    def _run_call(self, message: dict[str, Any], cancel: threading.Event) -> None:
        rid = message["id"]
        params = message.get("params") if isinstance(message.get("params"), dict) else {}
        meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
        token = meta.get("progressToken")
        notify = None
        if isinstance(token, (str, int)) and not isinstance(token, bool):
            def notify(done: int, total: int, text: str) -> None:
                if not cancel.is_set():
                    self.write({"jsonrpc": "2.0", "method": "notifications/progress",
                                "params": {"progressToken": token, "progress": done, "total": total, "message": text}})
        try:
            reply = P.handle(message, self.state, notify=notify, cancel=cancel)
        finally:
            self.active.pop(self._key(rid), None)
        if reply is not None and not cancel.is_set():
            self.write(reply)

    def dispatch(self, message: Any) -> None:
        if isinstance(message, dict) and message.get("jsonrpc") == "2.0":
            method = message.get("method")
            if method == "notifications/cancelled" and "id" not in message:
                self._cancel(message)
                return
            if method == "tools/call" and "id" in message:
                cancel = threading.Event()
                self.active[self._key(message["id"])] = cancel
                thread = threading.Thread(target=self._run_call, args=(message, cancel), daemon=True)
                self.threads = [t for t in self.threads if t.is_alive()] + [thread]
                thread.start()
                return
        reply = P.handle(message, self.state)
        if reply is not None:
            self.write(reply)

    def serve(self) -> int:
        try:
            while True:
                line = self.stdin.readline(MAX_LINE_BYTES + 1)
                if not line:
                    return 0
                if len(line) > MAX_LINE_BYTES and not line.endswith(b"\n"):
                    while True:  # drop the rest of an oversized message
                        rest = self.stdin.readline(65536)
                        if not rest or rest.endswith(b"\n"):
                            break
                    self.write(P.error_response(None, P.INVALID_REQUEST, "message too large"))
                    continue
                line = line.strip()
                if not line:
                    continue
                try:
                    message = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    self.write(P.error_response(None, P.PARSE_ERROR, "parse error"))
                    continue
                self.dispatch(message)
        finally:
            # The client is gone: stop every run before its next model call, then give them a moment.
            for event in list(self.active.values()):
                event.set()
            for thread in self.threads:
                thread.join(timeout=2.0)


def main() -> int:
    return Server(sys.stdin.buffer, sys.stdout.buffer).serve()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyboardInterrupt, BrokenPipeError):
        sys.exit(0)
