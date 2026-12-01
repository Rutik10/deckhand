"""Run deckhand on Terminal-Bench through Harbor.

Harbor starts each benchmark task in its own container and hands this agent
the task instruction plus an `environment` to run commands in. HarborBox
wraps that environment so the agent's tools work exactly as they do with our
local sandbox; the model and the agent loop still run on this machine.

    harbor run -d terminal-bench/terminal-bench-cpu-only -l 5 -n 1 \
        --agent-import-path harbor_agent:DeckhandAgent
"""

import asyncio
import base64
import os
import shlex
import threading
from pathlib import Path

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.errors import GraphRecursionError

from agent import MODEL, build_agent
from sandbox import CommandResult

MAX_STEPS = 100  # benchmark tasks are longer than the scratch demo
COMMAND_TIMEOUT_SECONDS = 180
WRITE_CHUNK_CHARS = 60_000  # keeps each command well under Linux's argument size limit

# Context setting for a run, so runs with and without masking can be compared:
#   DECKHAND_KEEP_RECENT=all  sends the full history (no masking)
#   DECKHAND_KEEP_RECENT=5    keeps only the last 5 tool outputs in full (the default)
_keep = os.environ.get("DECKHAND_KEEP_RECENT", "5")
KEEP_RECENT_OUTPUTS = None if _keep == "all" else int(_keep)

SYSTEM_PROMPT = f"""You are an autonomous agent solving a task in a Linux terminal.
There is no human to ask, so make reasonable decisions on your own.

Use the tools to explore, run commands and edit files until the task is done.
Commands run in bash inside the task's container, starting in its working directory.
Relative file paths are relative to that directory.
Each command is stopped after {COMMAND_TIMEOUT_SECONDS} seconds. Start servers and other
long-running programs in the background (for example with nohup ... &).
Do not use interactive programs such as vim, less or top.
If a tool or package is missing, try to install it.
Check that the task is really done before you finish: run it, test it, look at the output.
When the task is done, reply with a short summary and do not call any more tools."""


class HarborBox:
    """Lets the synchronous agent use Harbor's asynchronous task environment.

    The agent runs in a worker thread. Each command is handed to Harbor's event
    loop, and the worker thread waits for the result.
    """

    def __init__(self, environment: BaseEnvironment, loop: asyncio.AbstractEventLoop) -> None:
        self.environment = environment
        self.loop = loop

    def _exec(self, command: str, timeout_seconds: int):
        future = asyncio.run_coroutine_threadsafe(
            self.environment.exec(command, timeout_sec=timeout_seconds), self.loop
        )
        return future.result()

    def run(self, command: str, timeout_seconds: int) -> CommandResult:
        # As in our sandbox, `timeout` runs inside the container so a hung command is killed there.
        wrapped = f"timeout --kill-after=5 {timeout_seconds} bash -c {shlex.quote(command)}"
        try:
            result = self._exec(wrapped, timeout_seconds + 30)
        except RuntimeError:  # Harbor's own backstop timeout
            return CommandResult(exit_code=-1, output="", timed_out=True)
        return CommandResult(
            exit_code=result.return_code,
            output=(result.stdout or "") + (result.stderr or ""),
            timed_out=result.return_code == 124,
        )

    def read_file(self, path: str) -> str:
        result = self.run(f"cat -- {shlex.quote(path)}", 30)
        if result.exit_code != 0:
            raise ValueError(result.output.strip() or f"could not read {path}")
        return result.output

    def write_file(self, path: str, content: str) -> None:
        # Send the content base64-encoded so quotes and special characters survive the shell.
        encoded = base64.b64encode(content.encode("utf-8")).decode("ascii")
        quoted = shlex.quote(path)
        self.run(f"mkdir -p -- \"$(dirname -- {quoted})\" && : > {quoted}", 30)
        for start in range(0, len(encoded), WRITE_CHUNK_CHARS):
            chunk = encoded[start : start + WRITE_CHUNK_CHARS]
            result = self.run(f"printf %s {chunk} | base64 -d >> {quoted}", 30)
            if result.exit_code != 0:
                raise ValueError(result.output.strip() or f"could not write {path}")


class DeckhandAgent(BaseAgent):
    """The adapter Harbor loads with --agent-import-path harbor_agent:DeckhandAgent."""

    @staticmethod
    def name() -> str:
        return "deckhand"

    def version(self) -> str:
        return "0.3.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        # Nothing to install: the agent runs on this machine and only sends commands in.
        pass

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = Path(self.logs_dir) / "deckhand.log"
        lock = threading.Lock()

        def log(text: str) -> None:
            with lock, log_path.open("a", encoding="utf-8") as file:
                file.write(text + "\n")

        box = HarborBox(environment, asyncio.get_running_loop())
        agent = build_agent(
            box, SYSTEM_PROMPT, COMMAND_TIMEOUT_SECONDS, log=log, keep_recent_outputs=KEEP_RECENT_OUTPUTS
        )
        log(f"TASK: {instruction}\nCONTEXT: keep recent outputs = {KEEP_RECENT_OUTPUTS or 'all'}")

        # Keep the latest state as the run goes, so token counts survive a stopped run.
        latest = {"messages": []}
        stop_reason = "finished"

        def run_agent() -> None:
            nonlocal latest, stop_reason
            try:
                for state in agent.stream(
                    {"messages": [HumanMessage(instruction)]},
                    {"recursion_limit": MAX_STEPS},
                    stream_mode="values",
                ):
                    latest = state
            except GraphRecursionError:
                stop_reason = f"used all {MAX_STEPS} steps"
            except Exception as error:  # e.g. the model API failing after its retries
                stop_reason = f"error: {error!r}"

        try:
            await asyncio.to_thread(run_agent)
        finally:
            replies = [m for m in latest["messages"] if isinstance(m, AIMessage)]
            usage = [m.usage_metadata for m in replies if m.usage_metadata]
            context.n_input_tokens = sum(u.get("input_tokens", 0) for u in usage)
            context.n_output_tokens = sum(u.get("output_tokens", 0) for u in usage)
            context.cost_usd = 0.0  # free tier
            context.metadata = {
                "model": MODEL,
                "keep_recent_outputs": KEEP_RECENT_OUTPUTS or "all",
                "model_calls": len(replies),
                "largest_call_input_tokens": max((u.get("input_tokens", 0) for u in usage), default=0),
                "stop_reason": stop_reason,
            }
            log(f"\nSTOPPED: {stop_reason} after {len(replies)} model calls")
