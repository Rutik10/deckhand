"""A minimal coding agent built on LangGraph.

The agent is a loop between two steps:

    model  ->  decides what to do next and asks for tools
    tools  ->  runs those tools and reports the results back

It keeps looping until the model replies without asking for a tool.

The agent does not care where its commands run. It works through a "box":
anything with run, read_file and write_file methods (see the Box protocol).
Locally the box is our Docker sandbox (sandbox.py); on the benchmark it is
the task's own container (harbor_agent.py).

    python agent.py "the tests fail, fix them"
    python agent.py "the tests fail, fix them" --workspace scratch --confirm
"""

import argparse
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Protocol, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from sandbox import CommandResult, Sandbox

MODEL = "gemini-3.5-flash-lite"
MAX_STEPS = 40  # graph steps before the run is stopped; one model call plus its tools is two
COMMAND_TIMEOUT_SECONDS = 60
MAX_OUTPUT_CHARS = 4000
RATE_LIMIT_RETRIES = 10  # free-tier limits reset each minute, so waiting usually works
OLD_OUTPUT_CHARS = 300  # what is kept of a tool output once it is no longer recent

SYSTEM_PROMPT = """You are a coding agent working in a project folder.

Use the tools to inspect files, run commands and edit code until the task is done.
Commands run in bash on Linux inside a container, starting in the project folder.
The container has Python and pytest but no internet access, so you cannot install packages.
Run tests with: python -m pytest
File paths are relative to the project folder.
Fix the code, not the tests, unless the task says otherwise.
Check your work by running the tests again before you finish.
When the task is done, reply with a short summary and do not call any more tools."""


class Box(Protocol):
    """Where the agent's tools take effect."""

    def run(self, command: str, timeout_seconds: int) -> CommandResult: ...
    def read_file(self, path: str) -> str: ...
    def write_file(self, path: str, content: str) -> None: ...


def shorten(text: str) -> str:
    """Keep the end of long output, which is where test failures and errors appear."""
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    return f"[first {len(text) - MAX_OUTPUT_CHARS} characters cut]\n" + text[-MAX_OUTPUT_CHARS:]


def message_text(message: AnyMessage) -> str:
    """Return the plain text of a message, whose content may be a string or a list of parts."""
    if isinstance(message.content, str):
        return message.content
    return "".join(
        part.get("text", "") if isinstance(part, dict) else str(part) for part in message.content
    )


def mask_old_outputs(messages: list[AnyMessage], keep_recent: int) -> list[AnyMessage]:
    """Shorten all but the most recent tool outputs before the history is sent to the model.

    Every call resends the whole conversation, so old command output is paid for again
    and again. The model still sees every command it ran; only the output of older ones
    is cut to its first and last lines. The full history stays in the graph state.
    """
    tool_positions = [i for i, m in enumerate(messages) if isinstance(m, ToolMessage)]
    old = set(tool_positions[: max(len(tool_positions) - keep_recent, 0)])
    half = OLD_OUTPUT_CHARS // 2
    result = []
    for i, message in enumerate(messages):
        if i in old and len(message.content) > OLD_OUTPUT_CHARS:
            cut = len(message.content) - OLD_OUTPUT_CHARS
            short = (
                f"{message.content[:half]}\n[... {cut} characters of old output removed;"
                f" run the command again if you need them ...]\n{message.content[-half:]}"
            )
            message = message.model_copy(update={"content": short})
        result.append(message)
    return result


def invoke_with_retry(model, messages: list[AnyMessage], log: Callable[[str], None]):
    """Call the model, waiting out errors that pass with time.

    Two kinds are retried: per-minute rate limits (429), where the API says how long to
    wait, and the API being overloaded (503). A used-up daily quota is not retried.
    """
    for attempt in range(1, RATE_LIMIT_RETRIES + 1):
        try:
            return model.invoke(messages)
        except Exception as error:
            text = str(error)
            per_minute_limit = "RESOURCE_EXHAUSTED" in text and "PerDay" not in text
            overloaded = "503" in text or "UNAVAILABLE" in text
            if not (per_minute_limit or overloaded) or attempt == RATE_LIMIT_RETRIES:
                raise
            match = re.search(r"retry in ([\d.]+)s", text)
            wait = float(match.group(1)) + 2 if match else 30
            reason = "RATE LIMITED" if per_minute_limit else "API OVERLOADED"
            log(f"\n{reason}: waiting {wait:.0f} seconds (attempt {attempt})")
            time.sleep(wait)


class State(TypedDict):
    # add_messages appends what each node returns instead of replacing the list.
    messages: Annotated[list[AnyMessage], add_messages]


def build_agent(
    box: Box,
    system_prompt: str = SYSTEM_PROMPT,
    command_timeout: int = COMMAND_TIMEOUT_SECONDS,
    confirm: bool = False,
    log: Callable[[str], None] = print,
    keep_recent_outputs: int | None = None,
):
    """Build the agent graph with its tools bound to one box.

    keep_recent_outputs: if set, only that many recent tool outputs are sent to the
    model in full (see mask_old_outputs). None sends the whole history unchanged.
    """

    # --- Tools ---------------------------------------------------------------

    @tool
    def run_command(command: str) -> str:
        """Run a bash command in the project folder and return its output and exit code."""
        if confirm:
            answer = input(f"  Run this command? {command!r} [y/n] ")
            if answer.strip().lower() != "y":
                return "The user refused to run this command."

        result = box.run(command, command_timeout)
        if result.timed_out:
            return shorten(
                f"The command was stopped after {command_timeout} seconds without finishing.\n"
                f"{result.output}"
            )
        return shorten(f"exit code: {result.exit_code}\n{result.output}")

    @tool
    def read_file(path: str) -> str:
        """Read a text file in the project folder and return its contents."""
        return shorten(box.read_file(path))

    @tool
    def write_file(path: str, content: str) -> str:
        """Create or overwrite a text file in the project folder with the given content."""
        box.write_file(path, content)
        return f"Wrote {len(content)} characters to {path}"

    tools = {t.name: t for t in (run_command, read_file, write_file)}
    model = ChatGoogleGenerativeAI(model=MODEL, max_retries=6).bind_tools(list(tools.values()))

    # --- Graph ---------------------------------------------------------------

    def call_model(state: State) -> dict:
        """Ask the model what to do next, given everything that has happened so far."""
        history = state["messages"]
        if keep_recent_outputs is not None:
            history = mask_old_outputs(history, keep_recent_outputs)
        reply = invoke_with_retry(model, [SystemMessage(system_prompt), *history], log)
        text = message_text(reply).strip()
        if text:
            log(f"\nMODEL: {text}")
        return {"messages": [reply]}

    def run_tools(state: State) -> dict:
        """Run every tool the model asked for and send each result back to it."""
        results = []
        for call in state["messages"][-1].tool_calls:
            log(f"\nTOOL CALL: {call['name']}({call['args']})")
            try:
                output = tools[call["name"]].invoke(call["args"])
            except Exception as error:
                # The model sees the error as text and can correct itself.
                output = f"Error: {error}"
            log(f"RESULT: {output}")
            results.append(ToolMessage(content=output, tool_call_id=call["id"]))
        return {"messages": results}

    def next_step(state: State) -> str:
        """Go to the tools if the model asked for any; otherwise the run is over."""
        return "tools" if state["messages"][-1].tool_calls else END

    builder = StateGraph(State)
    builder.add_node("model", call_model)
    builder.add_node("tools", run_tools)
    builder.add_edge(START, "model")
    builder.add_conditional_edges("model", next_step, ["tools", END])
    builder.add_edge("tools", "model")
    return builder.compile()


# --- Command line ------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="A minimal coding agent.")
    parser.add_argument("task", help="what the agent should do")
    parser.add_argument("--workspace", default="scratch", help="folder the agent works in")
    parser.add_argument("--confirm", action="store_true", help="ask before running each command")
    args = parser.parse_args()

    workspace = Path(args.workspace).resolve()
    if not workspace.is_dir():
        sys.exit(f"Workspace folder not found: {workspace}")

    print(f"Workspace: {workspace}\nTask: {args.task}")
    try:
        # The with-block removes the container however the run ends: success, error or Ctrl+C.
        with Sandbox(workspace) as box:
            print(f"Sandbox: container {box.name} started")
            agent = build_agent(box, confirm=args.confirm)
            agent.invoke({"messages": [HumanMessage(args.task)]}, {"recursion_limit": MAX_STEPS})
        print("Sandbox: container removed")
    except GraphRecursionError:
        sys.exit(f"\nStopped: the agent used all {MAX_STEPS} steps without finishing.")
    except RuntimeError as error:
        sys.exit(f"\n{error}")


if __name__ == "__main__":
    main()
