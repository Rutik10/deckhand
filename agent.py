"""A minimal coding agent built on LangGraph.

The agent is a loop between two steps:

    model  ->  decides what to do next and asks for tools
    tools  ->  runs those tools and reports the results back

It keeps looping until the model replies without asking for a tool.
Shell commands run inside a Docker container (see sandbox.py).

    python agent.py "the tests fail, fix them"
    python agent.py "the tests fail, fix them" --workspace scratch --confirm
"""

import argparse
import sys
from pathlib import Path
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from sandbox import Sandbox

MODEL = "gemini-3.5-flash-lite"
MAX_STEPS = 40  # graph steps before the run is stopped; one model call plus its tools is two
COMMAND_TIMEOUT_SECONDS = 60
MAX_OUTPUT_CHARS = 4000

# Set from the command line in main().
WORKSPACE = Path("scratch").resolve()
CONFIRM_COMMANDS = False
SANDBOX: Sandbox | None = None

SYSTEM_PROMPT = """You are a coding agent working in a project folder.

Use the tools to inspect files, run commands and edit code until the task is done.
Commands run in bash on Linux inside a container, starting in the project folder.
The container has Python and pytest but no internet access, so you cannot install packages.
Run tests with: python -m pytest
File paths are relative to the project folder.
Fix the code, not the tests, unless the task says otherwise.
Check your work by running the tests again before you finish.
When the task is done, reply with a short summary and do not call any more tools."""


# --- Tools -------------------------------------------------------------------


def resolve_in_workspace(path: str) -> Path:
    """Turn a relative path into a full one, refusing anything outside the workspace."""
    full_path = (WORKSPACE / path).resolve()
    if not full_path.is_relative_to(WORKSPACE):
        raise ValueError(f"{path} is outside the project folder")
    return full_path


def shorten(text: str) -> str:
    """Keep the end of long output, which is where test failures and errors appear."""
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    return f"[first {len(text) - MAX_OUTPUT_CHARS} characters cut]\n" + text[-MAX_OUTPUT_CHARS:]


@tool
def run_command(command: str) -> str:
    """Run a bash command in the project folder and return its output and exit code."""
    if CONFIRM_COMMANDS:
        answer = input(f"  Run this command? {command!r} [y/n] ")
        if answer.strip().lower() != "y":
            return "The user refused to run this command."

    result = SANDBOX.run(command, COMMAND_TIMEOUT_SECONDS)
    if result.timed_out:
        return shorten(
            f"The command was stopped after {COMMAND_TIMEOUT_SECONDS} seconds without finishing.\n"
            f"{result.output}"
        )
    return shorten(f"exit code: {result.exit_code}\n{result.output}")


@tool
def read_file(path: str) -> str:
    """Read a text file in the project folder and return its contents."""
    return shorten(resolve_in_workspace(path).read_text(encoding="utf-8"))


@tool
def write_file(path: str, content: str) -> str:
    """Create or overwrite a text file in the project folder with the given content."""
    full_path = resolve_in_workspace(path)
    full_path.parent.mkdir(parents=True, exist_ok=True)
    full_path.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} characters to {path}"


TOOLS = {t.name: t for t in (run_command, read_file, write_file)}


# --- Graph -------------------------------------------------------------------


class State(TypedDict):
    # add_messages appends what each node returns instead of replacing the list.
    messages: Annotated[list[AnyMessage], add_messages]


model = ChatGoogleGenerativeAI(model=MODEL, max_retries=6).bind_tools(list(TOOLS.values()))


def message_text(message: AnyMessage) -> str:
    """Return the plain text of a message, whose content may be a string or a list of parts."""
    if isinstance(message.content, str):
        return message.content
    return "".join(
        part.get("text", "") if isinstance(part, dict) else str(part) for part in message.content
    )


def call_model(state: State) -> dict:
    """Ask the model what to do next, given everything that has happened so far."""
    reply = model.invoke([SystemMessage(SYSTEM_PROMPT), *state["messages"]])
    text = message_text(reply).strip()
    if text:
        print(f"\nMODEL: {text}")
    return {"messages": [reply]}


def run_tools(state: State) -> dict:
    """Run every tool the model asked for and send each result back to it."""
    results = []
    for call in state["messages"][-1].tool_calls:
        print(f"\nTOOL CALL: {call['name']}({call['args']})")
        try:
            output = TOOLS[call["name"]].invoke(call["args"])
        except Exception as error:
            # The model sees the error as text and can correct itself.
            output = f"Error: {error}"
        print(f"RESULT: {output}")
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
graph = builder.compile()


# --- Command line ------------------------------------------------------------


def main() -> None:
    global WORKSPACE, CONFIRM_COMMANDS, SANDBOX

    parser = argparse.ArgumentParser(description="A minimal coding agent.")
    parser.add_argument("task", help="what the agent should do")
    parser.add_argument("--workspace", default="scratch", help="folder the agent works in")
    parser.add_argument("--confirm", action="store_true", help="ask before running each command")
    args = parser.parse_args()

    WORKSPACE = Path(args.workspace).resolve()
    CONFIRM_COMMANDS = args.confirm
    if not WORKSPACE.is_dir():
        sys.exit(f"Workspace folder not found: {WORKSPACE}")

    print(f"Workspace: {WORKSPACE}\nTask: {args.task}")
    try:
        # The with-block removes the container however the run ends: success, error or Ctrl+C.
        with Sandbox(WORKSPACE) as SANDBOX:
            print(f"Sandbox: container {SANDBOX.name} started")
            graph.invoke({"messages": [HumanMessage(args.task)]}, {"recursion_limit": MAX_STEPS})
    except GraphRecursionError:
        sys.exit(f"\nStopped: the agent used all {MAX_STEPS} steps without finishing.")
    except RuntimeError as error:
        sys.exit(f"\n{error}")
    finally:
        if SANDBOX is not None:
            print("Sandbox: container removed")


if __name__ == "__main__":
    main()
