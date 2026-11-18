# loopwright

A coding agent built on LangGraph. You give it a task in plain English and a project folder; it reads the code, runs commands, edits files and checks its own work until the task is done.

This is an early version. It fixes small bugs in a sample project today. The plan is to grow it into an agent that is measured on a public benchmark.

## How it works

The agent is a loop between two steps:

```mermaid
flowchart LR
    start([task]) --> model
    model -->|asks for tools| tools
    tools -->|results| model
    model -->|no tools requested| finish([done])
```

- **Model step.** The whole conversation so far is sent to the model. It replies with either a request to use tools or a final answer.
- **Tools step.** The requested tools run, and their results are added to the conversation.

The loop ends when the model replies without asking for a tool. The model keeps no memory between calls, so the growing conversation is how it knows what it has already done.

The agent has three tools:

| Tool | What it does |
|---|---|
| `run_command` | Runs a shell command in the project folder and returns the output and exit code |
| `read_file` | Reads a text file |
| `write_file` | Creates or overwrites a text file |

## Safety

There is no sandbox yet, so commands run on your own machine. Until there is one:

- every command needs your approval (`y/n`) before it runs, unless you pass `--yes`
- file tools refuse any path outside the project folder they were given
- commands are stopped after 60 seconds
- a run is stopped after 40 steps

## Setup

You need Python 3.11 or later and a Google Gemini API key from [Google AI Studio](https://aistudio.google.com).

```bash
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Set the key as an environment variable named `GOOGLE_API_KEY`.

## Try it

The `scratch` folder holds a small module with two deliberate bugs and two failing tests.

```bash
python -m pytest scratch      # both tests fail
python agent.py "The tests in this folder fail. Find the bugs and fix them."
python -m pytest scratch      # both tests pass
```

The agent prints every tool call and result as it goes. A typical run reads the module, reads the tests, rewrites the module and runs the tests to confirm the fix.

To point it at another folder:

```bash
python agent.py "your task" --workspace path/to/folder
```

The model is set by `MODEL` at the top of `agent.py`.

## Roadmap

- [x] Agent loop with file and command tools
- [ ] Docker sandbox for every run
- [ ] Baseline score on Terminal-Bench 2.0
- [ ] Context management for long tasks
- [ ] Planner and reviewer sub-agents, tracing
- [ ] Results table and failure analysis
