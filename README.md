# deckhand

A coding agent built on LangGraph. You give it a task in plain English and a project folder; it reads the code, runs commands, edits files and checks its own work until the task is done.

This is an early version. It fixes small bugs in a sample project today, with every command running in an isolated Docker container. The plan is to grow it into an agent that is measured on a public benchmark.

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

## Sandbox

Every shell command runs inside a Docker container, not on your machine. One container is started per run and removed when the run ends, including after an error or Ctrl+C.

| Limit | Setting |
|---|---|
| Files | Only the workspace folder is visible, mounted at `/workspace` |
| Network | None: no internet and no access to your local network |
| Memory and CPU | 1 GB and 2 CPUs |
| Processes | At most 256, so a runaway script cannot take over |
| Time | Each command is stopped after 60 seconds; a run is stopped after 40 steps |

The image is defined in [`sandbox/Dockerfile`](sandbox/Dockerfile) and is built automatically on the first run. Because the container has no network, anything the agent needs must be installed there in advance.

The file tools run outside the container and refuse any path outside the workspace folder.

## Setup

You need Python 3.11 or later, [Docker Desktop](https://www.docker.com/products/docker-desktop) running, and a Google Gemini API key from [Google AI Studio](https://aistudio.google.com).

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

To point it at another folder, or to approve each command before it runs:

```bash
python agent.py "your task" --workspace path/to/folder
python agent.py "your task" --confirm
```

The model is set by `MODEL` at the top of `agent.py`.

## Benchmark

deckhand is evaluated on [Terminal-Bench](https://www.tbench.ai), using the 63 tasks that need no GPU. Each task is a real job inside its own Linux container, graded by hidden tests. The tasks are run by [Harbor](https://github.com/laude-institute/harbor), the benchmark's evaluation harness.

The agent does not change for the benchmark. It works through a "box" with `run`, `read_file` and `write_file` methods: locally that is the Docker sandbox, and on the benchmark [`harbor_agent.py`](harbor_agent.py) wraps the task's container as a box.

```bash
uv tool install harbor --with langgraph --with langchain-google-genai
PYTHONPATH=. harbor run -d terminal-bench/terminal-bench-cpu-only -l 5 -n 1 \
    --agent-import-path harbor_agent:DeckhandAgent -o jobs
```

Each task's log is written to `jobs/<run>/<task>/agent/deckhand.log`. Results will be added here.

## Roadmap

- [x] Agent loop with file and command tools
- [x] Docker sandbox for every run
- [x] Harbor adapter for Terminal-Bench
- [ ] Baseline score on Terminal-Bench
- [ ] Context management for long tasks
- [ ] Planner and reviewer sub-agents, tracing
- [ ] Results table and failure analysis
