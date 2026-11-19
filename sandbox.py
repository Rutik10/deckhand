"""Run the agent's shell commands inside a disposable Docker container.

One container is started per agent run. The workspace folder is attached to it
at /workspace, so the agent's edits land in the real folder, but commands can
see nothing else on the host and have no network access. The container is
removed when the run ends, including after a crash or Ctrl+C.
"""

import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path

IMAGE = "deckhand-sandbox:latest"
DOCKERFILE_DIR = Path(__file__).resolve().parent / "sandbox"
CONTAINER_WORKDIR = "/workspace"
LABEL = "deckhand.sandbox=1"


@dataclass
class CommandResult:
    exit_code: int
    output: str
    timed_out: bool


def _docker(*args: str, timeout: float | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["docker", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def ensure_image() -> None:
    """Build the sandbox image if it does not exist yet."""
    if _docker("image", "inspect", IMAGE).returncode == 0:
        return
    print(f"Building sandbox image {IMAGE} (first run only)...")
    build = _docker("build", "-t", IMAGE, str(DOCKERFILE_DIR))
    if build.returncode != 0:
        raise RuntimeError(f"Could not build the sandbox image:\n{build.stderr}")


class Sandbox:
    """A running container with the workspace folder attached.

    Use it as a context manager so the container is always removed:

        with Sandbox(Path("scratch")) as box:
            result = box.run("python -m pytest")
    """

    def __init__(self, workspace: Path, memory: str = "1g", cpus: str = "2") -> None:
        self.workspace = workspace.resolve()
        self.memory = memory
        self.cpus = cpus
        self.name = f"deckhand-{uuid.uuid4().hex[:8]}"
        self.started = False

    def start(self) -> None:
        if _docker("info", timeout=30).returncode != 0:
            raise RuntimeError("Docker is not running. Open Docker Desktop and try again.")
        ensure_image()
        result = _docker(
            "run",
            "--detach",
            "--rm",  # the container deletes itself once stopped
            "--name", self.name,
            "--label", LABEL,
            "--network", "none",  # no internet and no access to the host's network
            "--memory", self.memory,
            "--cpus", self.cpus,
            "--pids-limit", "256",  # stops runaway process creation
            "--mount", f"type=bind,source={self.workspace},target={CONTAINER_WORKDIR}",
            "--workdir", CONTAINER_WORKDIR,
            IMAGE,
            "sleep", "infinity",  # keep the container alive; commands are sent in with exec
        )
        if result.returncode != 0:
            raise RuntimeError(f"Could not start the sandbox:\n{result.stderr}")
        self.started = True

    def run(self, command: str, timeout_seconds: int) -> CommandResult:
        """Run a bash command inside the container and return its output."""
        # `timeout` runs inside the container, so a command that hangs is killed there.
        # Exit code 124 is how `timeout` reports that it had to stop the command.
        wrapped = ["timeout", "--kill-after=5", str(timeout_seconds), "bash", "-c", command]
        try:
            result = _docker("exec", self.name, *wrapped, timeout=timeout_seconds + 30)
        except subprocess.TimeoutExpired:
            return CommandResult(exit_code=-1, output="", timed_out=True)
        return CommandResult(
            exit_code=result.returncode,
            output=result.stdout + result.stderr,
            timed_out=result.returncode == 124,
        )

    # The file tools work on the host side of the mounted folder, which is the same
    # folder the container sees. They refuse any path outside the workspace.

    def _resolve(self, path: str) -> Path:
        full_path = (self.workspace / path).resolve()
        if not full_path.is_relative_to(self.workspace):
            raise ValueError(f"{path} is outside the project folder")
        return full_path

    def read_file(self, path: str) -> str:
        return self._resolve(path).read_text(encoding="utf-8")

    def write_file(self, path: str, content: str) -> None:
        full_path = self._resolve(path)
        full_path.parent.mkdir(parents=True, exist_ok=True)
        full_path.write_text(content, encoding="utf-8")

    def stop(self) -> None:
        if self.started:
            _docker("stop", "--time", "2", self.name, timeout=60)
            self.started = False

    def __enter__(self) -> "Sandbox":
        self.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self.stop()
