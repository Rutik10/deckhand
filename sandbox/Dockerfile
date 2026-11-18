# The environment the agent's commands run in.
# Everything the agent may need is installed here, because the container
# has no network access while the agent is working.
FROM python:3.13-slim

RUN pip install --no-cache-dir pytest

WORKDIR /workspace
