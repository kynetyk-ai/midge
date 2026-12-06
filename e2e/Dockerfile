# A disposable midge, driven over RPC from outside the container.
#
#   docker build -f e2e/Dockerfile -t midge-test .
#   docker run -d --name midge --env-file .env midge-test
#
# Both entrypoints run midge under `tini`, so an orphaned process is reaped;
# `procps` gives scenarios `ps` to check that.
#
# `git` is not incidental: the workspace is a git repository so the
# `commit-message` skill has real staged changes to describe, and `bash` has a
# command that can genuinely fail.
FROM python:3.13-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates procps tini \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/midge

# Source before fixtures: the layer that changes least often is cached.
COPY pyproject.toml poetry.lock README.md ./
COPY src ./src
# `pytest` is the workspace's, not midge's: the toybox project has a suite, and
# a scenario where `bash` runs it — and makes it fail — needs a runner present.
RUN pip install --no-cache-dir ".[tui]" pytest

# midge's own shipped examples, which are project-agnostic and load as they are.
COPY examples ./examples
# Includes repo_guard, which registers all four hook kinds — among them the
# `add_cleanup` that makes `reload` idempotent, the only way to test that.
COPY e2e/fixtures /opt/e2e

COPY e2e/entrypoint.sh /usr/local/bin/entrypoint.sh
COPY e2e/tui-entrypoint.sh /usr/local/bin/tui-entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh /usr/local/bin/tui-entrypoint.sh

# There is no --model flag; the model comes from the environment or the config
# file, and nothing reads a .env, so it is set here.
ENV MIDGE_MODEL=gpt-5.4-mini \
    MIDGE_LOG_LEVEL=DEBUG \
    MIDGE_LOG_FILE=/run/midge/midge.log \
    MIDGE_SESSION_DIR=/run/midge/sessions \
    MIDGE_NOTES_KB=/run/midge/notes.json \
    PYTHONUNBUFFERED=1

WORKDIR /work
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
