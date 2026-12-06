#!/bin/sh
# Run midge under tini with a control channel the host can write to repeatedly.
#
# `serve_stdio` shuts down on stdin EOF, and every `docker exec` is a separate
# process — so a per-command writer closing the FIFO would kill the server after
# one command. `sleep infinity` holds a writer open forever so the last-writer
# -closed condition never arrives.
#
# stdout goes to a *file* rather than a second FIFO, so the driver can read from
# a byte offset and never lose frames between calls.
#
# MIDGE_E2E_TRANSPORT=pipe skips both and leaves midge on the caller's
# `docker run -i` stdio, the transport a real client uses.
set -eu

RUN=/run/midge
TRANSPORT="${MIDGE_E2E_TRANSPORT:-fifo}"
mkdir -p "$RUN/sessions" /work

if [ "$TRANSPORT" = fifo ]; then
    rm -f "$RUN/in"
    mkfifo "$RUN/in"
    sleep infinity > "$RUN/in" &
fi

# A fresh copy of the workspace on every container start, which is what makes
# `reset` mean something.
cp -a /opt/e2e/workspace/. /work/
mkdir -p /work/.midge
cp /opt/e2e/config.toml /work/.midge/config.toml
cd /work
if [ ! -d .git ]; then
    git init -q
    git config user.email e2e@example.com
    git config user.name "midge e2e"
    git add -A
    git commit -qm "toybox: initial commit"
fi

# tini becomes PID 1, reaps orphaned processes, and forwards `docker stop`'s
# SIGTERM to the SIGTERM/SIGHUP handlers `serve_stdio` installs.
if [ "$TRANSPORT" = pipe ]; then
    exec tini -- midge --rpc "$@" 2>> "$RUN/err"
fi
exec tini -- midge --rpc "$@" < "$RUN/in" >> "$RUN/out" 2>> "$RUN/err"
