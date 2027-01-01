#!/bin/sh
# Runs the loop from the README: start the sidecar and the server, put two
# records, ask, update one, ask again, ask as of the earlier sequence,
# delete, ask. Everything it starts is stopped when it exits, and its data
# lives in a temporary directory that is removed.
#
# Run it with `make demo`, which builds bin/engram and makes the tokens.
set -eu

ENGRAM=${ENGRAM:-bin/engram}
PYTHON=${PYTHON:-runtime/.venv/bin/python}
API_TOKEN_FILE=${API_TOKEN_FILE:-.tokens/api}
SIDECAR_TOKEN_FILE=${SIDECAR_TOKEN_FILE:-.tokens/sidecar}
SIDECAR_PORT=${DEMO_SIDECAR_PORT:-8775}
API_PORT=${DEMO_API_PORT:-8776}

for f in "$ENGRAM" "$PYTHON" "$API_TOKEN_FILE" "$SIDECAR_TOKEN_FILE"; do
	[ -e "$f" ] || { echo "demo: $f is missing; run this through \`make demo\`" >&2; exit 1; }
done

abs() { case $1 in /*) printf '%s' "$1" ;; *) printf '%s/%s' "$PWD" "$1" ;; esac; }
PYTHON=$(abs "$PYTHON")
SIDECAR_TOKEN_FILE=$(abs "$SIDECAR_TOKEN_FILE")
API_TOKEN_FILE=$(abs "$API_TOKEN_FILE")

tmp=$(mktemp -d)
sidecar_pid=
server_pid=
cleanup() {
	[ -n "$server_pid" ] && kill "$server_pid" 2>/dev/null && wait "$server_pid" 2>/dev/null || true
	[ -n "$sidecar_pid" ] && kill "$sidecar_pid" 2>/dev/null && wait "$sidecar_pid" 2>/dev/null || true
	rm -rf "$tmp"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# The sidecar reads its token from ENGRAM_SIDECAR_TOKEN. Only that process
# gets the value; the server and the client read the files.
(
	cd runtime
	ENGRAM_PORT=$SIDECAR_PORT HF_HUB_OFFLINE=1 \
	ENGRAM_SIDECAR_TOKEN=$(cat "$SIDECAR_TOKEN_FILE") \
	exec "$PYTHON" -m engram_runtime
) >"$tmp/sidecar.log" 2>&1 &
sidecar_pid=$!

export ENGRAM_DATA_DIR="$tmp/data"
export ENGRAM_ADDR="127.0.0.1:$API_PORT"
export ENGRAM_SIDECAR_URL="http://127.0.0.1:$SIDECAR_PORT"
export ENGRAM_API_TOKEN_FILE="$API_TOKEN_FILE"
export ENGRAM_SIDECAR_TOKEN_FILE="$SIDECAR_TOKEN_FILE"
unset ENGRAM_API_TOKEN ENGRAM_SIDECAR_TOKEN ENGRAM_CODEC 2>/dev/null || true

"$ENGRAM" serve >"$tmp/server.log" 2>&1 &
server_pid=$!

echo "demo: waiting for the model to load (logs in $tmp while this runs)"
i=0
until "$ENGRAM" health 2>/dev/null | grep -q '^runtime: *ok$'; do
	i=$((i + 1))
	if [ "$i" -gt 480 ] || ! kill -0 "$sidecar_pid" 2>/dev/null || ! kill -0 "$server_pid" 2>/dev/null; then
		echo "demo: the sidecar or the server did not come up" >&2
		echo "--- sidecar log" >&2; tail -n 20 "$tmp/sidecar.log" >&2
		echo "--- server log" >&2; tail -n 20 "$tmp/server.log" >&2
		exit 1
	fi
	sleep 0.5
done

run() {
	printf '\n$ engram'
	for a in "$@"; do
		case $a in *[!A-Za-z0-9_./=-]*) printf ' "%s"' "$a" ;; *) printf ' %s' "$a" ;; esac
	done
	printf '\n'
	"$ENGRAM" "$@"
}

Q="What is Asha's account limit? Answer with the number only."

run put asha "Record 1: Asha's account limit is 4200 rupees."
run put ravi "Record 2: Ravi's account limit is 9100 rupees."
run ask "$Q"
run put asha "Record 1: Asha's account limit is 5000 rupees."
run ask "$Q"
run ask --as-of 2 "$Q"
run delete asha
run ask "$Q"
run list
run stats --server
