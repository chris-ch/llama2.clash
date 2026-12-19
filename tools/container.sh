#!/usr/bin/env bash
# Run a command from haskell/ inside the Haskell container, e.g.
#   tools/container.sh cabal run openllm -- --temperature 0 "Hi"
#
# The repository is mounted at its host path, so paths in compiler and
# language-server output are valid on the host. Named volumes keep Cabal's
# package index and built dependencies between runs.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
image=${HASKELL_IMAGE:-openllm-haskell:local}

if ! docker image inspect "$image" >/dev/null 2>&1; then
  echo "Image $image not found; build it with: make image" >&2
  exit 1
fi

tty=()
if [[ -t 0 && -t 1 ]]; then tty=(--tty); fi

exec docker run --rm --init --interactive "${tty[@]}" \
  --volume "$root:$root" \
  --volume openllm-cabal-state:/home/haskell/.local/state/cabal \
  --volume openllm-haskell-cache:/home/haskell/.cache \
  --workdir "$root/haskell" \
  "$image" "$@"
