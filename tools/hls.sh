#!/usr/bin/env bash
# Language server for VS Code (haskell.serverExecutablePath), run in the container.
exec "$(dirname "${BASH_SOURCE[0]}")/container.sh" haskell-language-server-wrapper "$@"
