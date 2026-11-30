#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -f "$project_dir/server/pokemon-showdown" || ! -f "$project_dir/server/dist/server/index.js" ]]; then
    echo "Local server setup is incomplete. Run $project_dir/setup_server.sh first." >&2
    exit 1
fi
cd "$project_dir/server"
exec node pokemon-showdown start --skip-build --no-security --port "${1:-8000}"
