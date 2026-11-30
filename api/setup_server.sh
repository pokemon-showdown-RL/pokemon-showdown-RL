#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
server_dir="$project_dir/server"
commit="$(cat "$project_dir/SHOWDOWN_COMMIT")"
if [[ -e "$server_dir" ]]; then
    for required in pokemon-showdown package.json package-lock.json config/config.js dist/server/index.js dist/sim/index.js node_modules/sockjs/package.json; do
        if [[ ! -f "$server_dir/$required" ]]; then
            echo "Incomplete local server: missing $required" >&2
            echo "Restore the server directory or move it aside, then rerun this setup script." >&2
            exit 1
        fi
    done
    echo "Local server is ready: $server_dir"
    exit 0
fi
git clone https://github.com/smogon/pokemon-showdown.git "$server_dir"
git -C "$server_dir" checkout --detach "$commit"
cd "$server_dir"
npm ci --omit=optional
node build
cp config/config-example.js config/config.js
cat >> config/config.js <<'CONFIG'

// Local integration prototype: listen only on this computer.
exports.bindaddress = '127.0.0.1';
exports.port = 8000;
exports.repl = false;
CONFIG
echo "Ready. Start with: $project_dir/start_server.sh"
