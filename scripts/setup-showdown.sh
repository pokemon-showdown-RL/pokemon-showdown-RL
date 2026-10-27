#!/usr/bin/env bash
#
# setup-showdown.sh — wire this project's RL chat plugin into an EXTERNAL
# Pokémon Showdown checkout (Option 1: Showdown lives outside the repo; we
# only keep the plugin here and symlink it in).
#
# Usage:
#   scripts/setup-showdown.sh /path/to/pokemon-showdown
#   PS_DIR=/path/to/pokemon-showdown scripts/setup-showdown.sh
#
# If the checkout doesn't exist yet, this will offer to clone it.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PS_DIR="${1:-${PS_DIR:-}}"

if [ -z "$PS_DIR" ]; then
  echo "Usage: $0 /path/to/pokemon-showdown   (or set PS_DIR env var)" >&2
  exit 1
fi

# Clone Showdown if the target doesn't exist yet.
if [ ! -d "$PS_DIR" ]; then
  echo "No checkout at $PS_DIR — cloning Pokémon Showdown (shallow)..."
  git clone --depth 1 https://github.com/smogon/pokemon-showdown.git "$PS_DIR"
fi

# NOTE: rlspawn.ts imports "../rooms" / "../users", which only resolve from the
# top-level chat-plugins dir. Do NOT move it into a private/ subdir without also
# changing those imports to "../../".
PLUGIN_SRC="$REPO_DIR/plugins/rlspawn.ts"
PLUGIN_DST_DIR="$PS_DIR/server/chat-plugins"
CONFIG_SRC="$REPO_DIR/showdown-config.js"
CONFIG_DST="$PS_DIR/config/config.js"

[ -f "$PLUGIN_SRC" ] || { echo "Missing canonical plugin: $PLUGIN_SRC" >&2; exit 1; }

# 1. Symlink the plugin into Showdown's (recursively-scanned) private plugin dir.
mkdir -p "$PLUGIN_DST_DIR"
ln -sf "$PLUGIN_SRC" "$PLUGIN_DST_DIR/rlspawn.ts"
echo "linked  $PLUGIN_DST_DIR/rlspawn.ts -> $PLUGIN_SRC"

# 2. Install config.js if the checkout doesn't already have one.
if [ ! -f "$CONFIG_DST" ]; then
  if [ -f "$CONFIG_SRC" ]; then
    cp "$CONFIG_SRC" "$CONFIG_DST"
    echo "copied  $CONFIG_DST (from repo)"
  else
    cp "$PS_DIR/config/config-example.js" "$CONFIG_DST"
    echo "copied  $CONFIG_DST (from config-example.js)"
  fi
fi

# 3. Build so the plugin compiles into dist/.
echo "building Showdown..."
( cd "$PS_DIR" && node build >/dev/null )

if [ -f "$PS_DIR/dist/server/chat-plugins/rlspawn.js" ]; then
  echo "OK: plugin compiled to dist/server/chat-plugins/rlspawn.js"
else
  echo "WARNING: expected dist plugin not found — check the build output." >&2
  exit 1
fi

echo
echo "Done. Start a server with:"
echo "  cd \"$PS_DIR\" && node pokemon-showdown start --no-security --port 8000"
echo
echo "Point your training code's PS_DIR at: $PS_DIR"
