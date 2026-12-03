#!/bin/bash
# usage: serve/install.sh [UNIT [PORT [MODEL [CONTEXT [extra llama-server args]]]]]
# Installs and enables a systemd user service for Peregrine v2.
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
UNIT="${1:-peregrine}"
PORT="${2:-8087}"
MODEL="${3:-$REPO_ROOT/models/Ornith-1.5-35B-peregrine-v2-Q5_0-exps.gguf}"
CONTEXT="${4:-262144}"
shift $(($# >= 4 ? 4 : $#))

[ -f "$MODEL" ] || { echo "Missing model $MODEL (run models/make.sh first)" >&2; exit 1; }

UNIT_DIR="$HOME/.config/systemd/user"
mkdir -p "$UNIT_DIR"

EXTRA_ARGS=""
if [ $# -gt 0 ]; then
    EXTRA_ARGS=" $*"
fi

cat > "$UNIT_DIR/$UNIT.service" <<EOF
[Unit]
Description=Peregrine v2 (Ornith-1.5-35B-A3B on port $PORT)
After=network-online.target

[Service]
Type=simple
ExecStart=$REPO_ROOT/serve/serve.sh $PORT $MODEL $CONTEXT$EXTRA_ARGS
Restart=on-failure
RestartSec=5s

[Install]
WantedBy=default.target
EOF

systemctl --user daemon-reload
systemctl --user enable -q "$UNIT"
echo "Installed $UNIT_DIR/$UNIT.service"
echo "Start with: systemctl --user start $UNIT"
