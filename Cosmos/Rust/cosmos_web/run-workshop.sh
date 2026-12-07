#!/usr/bin/env bash
# Open the cold-gas workshop as a native Linux desktop window.
set -euo pipefail

lab="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
rust_root="$(cd "$lab/.." && pwd)"
web="$lab/web"
dist="$web/dist"
binary="$rust_root/target/workshop-desktop/cold-gas-desktop"
source_file="$lab/desktop/main.rs"

if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --install-launcher ) ]]; then
  printf 'Usage: %s [--install-launcher]\n' "$0" >&2
  exit 2
fi

if [[ "$(uname -s)" != Linux ]]; then
  printf 'The desktop launcher uses WebKitGTK on Linux. Use run-lab.sh --thruster on this OS.\n' >&2
  exit 1
fi

if [[ ! -x "$binary" || "$source_file" -nt "$binary" ]]; then
  mkdir -p "$(dirname "$binary")"
  rustc --edition 2021 -O "$source_file" -o "$binary"
fi

if [[ ! -f "$dist/cold-gas.html" ]] ||
   [[ -n "$(find "$web/src" "$lab/src" "$rust_root/cosmos_propulsion/src" \
      "$rust_root/cosmos_numerical/src" "$rust_root/cosmos_dynamics/src" \
      "$web/cold-gas.html" "$web/vite.config.ts" "$web/package.json" "$web/package-lock.json" \
      "$lab/Cargo.toml" "$rust_root/Cargo.lock" \
      -type f -newer "$dist/cold-gas.html" -print -quit)" ]]; then
  cd "$web"
  [[ -d node_modules ]] || npm ci
  npm run build
fi

if [[ "${1:-}" == --install-launcher ]]; then
  applications="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
  mkdir -p "$applications"
  entry="$applications/cosmos-cold-gas-workshop.desktop"
  escaped="$(printf '%s' "$lab/run-workshop.sh" | sed 's/[\\\\"$\x60]/\\\\\\\\&/g; s/%/%%/g')"
  cat > "$entry" <<EOF_APP
[Desktop Entry]
Type=Application
Name=Cold-Gas Workshop
Comment=Cosmos cold-gas thruster simulation
Exec="$escaped"
Icon=applications-science
Terminal=false
Categories=Education;
EOF_APP
  printf 'Installed %s\n' "$entry"
  exit 0
fi

exec "$binary" "$dist"
