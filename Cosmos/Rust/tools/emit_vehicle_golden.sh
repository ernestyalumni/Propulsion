#!/usr/bin/env bash
# Emit the golden vectors of the vehicle library from the C++ side (story 16).
#
#   Cosmos/Rust/tools/emit_vehicle_golden.sh nozzle        one module
#   Cosmos/Rust/tools/emit_vehicle_golden.sh nozzle --check compare, do not write
#
# tools/emit_<module>_golden.cpp prints its table names, one per line, when run
# with the argument `list`, and prints one table as TSV when run with its name.
# The table goes to golden/<module>_<table>.tsv.
#
# Never regenerate a table to make a failing Rust comparison pass.
set -euo pipefail

module="${1:?usage: emit_vehicle_golden.sh <module> [--check]}"
mode="${2:-write}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

"${CXX:-c++}" -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -pedantic -Werror \
  -I "$root/Cosmos/Source" \
  "$root/Cosmos/Rust/tools/emit_${module}_golden.cpp" -o "$work/emit"

status=0
for table in $("$work/emit" list); do
  "$work/emit" "$table" > "$work/$table.tsv"
  target="$root/Cosmos/Rust/golden/${module}_${table}.tsv"
  if [ "$mode" = "--check" ]; then
    if cmp -s "$work/$table.tsv" "$target"; then
      echo "same     $(basename "$target")"
    else
      echo "DIFFERS  $(basename "$target")"
      status=1
    fi
  else
    cp "$work/$table.tsv" "$target"
    echo "wrote    $(basename "$target")"
  fi
done
exit "$status"
