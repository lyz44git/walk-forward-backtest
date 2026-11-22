#!/usr/bin/env bash
# ./reproduce.sh test     build the C++ code and run the test suite (no download)
# ./reproduce.sh check    the above, then recompute the Part 1 statistics from the saved weekly series
# The full pipeline takes hours and is listed step by step in the README.
set -euo pipefail
cd "$(dirname "$0")"
run_tests() { python3 native/build.py; QMB_REQUIRE_NATIVE=1 python3 -m pytest tests -q; }
case "${1:-test}" in
  test) run_tests ;;
  check) run_tests; python3 scripts/06_recompute_check.py ;;
  *) echo "usage: ./reproduce.sh [test|check]" >&2; exit 2 ;;
esac
