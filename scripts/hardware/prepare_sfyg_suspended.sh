#!/usr/bin/env bash
# Guest defaults for the feet-clear SFYG setup. Pass --execute to enable prepare.
set -eu
here="$(cd -- "$(dirname -- "$0")" && pwd)"
exec python3 -B -u -X faulthandler "$here/run_sfyg_lifecycle.py" \
  --suspended-prepare \
  --robot_ip 10.192.1.2 \
  --bundle_dir "$HOME/models/sfyg_robust5000" \
  --preflight "$HOME/sfyg_shadow/config/legs_prepare.json" \
  --arm_status_file "$HOME/sfyg_shadow/run/arm_monitor.json" \
  --output_dir "$HOME/sfyg_shadow/logs/suspended_$(date +%Y%m%d_%H%M%S_%N)_$$" \
  "$@"
