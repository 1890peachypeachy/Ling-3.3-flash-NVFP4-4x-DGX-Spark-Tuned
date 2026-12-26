#!/usr/bin/env bash
set -euo pipefail
export LING_DSPARK=1
exec bash "$(dirname "$0")/launch-b12x-262k.sh" "$@"
