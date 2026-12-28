#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-resume}" in
 all|resume) exec python3 scripts/run.py --resume;;
 status) exec python3 flow.py next;;
 pause) exec python3 -c 'import sys;sys.path.insert(0,"scripts");from common import WORK;(WORK/"PAUSE").touch()';;
 *) echo 'Supported commands are all, resume, status, pause' >&2;exit 2;;
esac
