#!/usr/bin/env bash
set -eu
umask 077
: "${O:?Set O to the persistent Student Value workspace}"
source "$O/env"
cd "$R"
exec python3 -u "$CODE/flow_run.py" "${1:-all}"
