#!/usr/bin/env bash
# Run the report with the empirical tools when installed on the Xi'an cluster.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
project=$(cd -- "$here/../../.." && pwd -P)
environment="$project/reproducibility/01_empirical_noise/environment"
entry=offline.py
if [[ "$#" -gt 0 && "$1" == serve ]]; then
    entry=server.py
    shift
fi
if [[ -d "$environment/.runtime/toolchain" ]]; then
    exec bash "$environment/run.sh" python3 -B "$here/$entry" "$@"
fi
exec "${PYTHON:-python3}" -B "$here/$entry" "$@"
