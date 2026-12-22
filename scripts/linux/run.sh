#!/usr/bin/env bash
# All relative arguments, including scene paths and output paths, use the repo root.
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."

command=${1:-help}
case "$command" in
    square|orbit|lawnmower) target="splat/sim/examples/${command}_mission.py" ;;
    replay) target=splat/sim/examples/replay_real_flight.py ;;
    viewer) target=splat/app/sim_launcher.py ;;
    dynamics) target=splat/dynamics/run.py ;;
    build) target=splat/build_scene.py ;;
    mock) target=bench/run_bench.py ;;
    test) target=pytest ;;
    *)
        echo "Usage: bash scripts/linux/run.sh {square|orbit|lawnmower|replay|viewer|dynamics|build|mock|test} [options]"
        case "$command" in help|-h|--help) exit 0 ;; *) exit 2 ;; esac ;;
esac
shift

python=.venv-linux/bin/python
if [[ $OSTYPE == msys* || $OSTYPE == cygwin* ]]; then python=.venv-bash/Scripts/python.exe; fi
if [[ ! -x "$python" ]]; then
    echo "Missing $python. Run bash scripts/linux/setup.sh first." >&2
    exit 1
fi
case "$command" in
    test) exec "$python" -m pytest splat/sim/tests splat/dynamics/tests "$@" ;;
    mock)
        export TWINFLIE_HTTP_HOST=127.0.0.1
        exec "$python" "$target" --out runs/mock/results.csv "$@" ;;
    *) exec "$python" "$target" "$@" ;;
esac
