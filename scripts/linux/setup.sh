#!/usr/bin/env bash
# Install only the requested profiles. Running setup again adds to the environment.
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."

if (( $# == 0 )); then set -- sim; fi
requirements=()
for profile in "$@"; do
    case "$profile" in
        core) ;;
        sim|dynamics|mock|build) requirements+=(-r "requirements/$profile.txt") ;;
        *) echo "Usage: bash scripts/linux/setup.sh [core|sim|dynamics|mock|build] ..." >&2; exit 2 ;;
    esac
done

venv=.venv-linux
python="$venv/bin/python"
if [[ $OSTYPE == msys* || $OSTYPE == cygwin* ]]; then
    venv=.venv-bash
    python="$venv/Scripts/python.exe"
fi

if [[ ! -x "$python" ]]; then
    interpreter=${PYTHON:-python3}
    "$interpreter" -m venv "$venv" || {
        echo "Use Python 3.10+ with venv support (Ubuntu: install python3-venv)." >&2
        exit 1
    }
fi
"$python" -c 'import sys; sys.exit("Python 3.10+ required") if sys.version_info < (3, 10) else print(sys.version)'
if (( ${#requirements[@]} )); then
    "$python" -m pip install "${requirements[@]}"
    "$python" -m pip check
fi
echo "Ready. Try: bash scripts/linux/run.sh square"
