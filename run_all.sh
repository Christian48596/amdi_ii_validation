#!/usr/bin/env bash
# Run from an extracted ZIP or a Git checkout on macOS or Linux.
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# == 0 ]]; then set -- all; fi

bootstrap_python="${AMDI_PYTHON:-python3}"
if ! command -v "$bootstrap_python" >/dev/null; then
    echo "Install Python 3.10 or newer, or set AMDI_PYTHON to its executable." >&2
    exit 1
fi
task="$1"
native_mode=required
previous=""
for arg in "$@"; do
    if [[ "$arg" == "--plan" && "$task" == all ]]; then
        exec "$bootstrap_python" run_study.py "$@"
    fi
    case "$arg" in
        --vampyr=*|--vampyr-source=*) native_mode="${arg#*=}" ;;
        -h|--help)
            case "$task" in
                -h|--help|all|train|validate|prepare|evaluate|benchmark|report|figures|smoke|phantom-projection|photo-projection)
                    exec "$bootstrap_python" run_study.py "$@" ;;
            esac
            native_mode=auto ;;
    esac
    if [[ "$previous" == "--vampyr" || "$previous" == "--vampyr-source" ]]; then native_mode="$arg"; fi
    previous="$arg"
done

python_bin=""
if [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
    python_bin="$VIRTUAL_ENV/bin/python"
elif [[ -n "${CONDA_PREFIX:-}" && "${CONDA_DEFAULT_ENV:-base}" != "base" && -x "$CONDA_PREFIX/bin/python" ]]; then
    python_bin="$CONDA_PREFIX/bin/python"
elif [[ -x "$PWD/.amdi-native/env/bin/python" ]]; then
    python_bin="$PWD/.amdi-native/env/bin/python"
elif [[ -x "$PWD/.venv/bin/python" ]]; then
    python_bin="$PWD/.venv/bin/python"
fi

if [[ "$task" == "experiment" && "${2:-}" == 10 ]]; then task=localization; fi
case "$task" in
    all|validate|localization)
        if [[ "$native_mode" == required ]]; then
            if [[ -z "$python_bin" ]] || ! "$python_bin" -c 'from vampyr import vampyr2d' 2>/dev/null; then
                python_bin="$("$bootstrap_python" tools/native_environment.py)"
            fi
        fi ;;
esac
if [[ -z "$python_bin" ]]; then
    "$bootstrap_python" -m venv .venv
    python_bin="$PWD/.venv/bin/python"
fi
"$python_bin" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else "AMDI requires Python 3.10 or newer.")'
# Linux CPU runs can install a CPU-only PyTorch build.
if [[ "$(uname -s)" == Linux ]] && ! "$python_bin" -c 'import torch' 2>/dev/null; then
    "$python_bin" -m pip install --disable-pip-version-check --index-url https://download.pytorch.org/whl/cpu 'torch>=2.3'
fi
"$python_bin" -m pip install --disable-pip-version-check --quiet -r requirements.txt
exec "$python_bin" run_study.py "$@"
