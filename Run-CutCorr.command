#!/bin/zsh
set -eu
cd "$(dirname "$0")"
python_bin="${CUT_CORR_PYTHON:-$HOME/cut_corr/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    python_bin=python3
fi
exec "$python_bin" src/strainx/__main__.py
