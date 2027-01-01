"""Build from tracked working files, including edits not yet committed."""
import base64
from io import BytesIO
from pathlib import Path
import subprocess
import tarfile

root = Path(__file__).resolve().parents[1]
paths = subprocess.check_output([
    "git", "ls-files", "-z", "--", "src", "scripts/run_parameter_sweep.py"
], cwd=root).decode().split("\0")
buffer = BytesIO()
with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
    for name in sorted(filter(None, paths)):
        archive.add(root / name, arcname=name, recursive=False)
payload = buffer.getvalue()

launcher = root / "CutCorr-Standalone.command"
launcher.write_bytes(b"""#!/bin/zsh
set -eu
set -o pipefail
cd "$HOME"
python_bin="${CUT_CORR_PYTHON:-$HOME/cut_corr/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    print -u2 "CutCorr needs the Python environment at $python_bin"
    exit 1
fi
runtime=$(/usr/bin/mktemp -d "${TMPDIR:-/tmp}/CutCorr.XXXXXXXX")
trap '[[ -z "$runtime" ]] || /bin/rm -rf -- "$runtime"' EXIT
/usr/bin/base64 -D <<'CUTCORR_ARCHIVE' | /usr/bin/tar -xzf - -C "$runtime"
""" + base64.encodebytes(payload) + b"""CUTCORR_ARCHIVE
"$python_bin" "$runtime/src/strainx/__main__.py"
""")
launcher.chmod(0o755)
print(launcher)
