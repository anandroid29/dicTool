#!/usr/bin/env python3
"""strainX — Digital Image Correlation. Entry point."""
import sys
from pathlib import Path

# Permit ``python src/strainx/__main__.py`` from a source checkout. Installed entry
# points already put the source root on sys.path.
SOURCE_ROOT = Path(__file__).resolve().parents[1]
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

def main():
    frozen = getattr(sys, "frozen", False)
    if frozen and sys.argv[1:2] == ["--parameter-sweep"]:
        import cv2
        from run_parameter_sweep import main as run_sweep

        cv2.ocl.setUseOpenCL(False)
        del sys.argv[1]
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
        sys.exit(run_sweep(cpu_only=True))

    from PyQt6.QtGui import QFont
    from PyQt6.QtWidgets import QApplication
    from strainx.ui.wizard import Wizard

    if frozen:
        import cv2

        cv2.ocl.setUseOpenCL(False)

    app = QApplication(sys.argv)
    app.setApplicationName("CutCorr")
    app.setApplicationVersion("2.0.0")
    app.setFont(QFont("Inter, Segoe UI, Helvetica Neue, Arial", 11))
    w = Wizard()
    w.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
