"""Digital image correlation and strain analysis."""

import sys


# The Windows bundle intentionally omits the native CUDA backend.
CPU_ONLY = getattr(sys, "frozen", False)
