#!/usr/bin/env python3
"""Regenerate notebooks/glimmer_cell.py (the one-paste Colab cell). Run after editing either source file."""
import base64
import zlib
from pathlib import Path

R = Path(__file__).resolve().parent.parent
CELL = '# MUSE GLIMMER 1.5 TUNED - one paste, any Colab GPU with 22+ GB (A100/G4 best)\n# Built by scripts/make_glimmer_cell.py from keepalive_proxy.py + colab_glimmer.sh\nimport base64, zlib\nD = lambda s: zlib.decompress(base64.b64decode(s)).decode()\nopen("/content/keepalive_proxy.py", "w").write(D("%s"))\nopen("/content/colab_glimmer.sh", "w").write(D("%s"))\n!bash /content/colab_glimmer.sh\n'
b = lambda p: base64.b64encode(zlib.compress((R / p).read_bytes(), 9)).decode()
(R / "notebooks/glimmer_cell.py").write_text(CELL % (b("scripts/keepalive_proxy.py"), b("scripts/colab_glimmer.sh")))
print("wrote notebooks/glimmer_cell.py")
