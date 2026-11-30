"""Corre todas las pruebas una tras otra y dice cuáles pasaron.

Uso (desde la carpeta principal):  .\\.venv\\Scripts\\python.exe pruebas\\correr_todas.py
"""

import subprocess
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
pruebas = sorted(AQUI.glob("test_*.py"))
fallaron = []
for p in pruebas:
    t = time.time()
    r = subprocess.run([sys.executable, str(p)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    ok = r.returncode == 0
    print(f"{'PASÓ ' if ok else 'FALLÓ'}  {p.name:28s} ({time.time() - t:.0f} s)")
    if not ok:
        fallaron.append(p.name)
        print(r.stdout[-1500:], r.stderr[-1500:], sep="\n")
print(f"\n{len(pruebas) - len(fallaron)} de {len(pruebas)} archivos de pruebas pasaron.")
sys.exit(1 if fallaron else 0)
