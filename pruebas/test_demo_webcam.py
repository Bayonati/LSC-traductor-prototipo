"""Pruebas de la demo con cámara web (sin cámara). Ejecutar: python pruebas/test_demo_webcam.py

La cámara no se puede probar de forma automática, así que se simula: con las 6 fotos de
una seña de LSC70 se arma un video de 2.4 s (cada foto repetida 12 veces, como si la
cámara grabara a 30 cuadros por segundo) y se pasa por el mismo camino que usa la demo.
"""

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "flujo"))
sys.path.insert(0, str(RAIZ / "demo_webcam"))

from demo_webcam import _espejar_puntos, manos_vistas, reconocer_cuadros, texto_resultado
from extraer_puntos import TOTAL_PUNTOS, leer_entrada
from predecir import MODELO, cargar_modelo, elegir_cuadros

# 1. elegir_cuadros: vacío, menos cuadros que 6, exactamente 6, muchos y duplicados
assert elegir_cuadros([], 6) == []
assert elegir_cuadros([7], 6) == [7] * 6                       # uno solo -> se repite
assert elegir_cuadros(list(range(6)), 6) == list(range(6))    # justo 6 -> todos, en orden
muchos = elegir_cuadros(list(range(72)), 6)
assert muchos[0] == 0 and muchos[-1] == 71 and muchos == sorted(muchos)  # de principio a fin
assert elegir_cuadros([5, 5, 5], 6) == [5] * 6                # duplicados no rompen nada

# 2. Espejo de puntos: x -> 1 - x, sin tocar y, z; NaN sigue siendo NaN; negativos válidos
p = np.full((2, TOTAL_PUNTOS, 3), np.nan, dtype=np.float32)
p[0, 0] = (0.2, 0.3, -0.1)
p[1, 0] = (-0.1, 0.5, 0.0)
e = _espejar_puntos(p)
assert np.allclose(e[0, 0], (0.8, 0.3, -0.1)) and np.isclose(e[1, 0, 0], 1.1)
assert np.isnan(e[0, 1]).all() and np.isnan(p[0, 0, 0]) == False  # no modifica el original

# 3. Manos vistas: todo NaN -> (0, 0)
assert manos_vistas(np.full((6, TOTAL_PUNTOS, 3), np.nan)) == (0, 0)

# 4. Simulación de la cámara con un video de Per65 (persona que el modelo no vio)
BASE = RAIZ / "datos" / "LSC70" / "LSC70W" / "Per65"
if BASE.exists() and MODELO.exists():
    info = cargar_modelo()
    aciertos = 0
    with tempfile.TemporaryDirectory() as tmp:
        for sena in sorted(p for p in BASE.iterdir() if p.is_dir()):
            fotos, _ = leer_entrada(sena)
            video = Path(tmp) / f"{sena.name}.avi"
            h, w = fotos[0].shape[:2]
            vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (w, h))
            for f in fotos:
                for _ in range(12):
                    vw.write(f)
            vw.release()
            cuadros, fps = leer_entrada(video)
            assert len(cuadros) == 72, len(cuadros)
            top, puntos, usados = reconocer_cuadros(info, cuadros)
            assert len(usados) == 6 and puntos.shape == (6, TOTAL_PUNTOS, 3)
            assert len(texto_resultado(top, puntos)) >= 3
            aciertos += top[0][0] == sena.name
            print(f"  {sena.name:7s} -> {top[0][0]:7s} ({100 * top[0][1]:.0f} %)")
    print(f"  Video simulado de Per65: {aciertos}/10")
    assert aciertos >= 9, "Con video simulado debería acertar casi igual que con las fotos"
else:
    print("Prueba 4 omitida: falta el dataset o el modelo entrenado")

print("Todas las pruebas de la demo pasaron.")
