"""Pruebas de flujo/caracteristicas.py. Ejecutar: python pruebas/test_caracteristicas.py"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "flujo"))  # para importar el flujo

from caracteristicas import POR_CUADRO, caracteristicas, caracteristicas_sena
from extraer_puntos import TOTAL_PUNTOS

rng = np.random.default_rng(0)
T = 6


def sena_falsa():
    """Seña aleatoria con todos los puntos visibles (sin NaN)."""
    s = rng.uniform(0.2, 0.8, size=(T, TOTAL_PUNTOS, 3)).astype(np.float32)
    return s


# 1. Entrada vacía: 0 señas -> matriz (0, F)
assert caracteristicas(np.empty((0, T, TOTAL_PUNTOS, 3))).shape == (0, T * POR_CUADRO)

# 2. Una sola seña (sin dimensión N) -> una fila con el tamaño esperado
s = sena_falsa()
v = caracteristicas(s)
assert v.shape == (1, T * POR_CUADRO)
assert np.isfinite(v).all()

# 3. Mover a la persona (sumar una constante a x, y) no cambia el resultado
s2 = s.copy(); s2[:, :, 0] += 0.1; s2[:, :, 1] -= 0.05
assert np.allclose(caracteristicas_sena(s), caracteristicas_sena(s2), atol=1e-4)

# 4. Agrandar a la persona (escalar alrededor de un punto) no cambia el resultado
s3 = s.copy(); s3[:, :, :2] = 0.5 + (s3[:, :, :2] - 0.5) * 1.7
assert np.allclose(caracteristicas_sena(s), caracteristicas_sena(s3), atol=1e-4)

# 5. Valores negativos (puntos fuera de la imagen) se procesan sin problema
s4 = s.copy(); s4[:, :, :2] -= 1.0
assert np.isfinite(caracteristicas_sena(s4)).all()
assert np.allclose(caracteristicas_sena(s), caracteristicas_sena(s4), atol=1e-4)

# 6. Todo NaN (nadie detectado) -> vector de ceros, sin NaN ni infinitos
vacia = np.full((T, TOTAL_PUNTOS, 3), np.nan, dtype=np.float32)
z = caracteristicas_sena(vacia)
assert np.isfinite(z).all() and (z == 0).all()

# 7. Mano izquierda no detectada -> su marca "mano vista" es 0 y la de la derecha es 1
s5 = s.copy(); s5[:, 511:532] = np.nan
f = caracteristicas_sena(s5).reshape(T, POR_CUADRO)
assert (f[:, -2] == 0).all() and (f[:, -1] == 1).all()

# 8. Duplicados: dos señas iguales dan exactamente el mismo vector
d = caracteristicas(np.stack([s, s]))
assert np.array_equal(d[0], d[1])

print("Todas las pruebas de características pasaron.")
