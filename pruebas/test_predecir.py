"""Pruebas de flujo/predecir.py con un modelo de juguete. Ejecutar: python pruebas/test_predecir.py"""

import sys
import tempfile
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "flujo"))  # para importar el flujo

from caracteristicas import POR_CUADRO
from predecir import mostrar, top3

RAIZ = Path(__file__).resolve().parent.parent  # carpeta principal del proyecto
rng = np.random.default_rng(1)

# Modelo de juguete: 3 palabras, características aleatorias del tamaño real
F = 6 * POR_CUADRO
modelo = LogisticRegression(max_iter=200).fit(rng.normal(size=(30, F)), ["HOLA", "YO", "ANNOS"] * 10)

# 1. Nombres legibles: las carpetas no tienen tildes ni Ñ
assert mostrar("ANNOS") == "AÑOS" and mostrar("DIAS") == "DÍAS" and mostrar("HOLA") == "HOLA"

# 2. Carpeta vacía -> error claro (ValueError), no un fallo raro
with tempfile.TemporaryDirectory() as vacia:
    try:
        top3(modelo, vacia)
        raise AssertionError("Debía fallar con carpeta vacía")
    except ValueError:
        pass

# 3. Seña real: 3 opciones, ordenadas de mayor a menor, probabilidades válidas
SENA = RAIZ / "datos" / "LSC70" / "LSC70W" / "Per01" / "HOLA"
if SENA.exists():
    res = top3(modelo, SENA)
    assert len(res) == 3
    probs = [p for _, p in res]
    assert probs == sorted(probs, reverse=True)
    assert all(0 <= p <= 1 for p in probs) and sum(probs) <= 1 + 1e-9
    assert {w for w, _ in res} == {"HOLA", "YO", "ANNOS"}  # sin palabras repetidas
else:
    print("Prueba 3 omitida: falta el dataset LSC70")

print("Todas las pruebas de predicción pasaron.")
