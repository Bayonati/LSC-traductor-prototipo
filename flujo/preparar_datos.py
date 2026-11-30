"""Extrae los puntos clave de todas las señas de LSC70W y los guarda en un solo archivo.

Idea: recorre persona por persona; para cada seña (carpeta con 6 imágenes) saca los
puntos con MediaPipe. Guarda un archivo por persona en datos/cache/ (así, si el proceso
se corta, al volver a correrlo retoma donde iba) y al final los junta en
datos/lsc70w_puntos.npz con:
    X        -> (N, 6, 553, 3)  puntos por seña
    y        -> (N,)            palabra (texto)
    persona  -> (N,)            id de la persona (para evaluar con personas no vistas)

Complejidad: tiempo O(N * T) llamadas a MediaPipe (N señas, T=6 cuadros);
espacio O(N * T * P) con P=553 puntos.

Uso:
    python flujo/preparar_datos.py              # todas las personas
    python flujo/preparar_datos.py Per01 Per02  # solo algunas (para probar)
"""

import sys
import time
from pathlib import Path

import numpy as np

from extraer_puntos import extraer_cuadros, leer_entrada

RAIZ = Path(__file__).resolve().parent.parent  # carpeta principal del proyecto
BASE = RAIZ / "datos" / "LSC70" / "LSC70W"
CACHE = RAIZ / "datos" / "cache"
SALIDA = RAIZ / "datos" / "lsc70w_puntos.npz"


def procesar_persona(carpeta_persona):
    """Devuelve (X, y) de una persona: X (10, 6, 553, 3), y (10,)."""
    X, y = [], []
    for sena in sorted(p for p in carpeta_persona.iterdir() if p.is_dir()):
        cuadros, _ = leer_entrada(sena)
        X.append(extraer_cuadros(cuadros, fps=30))
        y.append(sena.name)
    return np.stack(X), np.array(y)


def main(filtro):
    CACHE.mkdir(parents=True, exist_ok=True)
    personas = sorted(p for p in BASE.iterdir() if p.is_dir())
    if filtro:
        personas = [p for p in personas if p.name in filtro]
    inicio = time.time()
    for i, p in enumerate(personas, 1):
        archivo = CACHE / f"{p.name}.npz"
        if archivo.exists():
            continue
        X, y = procesar_persona(p)
        np.savez_compressed(archivo, X=X, y=y)
        print(f"[{i}/{len(personas)}] {p.name} listo ({time.time() - inicio:.0f} s)", flush=True)

    # Juntar todo
    Xs, ys, ps = [], [], []
    for p in personas:
        d = np.load(CACHE / f"{p.name}.npz")
        Xs.append(d["X"]); ys.append(d["y"]); ps.append(np.full(len(d["y"]), p.name))
    X, y, persona = np.concatenate(Xs), np.concatenate(ys), np.concatenate(ps)
    destino = SALIDA if not filtro else SALIDA.with_name("lsc70w_puntos_prueba.npz")
    np.savez_compressed(destino, X=X, y=y, persona=persona)
    print(f"Guardado {destino.name}: X={X.shape}, {len(set(y))} palabras, {len(set(persona))} personas")


if __name__ == "__main__":
    main(sys.argv[1:])
