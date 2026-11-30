"""Reconoce palabras de LSC con el modelo entrenado.

Uso:
    python flujo/predecir.py --persona Per65                 # las 10 palabras de una persona
    python flujo/predecir.py datos/LSC70/LSC70W/Per65/HOLA   # una seña (carpeta de imágenes)
    python flujo/predecir.py mi_sena.mp4                     # un video (se toman 6 cuadros)

Idea: extrae los puntos con MediaPipe, calcula las características y le pide al modelo
la probabilidad de cada palabra. Complejidad: O(T) llamadas a MediaPipe por seña (T=6).
"""

import os
os.environ.setdefault("GLOG_minloglevel", "2")       # menos mensajes internos de MediaPipe
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np

from caracteristicas import POR_CUADRO, caracteristicas
from extraer_puntos import extraer_cuadros, leer_entrada

RAIZ = Path(__file__).resolve().parent.parent  # carpeta principal del proyecto
MODELO = RAIZ / "modelos" / "modelo_lsc70w.joblib"
BASE = RAIZ / "datos" / "LSC70" / "LSC70W"
NOMBRE = {"DIAS": "DÍAS", "ANNOS": "AÑOS"}


def cargar_modelo():
    if not MODELO.exists():
        sys.exit("No encuentro el modelo. Primero ejecuta: python flujo/entrenar.py")
    return joblib.load(MODELO)


def elegir_cuadros(cuadros, n):
    """Escoge n cuadros repartidos de forma pareja de principio a fin.
    El modelo se entrenó con n = 6 cuadros por seña; un video o la cámara dan muchos más.
    Si hay menos de n, se repiten algunos. Lista vacía -> lista vacía."""
    if len(cuadros) == 0:
        return []
    indices = np.linspace(0, len(cuadros) - 1, n).round().astype(int)
    return [cuadros[i] for i in indices]


def reconocer(modelo, cuadros):
    """cuadros BGR de una seña -> (top 3 [(palabra, prob)], puntos (n, 553, 3), cuadros usados)."""
    if len(cuadros) == 0:
        raise ValueError("No hay cuadros para reconocer")
    usados = elegir_cuadros(cuadros, modelo.n_features_in_ // POR_CUADRO)
    puntos = extraer_cuadros(usados, fps=30)  # igual que en el entrenamiento
    p = modelo.predict_proba(caracteristicas(puntos))[0]
    orden = np.argsort(p)[::-1][:3]
    return [(modelo.classes_[i], float(p[i])) for i in orden], puntos, usados


def top3(modelo, ruta):
    """Devuelve [(palabra, probabilidad), ...] con las 3 palabras más probables.
    ruta: carpeta de imágenes (como LSC70), una imagen o un video."""
    cuadros, _ = leer_entrada(ruta)
    if not cuadros:
        raise ValueError(f"No encontré imágenes en {ruta}")
    return reconocer(modelo, cuadros)[0]


def mostrar(palabra):
    return NOMBRE.get(palabra, palabra)


def una_sena(info, ruta):
    res = top3(info["modelo"], ruta)
    print(f"\nSeña: {ruta}")
    print(f"  Palabra reconocida: {mostrar(res[0][0])}  ({100*res[0][1]:.0f} % de confianza)")
    print("  Otras opciones:   " + ", ".join(f"{mostrar(w)} ({100*p:.0f} %)" for w, p in res[1:]))


def persona(info, pid):
    carpeta = BASE / pid
    if not carpeta.is_dir():
        sys.exit(f"No existe {carpeta}")
    vista = "NO vista en el entrenamiento" if pid in info["personas_prueba"] else \
        "ATENCIÓN: esta persona SÍ se usó para entrenar"
    print(f"\nPersona {pid} ({vista}) – modelo: {info['nombre']}\n")
    print(f"  {'Seña real':10s} {'Reconocida':12s} {'Confianza':>9s}  Resultado")
    aciertos = 0
    senas = sorted(p for p in carpeta.iterdir() if p.is_dir())
    for s in senas:
        (w, p), *_ = top3(info["modelo"], s)
        ok = w == s.name
        aciertos += ok
        print(f"  {mostrar(s.name):10s} {mostrar(w):12s} {100*p:8.0f} %  {'BIEN' if ok else 'MAL'}")
    print(f"\n  Acertó {aciertos} de {len(senas)} señas ({100*aciertos/len(senas):.0f} %)")
    return aciertos, len(senas)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Reconoce palabras de LSC70W")
    ap.add_argument("ruta", nargs="?", help="carpeta de imágenes, imagen o video de una seña")
    ap.add_argument("--persona", help="probar las 10 palabras de una persona, ej. Per65")
    a = ap.parse_args(argv)
    info = cargar_modelo()
    if a.persona:
        persona(info, a.persona)
    elif a.ruta:
        una_sena(info, a.ruta)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
