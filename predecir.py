"""Reconoce palabras de LSC con el modelo entrenado.

Uso:
    python predecir.py --persona Per65                      # las 10 palabras de una persona
    python predecir.py datos/LSC70/LSC70W/Per65/HOLA        # una seña (carpeta de imágenes)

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

from caracteristicas import caracteristicas
from extraer_puntos import extraer_cuadros, leer_entrada

AQUI = Path(__file__).parent
MODELO = AQUI / "modelos" / "modelo_lsc70w.joblib"
BASE = AQUI / "datos" / "LSC70" / "LSC70W"
NOMBRE = {"DIAS": "DÍAS", "ANNOS": "AÑOS"}


def cargar_modelo():
    if not MODELO.exists():
        sys.exit("No encuentro el modelo. Primero ejecuta: python entrenar.py")
    return joblib.load(MODELO)


def top3(modelo, ruta):
    """Devuelve [(palabra, probabilidad), ...] con las 3 palabras más probables."""
    cuadros, fps = leer_entrada(ruta)
    if not cuadros:
        raise ValueError(f"No encontré imágenes en {ruta}")
    x = caracteristicas(extraer_cuadros(cuadros, fps))
    p = modelo.predict_proba(x)[0]
    orden = np.argsort(p)[::-1][:3]
    return [(modelo.classes_[i], float(p[i])) for i in orden]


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
