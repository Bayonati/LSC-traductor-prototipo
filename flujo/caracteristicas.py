"""Convierte los puntos de MediaPipe en un vector de números por seña.

Idea:
  1. Se usan solo la parte de arriba del cuerpo (nariz, hombros, codos, muñecas) y las dos manos. La cara no se usa porque LSC70 trae las caras pixeladas.
  
  2. Normalización global: todo se centra en el punto medio de los hombros y se divide
     por el ancho de hombros -> no importa dónde está la persona ni qué tan cerca.
  3. Forma de la mano: cada mano además se describe respecto a su propia muñeca y su
     tamaño -> captura la configuración de los dedos sin importar dónde está la mano.
  4. Los puntos no detectados (NaN) pasan a 0 y se agrega una marca 1/0 de "mano vista".

Complejidad: tiempo O(N * T * P), espacio O(N * F), con N señas, T cuadros,
P puntos usados y F números por seña (F = T * 184).
"""

import warnings

import numpy as np

from extraer_puntos import PARTES

# Posiciones de cada parte dentro de los 553 puntos
INI_CUERPO = PARTES["cara"]
INI_IZQ = INI_CUERPO + PARTES["cuerpo"]
INI_DER = INI_IZQ + PARTES["mano_izq"]

# Puntos del cuerpo (numeración de MediaPipe Pose)
NARIZ, HOMBRO_I, HOMBRO_D, CODO_I, CODO_D, MUNECA_I, MUNECA_D = 0, 11, 12, 13, 14, 15, 16
CUERPO_USADO = [NARIZ, HOMBRO_I, HOMBRO_D, CODO_I, CODO_D, MUNECA_I, MUNECA_D]

ASPECTO = 640 / 480  # las imágenes de LSC70 miden 640x480; x e y vienen normalizados distinto
POR_CUADRO = len(CUERPO_USADO) * 2 + 21 * 2 * 4 + 2  # = 184


def _mano_local(mano):
    """mano (T, 21, 2) -> forma de la mano respecto a la muñeca (punto 0), escalada por su tamaño."""
    rel = mano - mano[:, :1, :]
    with warnings.catch_warnings():  # mano no vista en un cuadro -> NaN esperado
        warnings.simplefilter("ignore", RuntimeWarning)
        tam = np.nanmax(np.linalg.norm(rel, axis=2), axis=1, keepdims=True)  # (T, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = rel / tam[..., None]
    return rel


def caracteristicas_sena(sena):
    """sena (T, 553, 3) -> vector (T * POR_CUADRO,)."""
    T = sena.shape[0]
    xy = sena[:, :, :2].astype(np.float64).copy()
    xy[:, :, 0] *= ASPECTO  # corregir la proporción de la imagen

    cuerpo = xy[:, INI_CUERPO:INI_CUERPO + PARTES["cuerpo"]]
    izq = xy[:, INI_IZQ:INI_IZQ + 21]
    der = xy[:, INI_DER:INI_DER + 21]

    # Centro y escala a partir de los hombros (promedio de los cuadros donde se ven)
    medio = (cuerpo[:, HOMBRO_I] + cuerpo[:, HOMBRO_D]) / 2          # (T, 2)
    ancho = np.linalg.norm(cuerpo[:, HOMBRO_I] - cuerpo[:, HOMBRO_D], axis=1)  # (T,)
    if np.isnan(medio).all() or np.isnan(ancho).all() or np.nanmean(ancho) == 0:
        centro, escala = np.zeros(2), 1.0  # sin hombros: no se normaliza
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            centro, escala = np.nanmean(medio, axis=0), np.nanmean(ancho)

    def glob(p):
        return (p - centro) / escala

    partes = [
        glob(cuerpo[:, CUERPO_USADO]).reshape(T, -1),
        glob(izq).reshape(T, -1),
        glob(der).reshape(T, -1),
        _mano_local(izq).reshape(T, -1),
        _mano_local(der).reshape(T, -1),
        (~np.isnan(izq[:, 0, 0])).astype(np.float64)[:, None],  # ¿se vio la mano izquierda?
        (~np.isnan(der[:, 0, 0])).astype(np.float64)[:, None],  # ¿se vio la mano derecha?
    ]
    v = np.concatenate(partes, axis=1)
    return np.nan_to_num(v, nan=0.0).reshape(-1).astype(np.float32)


NOMBRES_CUERPO = ["nariz", "hombro_izq", "hombro_der", "codo_izq", "codo_der", "muñeca_izq", "muñeca_der"]
# Los 21 puntos de la mano en MediaPipe: 0 = muñeca, luego 4 por dedo (base -> punta)
NOMBRES_MANO = ["muñeca"] + [f"{dedo}_{k}" for dedo in ("pulgar", "índice", "medio", "anular", "meñique")
                             for k in ("base", "medio1", "medio2", "punta")]


def nombres_caracteristicas(T=6):
    """Nombre legible de cada uno de los T * POR_CUADRO números, en el mismo orden que
    caracteristicas_sena. Ej.: 'c3 mano_der índice_punta y'  (c3 = cuadro 3).
    'pos' = posición respecto a los hombros; 'forma' = respecto a la muñeca de esa mano."""
    por_cuadro = [f"{n} {e}" for n in NOMBRES_CUERPO for e in "xy"]
    for tipo in ("pos", "forma"):
        for mano in ("mano_izq", "mano_der"):
            por_cuadro += [f"{mano} {tipo} {n} {e}" for n in NOMBRES_MANO for e in "xy"]
    por_cuadro += ["¿se ve mano_izq?", "¿se ve mano_der?"]
    assert len(por_cuadro) == POR_CUADRO
    return [f"c{t + 1} {n}" for t in range(T) for n in por_cuadro]


def caracteristicas(X):
    """X (N, T, 553, 3) -> matriz (N, T * POR_CUADRO). Acepta N = 0."""
    X = np.asarray(X)
    if X.ndim == 3:  # una sola seña
        X = X[None]
    T = X.shape[1] if X.ndim == 4 else 0
    if len(X) == 0:
        return np.empty((0, T * POR_CUADRO), dtype=np.float32)
    return np.stack([caracteristicas_sena(s) for s in X])
