"""Análisis extra para validar los resultados y estudiar limitaciones.

1. Fuga de datos: ¿hay señas casi idénticas entre personas distintas (imágenes repetidas)?
   Se compara la distancia al vecino más cercano de otra persona contra la distancia
   típica entre señas de la misma palabra.
2. ¿Qué información importa? Se repite la validación por persona quitando partes:
   solo el primer cuadro (sin movimiento), solo manos, solo cuerpo.

Uso: python flujo/analisis_extra.py   (escribe resultados/analisis_extra.md)
"""

from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.neighbors import NearestNeighbors

from caracteristicas import POR_CUADRO, caracteristicas

RAIZ = Path(__file__).resolve().parent.parent  # carpeta principal del proyecto
d = np.load(RAIZ / "datos" / "lsc70w_puntos.npz")
X, y, g = caracteristicas(d["X"]), d["y"], d["persona"]
lineas = ["# Análisis extra\n"]

# ---- 1. Fuga de datos ----
nn = NearestNeighbors(n_neighbors=40).fit(X)
dist, idx = nn.kneighbors(X)
min_otra = []
for i in range(len(X)):
    otros = [dd for dd, j in zip(dist[i], idx[i]) if g[j] != g[i]]
    min_otra.append(otros[0] if otros else np.inf)
min_otra = np.array(min_otra)
mediana = np.median(min_otra)
sospechosas = int((min_otra < 0.05 * mediana).sum())
lineas += ["## 1. ¿Hay señas repetidas entre personas?\n",
           f"- Distancia mediana al vecino más cercano de **otra** persona: {mediana:.2f}",
           f"- Señas casi idénticas a una de otra persona (distancia < 5 % de la mediana): **{sospechosas}**",
           f"- Distancia mínima encontrada: {min_otra.min():.2f}\n"]
print(lineas[-3], lineas[-2], sep="\n")

# ---- 2. ¿Qué información importa? ----
T = X.shape[1] // POR_CUADRO
F = X.reshape(len(X), T, POR_CUADRO)
n_cuerpo, n_mano = 7 * 2, 21 * 2
c_cuerpo = slice(0, n_cuerpo)
c_manos = np.r_[n_cuerpo:n_cuerpo + 4 * n_mano + 2]  # manos globales + locales + marcas
variantes = {
    "Completo (6 cuadros, cuerpo + manos)": F.reshape(len(X), -1),
    "Solo el primer cuadro (sin movimiento)": F[:, :1].reshape(len(X), -1),
    "Solo manos (6 cuadros)": F[:, :, c_manos].reshape(len(X), -1),
    "Solo cuerpo: hombros, codos, muñecas (6 cuadros)": F[:, :, c_cuerpo].reshape(len(X), -1),
}
lineas += ["## 2. ¿Qué información usa el modelo?\n",
           "Bosque aleatorio, validación cruzada agrupada por persona (5 grupos, 70 personas).\n",
           "| Variante | Acierto |", "|---|---|"]
for nombre, Xv in variantes.items():
    acc = cross_val_score(RandomForestClassifier(300, random_state=0, n_jobs=-1), Xv, y,
                          groups=g, cv=GroupKFold(5))
    lineas.append(f"| {nombre} | {100*acc.mean():.1f} % ± {100*acc.std():.1f} |")
    print(lineas[-1])

(RAIZ / "resultados" / "analisis_extra.md").write_text("\n".join(lineas) + "\n", encoding="utf-8")
print("Guardado: resultados/analisis_extra.md")
