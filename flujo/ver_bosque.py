"""Muestra por dentro el bosque aleatorio entrenado (para entender cómo decide).

Idea: un bosque aleatorio son muchos árboles de decisión. Cada árbol hace preguntas
de sí/no sobre los números de la seña ("¿la punta del índice derecho está arriba de
cierto valor?") hasta llegar a una palabra. Cada árbol se entrena con una muestra
distinta de señas y mira subconjuntos distintos de números, así se equivocan distinto;
al final se promedian sus respuestas (en la práctica, votan).

Genera en resultados/:
  arbol_ejemplo.png   las primeras 3 preguntas de uno de los 300 árboles
  importancia.png     qué partes del cuerpo y qué cuadros usa más el bosque
  votos.png           cómo votan los 300 árboles para una seña de una persona no vista
  bosque.md           los mismos datos en texto

Complejidad: O(A * N * h) para los votos y la importancia (A árboles, N señas,
h profundidad del árbol); no se reentrena nada.

Uso: python flujo/ver_bosque.py [persona] [palabra]     (por defecto Per65 HOLA)
"""

import sys
from collections import Counter
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from caracteristicas import POR_CUADRO, caracteristicas, nombres_caracteristicas

RAIZ = Path(__file__).resolve().parent.parent  # carpeta principal del proyecto
MODELO = RAIZ / "modelos" / "modelo_lsc70w.joblib"
DATOS = RAIZ / "datos" / "lsc70w_puntos.npz"
RESULTADOS = RAIZ / "resultados"
NOMBRE = {"DIAS": "DÍAS", "ANNOS": "AÑOS"}
AZUL, GRIS, TINTA = "#2a6fdb", "#b8bec9", "#2b2f36"

# Grupos de números dentro de cada cuadro (mismo orden que caracteristicas_sena)
GRUPOS = [("Cuerpo (hombros, codos, muñecas)", 14), ("Mano izq. – posición", 42),
          ("Mano der. – posición", 42), ("Mano izq. – forma de los dedos", 42),
          ("Mano der. – forma de los dedos", 42), ("¿Se ve cada mano?", 2)]
assert sum(n for _, n in GRUPOS) == POR_CUADRO


def mostrar(p):
    return NOMBRE.get(p, p)


def importancia_por_grupo(importancias, T):
    """Suma la importancia por parte del cuerpo y por cuadro. Devuelve (dict, arreglo T)."""
    m = importancias.reshape(T, POR_CUADRO)
    por_grupo, ini = {}, 0
    for nombre, n in GRUPOS:
        por_grupo[nombre] = float(m[:, ini:ini + n].sum())
        ini += n
    return por_grupo, m.sum(axis=1)


def votos_arboles(bosque, x):
    """Qué palabra elige cada árbol para una sola seña x (1, F). Devuelve Counter."""
    return Counter(bosque.classes_[int(a.predict(x)[0])] for a in bosque.estimators_)


def barras(ax, etiquetas, valores, resaltar=None, formato="{:.0f} %"):
    """Barras horizontales delgadas, una sola tinta, con el valor escrito al lado."""
    y = np.arange(len(etiquetas))[::-1]
    colores = [AZUL if (resaltar is None or i == resaltar) else GRIS for i in range(len(etiquetas))]
    ax.barh(y, valores, height=0.6, color=colores)
    ax.set_yticks(y, etiquetas)
    for yi, v in zip(y, valores):
        ax.text(v, yi, "  " + formato.format(v), va="center", color=TINTA, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=TINTA)
    ax.set_xlim(0, max(valores) * 1.25 if len(valores) else 1)


def pregunta_legible(nombre, umbral):
    """'c1 mano_der pos medio_punta x' -> 'Cuadro 1 · mano der. (posición)\\npunta del medio: x ≤ -0.71'"""
    partes = nombre.split()
    cuadro = partes[0][1:]
    if partes[1].startswith("mano"):
        mano = "mano izq." if partes[1] == "mano_izq" else "mano der."
        tipo = "posición" if partes[2] == "pos" else "forma"
        punto, eje = partes[3].replace("_", " "), partes[4]
        return f"Cuadro {cuadro} · {mano} ({tipo})\n{punto}: {eje} ≤ {umbral:.2f}"
    if partes[1].startswith("¿"):
        return f"Cuadro {cuadro}\n{' '.join(partes[1:])}"
    return f"Cuadro {cuadro} · cuerpo\n{partes[1].replace('_', ' ')}: {partes[2]} ≤ {umbral:.2f}"


def dibujar_arbol(ax, arbol, nombres, clases, max_prof=3):
    """Dibuja las primeras max_prof preguntas de un árbol: caja = pregunta + palabra más
    común entre las señas que llegan ahí. Recorrido en profundidad, O(2^max_prof)."""
    t = arbol.tree_
    total = t.weighted_n_node_samples[0]

    def caja(nodo, prof, x, ancho):
        v = t.value[nodo][0]
        palabra, frac = mostrar(clases[int(np.argmax(v))]), v.max() / v.sum()
        pct = 100 * t.weighted_n_node_samples[nodo] / total
        pct_txt = "menos de 1" if pct < 1 else f"{pct:.0f}"
        hoja = t.children_left[nodo] == -1
        y = -prof
        if hoja or prof == max_prof:
            texto = (f"→ {palabra}" if hoja else f"… sigue preguntando\n(va ganando {palabra})") + f"\n{pct_txt} % de las señas"
            color = "#dbe7fb" if hoja else "#eef0f3"
        else:
            texto = (pregunta_legible(nombres[t.feature[nodo]], t.threshold[nodo]) +
                     f"\n{pct_txt} % de las señas · más común: {palabra} ({100 * frac:.0f} %)")
            color = "white"
        ax.text(x, y, texto, ha="center", va="center", fontsize=8.5, color=TINTA,
                bbox=dict(boxstyle="round,pad=0.4", fc=color, ec=GRIS))
        if hoja or prof == max_prof:
            return
        for hijo, dx, rotulo in ((t.children_left[nodo], -ancho / 2, "sí"), (t.children_right[nodo], ancho / 2, "no")):
            ax.annotate("", xy=(x + dx, y - 0.72), xytext=(x, y - 0.28),
                        arrowprops=dict(arrowstyle="->", color=GRIS))
            ax.text(x + dx / 2, y - 0.5, rotulo, ha="center", fontsize=9, color=AZUL)
            caja(hijo, prof + 1, x + dx, ancho / 2)

    caja(0, 0, 0.5, 0.5)
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-max_prof - 0.5, 0.5); ax.axis("off")


def main(pid="Per65", palabra="HOLA"):
    if not MODELO.exists() or not DATOS.exists():
        sys.exit("Falta el modelo o los datos. Ejecuta primero flujo/preparar_datos.py y flujo/entrenar.py")
    info = joblib.load(MODELO)
    bosque = info["modelo"]
    if not hasattr(bosque, "estimators_"):
        sys.exit(f"El modelo guardado es '{info['nombre']}', no un bosque aleatorio.")
    T = bosque.n_features_in_ // POR_CUADRO
    nombres = nombres_caracteristicas(T)
    RESULTADOS.mkdir(exist_ok=True)
    texto = ["# Cómo decide el bosque aleatorio\n"]

    # ---- 1. Tamaño del bosque ----
    prof = [a.get_depth() for a in bosque.estimators_]
    hojas = [a.get_n_leaves() for a in bosque.estimators_]
    texto += [f"- Árboles: **{len(bosque.estimators_)}**",
              f"- Preguntas seguidas por árbol (profundidad): promedio {np.mean(prof):.1f}, máximo {max(prof)}",
              f"- Respuestas finales por árbol (hojas): promedio {np.mean(hojas):.0f}",
              f"- Números que mira cada seña: {bosque.n_features_in_} ({T} cuadros × {POR_CUADRO})\n"]

    # ---- 2. Un árbol de ejemplo (solo las primeras 3 preguntas) ----
    fig, ax = plt.subplots(figsize=(20, 8))
    dibujar_arbol(ax, bosque.estimators_[0], nombres, bosque.classes_, max_prof=3)
    ax.set_title(f"Árbol 1 de {len(bosque.estimators_)}: sus primeras 3 preguntas "
                 f"(el árbol completo hace unas {prof[0]} seguidas)\n"
                 "x = izquierda/derecha, y = arriba/abajo (más negativo = más arriba). "
                 "Posición: respecto al centro de los hombros · Forma: respecto a la muñeca",
                 fontsize=12, color=TINTA)
    fig.tight_layout(); fig.savefig(RESULTADOS / "arbol_ejemplo.png", dpi=110); plt.close(fig)

    # ---- 3. Importancia: qué partes y qué cuadros usa más ----
    imp = bosque.feature_importances_
    por_grupo, por_cuadro = importancia_por_grupo(imp, T)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [1.6, 1]})
    g_nom, g_val = list(por_grupo), [100 * v for v in por_grupo.values()]
    barras(a1, g_nom, g_val, resaltar=int(np.argmax(g_val)))
    a1.set_title("¿Qué parte del cuerpo usa más el bosque?", color=TINTA, loc="left")
    a1.set_xlabel("% de la importancia total")
    barras(a2, [f"Cuadro {t + 1}" for t in range(T)], 100 * por_cuadro, resaltar=int(np.argmax(por_cuadro)))
    a2.set_title("¿Qué momento de la seña?", color=TINTA, loc="left")
    a2.set_xlabel("% de la importancia total")
    fig.tight_layout(); fig.savefig(RESULTADOS / "importancia.png", dpi=120); plt.close(fig)

    texto += ["## Qué información usa más\n",
              "La importancia mide cuánto ayuda cada número a separar las palabras, sumado en todos los árboles.\n",
              "| Parte | Importancia |", "|---|---|"]
    texto += [f"| {k} | {100 * v:.1f} % |" for k, v in sorted(por_grupo.items(), key=lambda kv: -kv[1])]
    texto += ["", "| Cuadro | Importancia |", "|---|---|"]
    texto += [f"| {t + 1} | {100 * v:.1f} % |" for t, v in enumerate(por_cuadro)]
    texto += ["", "Los 10 números más usados:\n"]
    texto += [f"{i}. `{nombres[j]}` ({100 * imp[j]:.2f} %)" for i, j in enumerate(np.argsort(imp)[::-1][:10], 1)]

    # ---- 4. Votos de los árboles para una seña ----
    d = np.load(DATOS)
    sel = np.where((d["persona"] == pid) & (d["y"] == palabra))[0]
    if len(sel) == 0:
        sys.exit(f"No encontré la seña {palabra} de {pid}")
    x = caracteristicas(d["X"][sel[0]])
    votos = votos_arboles(bosque, x)
    orden = [w for w, _ in votos.most_common()]
    n_arb = len(bosque.estimators_)
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(orden) + 1.4))
    barras(ax, [mostrar(w) for w in orden], [votos[w] for w in orden], resaltar=0, formato="{:.0f}")
    vista = "no vista" if pid in info["personas_prueba"] else "usada para entrenar"
    ax.set_title(f"Seña real: {mostrar(palabra)} de {pid} (persona {vista})\n"
                 f"Votos de los {n_arb} árboles → gana {mostrar(orden[0])}", color=TINTA, loc="left")
    ax.set_xlabel("Número de árboles")
    fig.tight_layout(); fig.savefig(RESULTADOS / "votos.png", dpi=120); plt.close(fig)

    texto += ["", f"## Votación para {mostrar(palabra)} de {pid} (persona {vista})\n",
              "| Palabra | Árboles que la eligen |", "|---|---|"]
    texto += [f"| {mostrar(w)} | {votos[w]} de {n_arb} |" for w in orden]
    texto += ["", "![Árbol de ejemplo](arbol_ejemplo.png)", "", "![Importancia](importancia.png)",
              "", "![Votos](votos.png)"]
    (RESULTADOS / "bosque.md").write_text("\n".join(texto) + "\n", encoding="utf-8")
    print("\n".join(texto[:6]))
    print(f"Votos para {mostrar(palabra)} de {pid}: " +
          ", ".join(f"{mostrar(w)} {votos[w]}" for w in orden))
    print("Guardado: resultados/arbol_ejemplo.png, importancia.png, votos.png, bosque.md")


if __name__ == "__main__":
    main(*sys.argv[1:3])
