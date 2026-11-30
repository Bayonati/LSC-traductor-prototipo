"""Entrena y evalúa clasificadores para las 10 palabras de LSC70W.

Idea:
  - Se apartan 10 personas (Per61..Per70) como prueba final: el modelo nunca las ve.
  - Con las otras 60 se comparan modelos sencillos usando validación cruzada agrupada
    por persona (GroupKFold): en cada ronda se entrena con unas personas y se prueba con
    otras distintas, así se mide si el modelo generaliza a gente nueva.
  - El mejor modelo se entrena con las 60 personas, se mide en las 10 apartadas y se guarda.

Salidas:
  modelos/modelo_lsc70w.joblib     modelo final (no se sube a GitHub; se regenera)
  resultados/resultados.md         tabla de resultados
  resultados/matriz_confusion.png  qué palabras se confunden entre sí

Uso: python flujo/entrenar.py [archivo_npz]
"""

import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from caracteristicas import caracteristicas

RAIZ = Path(__file__).resolve().parent.parent  # carpeta principal del proyecto
DATOS = RAIZ / "datos" / "lsc70w_puntos.npz"
MODELO = RAIZ / "modelos" / "modelo_lsc70w.joblib"
RESULTADOS = RAIZ / "resultados"
PERSONAS_PRUEBA = [f"Per{i:02d}" for i in range(61, 71)]  # nunca se usan para entrenar

# Nombres legibles para mostrar (las carpetas no llevan tildes ni Ñ)
NOMBRE = {"DIAS": "DÍAS", "ANNOS": "AÑOS"}


def modelos():
    return {
        "Azar (siempre la misma palabra)": DummyClassifier(strategy="most_frequent"),
        "k vecinos más cercanos (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
        "Regresión logística": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1)),
        "Bosque aleatorio (300 árboles)": RandomForestClassifier(300, random_state=0, n_jobs=-1),
    }


def main(ruta):
    d = np.load(ruta)
    X, y, persona = caracteristicas(d["X"]), d["y"], d["persona"]
    prueba = np.isin(persona, PERSONAS_PRUEBA)
    if prueba.sum() == 0:  # archivo pequeño de prueba: apartar la última persona
        prueba = persona == sorted(set(persona))[-1]
    Xe, ye, ge = X[~prueba], y[~prueba], persona[~prueba]
    Xp, yp = X[prueba], y[prueba]
    n_grupos = min(5, len(set(ge)))
    if n_grupos < 2:
        sys.exit("Se necesitan al menos 2 personas de entrenamiento para validar por persona.")
    print(f"Señas: {len(y)} | entrenamiento: {len(ye)} ({len(set(ge))} personas) | "
          f"prueba final: {len(yp)} ({len(set(persona[prueba]))} personas) | "
          f"características por seña: {X.shape[1]}")

    # 1) Comparar modelos con validación cruzada por persona
    filas, mejor, mejor_acc = [], None, -1
    for nombre, m in modelos().items():
        t = time.time()
        pred = cross_val_predict(m, Xe, ye, groups=ge, cv=GroupKFold(n_grupos))
        # acierto por ronda, para dar promedio y desviación
        accs = [accuracy_score(ye[idx], pred[idx]) for _, idx in GroupKFold(n_grupos).split(Xe, ye, ge)]
        acc = np.mean(accs)
        filas.append((nombre, acc, np.std(accs), time.time() - t))
        print(f"  {nombre:34s} {100*acc:5.1f} % ± {100*np.std(accs):4.1f}  ({time.time()-t:.0f} s)")
        if acc > mejor_acc and not nombre.startswith("Azar"):
            mejor, mejor_acc = nombre, acc

    # 2) Modelo final: entrenar con las 60 personas y medir en las 10 apartadas
    final = modelos()[mejor].fit(Xe, ye)
    pred_p = final.predict(Xp)
    acc_p = accuracy_score(yp, pred_p)
    print(f"Mejor: {mejor} -> acierto con personas nunca vistas (prueba final): {100*acc_p:.1f} %")

    MODELO.parent.mkdir(exist_ok=True)
    joblib.dump({"modelo": final, "nombre": mejor, "personas_prueba": sorted(set(persona[prueba]))}, MODELO)

    # 3) Matriz de confusión y acierto por palabra (prueba final)
    RESULTADOS.mkdir(exist_ok=True)
    etiquetas = sorted(set(y))
    cm = confusion_matrix(yp, pred_p, labels=etiquetas)
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(cm, display_labels=[NOMBRE.get(e, e) for e in etiquetas]).plot(
        ax=ax, cmap="Blues", colorbar=False, xticks_rotation=45)
    ax.set_title(f"{mejor}\nPersonas no vistas: acierto {100*acc_p:.1f} %")
    ax.set_xlabel("Palabra predicha"); ax.set_ylabel("Palabra real")
    fig.tight_layout(); fig.savefig(RESULTADOS / "matriz_confusion.png", dpi=120); plt.close(fig)

    por_palabra = {e: cm[i, i] / cm[i].sum() for i, e in enumerate(etiquetas) if cm[i].sum()}
    with open(RESULTADOS / "resultados.md", "w", encoding="utf-8") as f:
        f.write("# Resultados – LSC70W (10 palabras)\n\n")
        f.write(f"- Señas: {len(y)} ({len(set(persona))} personas × 10 palabras, 6 cuadros cada una)\n")
        f.write(f"- Características por seña: {X.shape[1]}\n")
        f.write(f"- Validación cruzada agrupada por persona ({n_grupos} grupos) con {len(set(ge))} personas\n")
        f.write(f"- Prueba final con {len(set(persona[prueba]))} personas nunca vistas: "
                f"{', '.join(sorted(set(persona[prueba])))}\n\n")
        f.write("## Comparación de modelos (validación cruzada por persona)\n\n")
        f.write("| Modelo | Acierto promedio | Desviación | Tiempo |\n|---|---|---|---|\n")
        for nombre, a, s, t in filas:
            f.write(f"| {nombre} | {100*a:.1f} % | ± {100*s:.1f} | {t:.0f} s |\n")
        f.write(f"\n## Modelo final: {mejor}\n\n")
        f.write(f"**Acierto con personas nunca vistas: {100*acc_p:.1f} %** "
                f"({int((pred_p == yp).sum())} de {len(yp)} señas)\n\n")
        f.write("| Palabra | Acierto |\n|---|---|\n")
        for e, a in sorted(por_palabra.items(), key=lambda kv: -kv[1]):
            f.write(f"| {NOMBRE.get(e, e)} | {100*a:.0f} % |\n")
        f.write("\n![Matriz de confusión](matriz_confusion.png)\n")
    print("Guardado: resultados/resultados.md, resultados/matriz_confusion.png, modelos/modelo_lsc70w.joblib")
    return filas, acc_p


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DATOS)
