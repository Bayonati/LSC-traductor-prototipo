"""Demo en vivo: reconoce una de las 10 palabras de LSC70W con la cámara web.

Cómo se usa (desde la carpeta principal del proyecto):
    .\\.venv\\Scripts\\python.exe demo_webcam\\demo_webcam.py
    Teclas:  ESPACIO = grabar una seña   E = invertir espejo para el modelo   Q o ESC = salir

    Sin cámara, con un video grabado (por ejemplo con el celular):
    .\\.venv\\Scripts\\python.exe demo_webcam\\demo_webcam.py --video mi_sena.mp4

Idea:
  1. Al presionar ESPACIO hay una cuenta regresiva (3, 2, 1) y luego se graban unos
     segundos (2.5 por defecto) de video.
  2. De todo lo grabado se escogen 6 cuadros repartidos de forma pareja, porque el
     modelo se entrenó con señas de 6 cuadros (LSC70).
  3. Esos 6 cuadros pasan por el mismo flujo que el entrenamiento: MediaPipe ->
     características -> bosque aleatorio. Se muestran las 3 palabras más probables y
     los 6 cuadros con los puntos que MediaPipe encontró (para ver si vio las manos).

Ojo: el modelo aprendió con fotos de celular de 70 personas. Con otra cámara, luz o
ropa puede fallar más; eso es justamente una de las limitaciones a estudiar.

Complejidad: O(C) para grabar C cuadros y O(6) llamadas a MediaPipe por seña.
"""

import argparse
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent  # carpeta principal del proyecto
sys.path.insert(0, str(RAIZ / "flujo"))

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from extraer_puntos import PARTES, leer_entrada
from predecir import cargar_modelo, mostrar, reconocer

INI_CUERPO = PARTES["cara"]
INI_IZQ = INI_CUERPO + PARTES["cuerpo"]
INI_DER = INI_IZQ + PARTES["mano_izq"]
CUERPO_ARRIBA = [0, 11, 12, 13, 14, 15, 16]  # nariz, hombros, codos, muñecas

VENTANA = "Demo LSC - camara web"
VERDE, NARANJA, BLANCO, NEGRO = (80, 175, 76), (0, 140, 255), (255, 255, 255), (30, 30, 30)


# ---------- dibujo ----------
def _fuente(tam):
    for nombre in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(nombre, tam)
        except OSError:
            continue
    return ImageFont.load_default()


def escribir(img, lineas, x, y, tam=28, color=BLANCO, fondo=NEGRO):
    """Escribe texto con tildes y Ñ (cv2.putText no las soporta) sobre un recuadro oscuro."""
    if isinstance(lineas, str):
        lineas = [lineas]
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    f = _fuente(tam)
    alto = int(tam * 1.3)
    ancho = max(d.textlength(s, font=f) for s in lineas)
    if fondo is not None:
        d.rectangle([x - 10, y - 6, x + ancho + 10, y + alto * len(lineas) + 4], fill=fondo[::-1])
    for i, s in enumerate(lineas):
        d.text((x, y + i * alto), s, font=f, fill=color[::-1])
    img[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def dibujar_puntos(cuadro, puntos):
    """Dibuja sobre un cuadro los puntos usados por el modelo: cuerpo (blanco) y manos."""
    h, w = cuadro.shape[:2]
    out = cuadro.copy()
    grupos = [(INI_CUERPO + np.array(CUERPO_ARRIBA), BLANCO, 5),
              (np.arange(INI_IZQ, INI_IZQ + 21), VERDE, 3),
              (np.arange(INI_DER, INI_DER + 21), NARANJA, 3)]
    for idx, color, r in grupos:
        for x, y, _ in puntos[idx]:
            if not np.isnan(x):
                cv2.circle(out, (int(x * w), int(y * h)), r, color, -1)
    return out


def tira_cuadros(usados, puntos, ancho_total):
    """Los 6 cuadros usados, en miniatura y con sus puntos, uno al lado del otro."""
    n = len(usados)
    w = ancho_total // n
    h = int(w * usados[0].shape[0] / usados[0].shape[1])
    mini = [cv2.resize(dibujar_puntos(c, p), (w, h)) for c, p in zip(usados, puntos)]
    tira = np.hstack(mini)
    sobra = ancho_total - tira.shape[1]  # ej. 640 / 6 no es exacto: se rellena para que encaje
    return np.pad(tira, ((0, 0), (0, sobra), (0, 0))) if sobra > 0 else tira


def manos_vistas(puntos):
    """En cuántos cuadros se vio cada mano: (izq, der)."""
    izq = int((~np.isnan(puntos[:, INI_IZQ, 0])).sum())
    der = int((~np.isnan(puntos[:, INI_DER, 0])).sum())
    return izq, der


def texto_resultado(top, puntos):
    (w1, p1), *resto = top
    izq, der = manos_vistas(puntos)
    n = len(puntos)
    lineas = [f"Palabra: {mostrar(w1)}  ({100 * p1:.0f} %)",
              "Otras: " + ", ".join(f"{mostrar(w)} ({100 * p:.0f} %)" for w, p in resto),
              f"Manos vistas por MediaPipe: izq {izq}/{n}, der {der}/{n}"]
    if min(izq, der) == 0 and max(izq, der) < n // 2:
        lineas.append("Casi no se vieron las manos: acércate o mejora la luz")
    return lineas


# ---------- lógica ----------
def reconocer_cuadros(info, cuadros, espejo=False):
    """Aplica el espejo si se pidió y reconoce. Devuelve (top3, puntos, cuadros usados)."""
    if espejo:
        cuadros = [cv2.flip(c, 1) for c in cuadros]
    return reconocer(info["modelo"], cuadros)


def modo_video(info, ruta, espejo, ventana=True):
    cuadros, _ = leer_entrada(ruta)
    if not cuadros:
        sys.exit(f"No pude leer cuadros de {ruta}")
    top, puntos, usados = reconocer_cuadros(info, cuadros, espejo)
    lineas = texto_resultado(top, puntos)
    print(f"\n{ruta}: {len(cuadros)} cuadros -> se usaron {len(usados)}")
    print("\n".join("  " + s for s in lineas))
    if ventana:
        tira = tira_cuadros(usados, puntos, 1200)
        panel = np.full((150, tira.shape[1], 3), 30, np.uint8)
        escribir(panel, lineas, 20, 15, tam=26)
        cv2.imshow(VENTANA, np.vstack([tira, panel]))
        print("\nPresiona cualquier tecla en la ventana para cerrar.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return top


def modo_camara(info, camara, segundos, espejo):
    cap = None
    # En Windows se prueban los dos sistemas de cámara (DirectShow y Media Foundation)
    for api in ((cv2.CAP_DSHOW, cv2.CAP_MSMF) if sys.platform == "win32" else (cv2.CAP_ANY,)):
        cap = cv2.VideoCapture(camara, api)
        if cap.isOpened() and cap.read()[0]:
            break
        cap.release()
    else:
        sys.exit(f"No pude abrir la cámara {camara}.\n"
                 "  - Revisa que la cámara funcione en la app 'Cámara' de Windows y ciérrala antes de correr esto.\n"
                 "  - Si tienes varias cámaras, prueba --camara 1.\n"
                 "  - Sin cámara: graba la seña con el celular y usa --video archivo.mp4")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    estado, t0, grabados, lineas, tira = "listo", 0.0, [], None, None
    print("Cámara lista. ESPACIO = grabar seña, E = espejo, Q = salir")
    while True:
        ok, cuadro = cap.read()
        if not ok:
            print("La cámara dejó de enviar imágenes.")
            break
        vista = cv2.flip(cuadro, 1)  # en pantalla se ve como un espejo (más natural)
        ahora = time.time()

        if estado == "cuenta":
            falta = 3 - int(ahora - t0)
            if falta <= 0:
                estado, t0, grabados = "grabando", ahora, []
            else:
                escribir(vista, f"Prepárate... {falta}", 20, 20, tam=40)
        if estado == "grabando":
            grabados.append(cuadro.copy())  # al modelo va el cuadro original, sin espejo
            cv2.circle(vista, (vista.shape[1] - 40, 40), 15, (0, 0, 255), -1)
            escribir(vista, f"Grabando: haz la seña ({segundos - (ahora - t0):.1f} s)", 20, 20, tam=32)
            if ahora - t0 >= segundos:
                escribir(vista, "Reconociendo...", 20, 80, tam=32)
                cv2.imshow(VENTANA, vista); cv2.waitKey(1)
                top, puntos, usados = reconocer_cuadros(info, grabados, espejo)
                lineas = texto_resultado(top, puntos)
                tira = tira_cuadros([cv2.flip(c, 1) for c in usados] if not espejo else usados,
                                    puntos if espejo else _espejar_puntos(puntos), vista.shape[1])
                print(f"\nGrabados {len(grabados)} cuadros ({len(grabados) / segundos:.0f} por segundo)")
                print("\n".join("  " + s for s in lineas))
                estado = "resultado"
        if estado == "listo":
            escribir(vista, ["ESPACIO: grabar una seña", f"E: espejo para el modelo ({'sí' if espejo else 'no'})",
                             "Q: salir"], 20, 20, tam=24)
        if estado == "resultado" and lineas:
            escribir(vista, lineas, 20, 20, tam=26)
            escribir(vista, "ESPACIO: otra seña   Q: salir", 20, vista.shape[0] - 45, tam=22)

        pantalla = vista if tira is None or estado != "resultado" else np.vstack([vista, tira])
        cv2.imshow(VENTANA, pantalla)
        tecla = cv2.waitKey(1) & 0xFF
        if tecla in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1:
            break
        if tecla == ord(" ") and estado in ("listo", "resultado"):
            estado, t0 = "cuenta", ahora
        if tecla in (ord("e"), ord("E")):
            espejo = not espejo
            print(f"Espejo para el modelo: {'sí' if espejo else 'no'}")
    cap.release()
    cv2.destroyAllWindows()


def _espejar_puntos(puntos):
    """Los puntos se calcularon sobre el cuadro original; para dibujarlos sobre la vista
    en espejo, x pasa a 1 - x."""
    p = puntos.copy()
    p[:, :, 0] = 1 - p[:, :, 0]
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(description="Demo de reconocimiento de LSC con cámara web")
    ap.add_argument("--camara", type=int, default=0, help="número de la cámara (0 = la principal)")
    ap.add_argument("--segundos", type=float, default=2.5, help="duración de la grabación de cada seña")
    ap.add_argument("--espejo", action="store_true", help="invertir la imagen antes de reconocer")
    ap.add_argument("--video", help="reconocer un video o carpeta de imágenes en vez de usar la cámara")
    ap.add_argument("--sin-ventana", action="store_true", help="con --video: solo imprimir el resultado")
    a = ap.parse_args(argv)
    info = cargar_modelo()
    if a.video:
        modo_video(info, a.video, a.espejo, ventana=not a.sin_ventana)
    else:
        modo_camara(info, a.camara, a.segundos, a.espejo)


if __name__ == "__main__":
    main()
