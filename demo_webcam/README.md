# Demo en vivo con cámara web

Reconoce una de las 10 palabras de LSC70W (YO, DÍAS, HOLA, AÑOS, LICOR, BUENAS, GUSTAR, NOCHES, NOMBRE, TARDES) haciendo la seña frente a la cámara.

Usa el mismo modelo y el mismo flujo de `flujo/`. Antes hay que haber corrido `flujo/preparar_datos.py` y `flujo/entrenar.py`.

## Cómo usarla

Desde la carpeta principal del proyecto, en PowerShell:

```powershell
.\.venv\Scripts\python.exe demo_webcam\demo_webcam.py
```

| Tecla | Qué hace |
|---|---|
| `ESPACIO` | Cuenta 3, 2, 1 y graba 2.5 segundos. Haz la seña completa en ese tiempo |
| `E` | Invierte la imagen (espejo) antes de reconocer. Pruébalo si falla mucho |
| `Q` o `ESC` | Salir |

Después de grabar, la pantalla muestra:
- la palabra reconocida y su confianza;
- las otras 2 opciones más probables;
- en cuántos de los 6 cuadros MediaPipe vio cada mano;
- abajo, los 6 cuadros usados, con los puntos que encontró MediaPipe: blanco para el cuerpo, verde para la mano izquierda y naranja para la derecha.

**Otras opciones:**

```powershell
# Otra cámara (si tienes más de una)
.\.venv\Scripts\python.exe demo_webcam\demo_webcam.py --camara 1

# Más tiempo para hacer la seña
.\.venv\Scripts\python.exe demo_webcam\demo_webcam.py --segundos 3.5

# Sin cámara: un video grabado con el celular
.\.venv\Scripts\python.exe demo_webcam\demo_webcam.py --video mi_sena.mp4
```

## Cómo funciona

1. Se graban unos 2.5 s de video, que son entre 40 y 75 cuadros según la cámara.
2. Se escogen **6 cuadros repartidos de forma pareja**, porque LSC70 tiene 6 cuadros por seña y el modelo aprendió así.
3. MediaPipe → características → bosque aleatorio: exactamente lo mismo que en `flujo/predecir.py`.

**Sobre el espejo:**
- En pantalla la imagen se ve como un espejo, porque es más natural.
- Al modelo se le pasa la imagen **sin espejo**, porque así están las fotos de LSC70: se revisó que el hombro izquierdo de las personas aparece al lado derecho de la imagen.

## Consejos para que funcione mejor

- Ponte **de frente**, con **la cintura para arriba** en la imagen, como en LSC70.
- Buena luz y **fondo liso**.
- Usa **manga corta** o deja las manos descubiertas. Con manga larga MediaPipe pierde las manos; por eso la persona Per61 sacó 7 de 10.
- Empieza la seña apenas termine la cuenta regresiva y termínala antes de que se acabe el tiempo.

## Si dice "No pude abrir la cámara"

1. **¿Tu computador tiene cámara?** Algunos portátiles no traen. En ese caso graba la seña con el celular y usa `--video`.
2. **¿Funciona en la app Cámara de Windows?** Ábrela con `start microsoft.windows.camera:`. Si ahí no se ve imagen, el problema no es la demo.
3. **Permiso de Windows para Python.** Si instalaste Python desde la Microsoft Store, Windows le da permisos propios. Abre `start ms-settings:privacy-webcam` y activa **Python** en la lista de apps.
4. **Cierra la app Cámara** (y Zoom, Teams, etc.) antes de correr la demo: dos programas no pueden usar la cámara a la vez.
5. **Cámaras virtuales** (por ejemplo, usar el celular como cámara con ASUS GlideX): Windows las ve, pero a veces OpenCV las abre y no recibe imágenes. Usa `--video` con un video del celular.

## Limitaciones (esperables)

El modelo aprendió con **fotos de celular de 70 personas**. Con tu cámara, tu luz y tu ropa **puede fallar más** que con el dataset (96 %). Esto no se pudo medir de forma automática: requiere probar con personas reales y es parte de lo que el proyecto busca estudiar.

Lo que sí se probó de forma automática (`pruebas/test_demo_webcam.py`):
- Se armó un "video" con las fotos de **Per65**, una persona que el modelo no vio, repitiendo cada foto como si fuera una cámara a 30 cuadros por segundo.
- La demo reconoce **10 de 10**.
