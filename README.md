# Reconocimiento de Lengua de Señas Colombiana (LSC) – Prueba de concepto

Proyecto Dirigido – Pontificia Universidad Javeriana Cali.

**Alcances y limitaciones del aprendizaje automático para el reconocimiento de Lengua de Señas Colombiana (LSC) a texto en español.**

Este repositorio reconoce **10 palabras en LSC** (YO, DÍAS, HOLA, AÑOS, LICOR, BUENAS, GUSTAR, NOCHES, NOMBRE, TARDES) a partir de imágenes del dataset [LSC70](https://doi.org/10.17632/9ssyn8tff5.2). Es una **prueba de concepto exploratoria**, no un producto terminado.

## Resultado principal

| | Acierto |
|---|---|
| Adivinar al azar | 10 % |
| **Modelo final con 10 personas que nunca vio** | **96 %** (96 de 100 señas) |
| Validación cruzada por persona (60 personas, 5 grupos) | 93.5 % ± 3.1 |

![Matriz de confusión](resultados/matriz_confusion.png)

Los pocos errores se concentran en **TARDES**: DÍAS, HOLA y NOCHES se confundieron con ella. "Buenos días", "buenas tardes" y "buenas noches" son señas parecidas. Detalle completo en [`resultados/resultados.md`](resultados/resultados.md).

## Cómo funciona

```
Imágenes de una seña (6 cuadros)
   │  MediaPipe Holistic
   ▼
553 puntos por cuadro (cara, cuerpo y manos)
   │  caracteristicas.py: centrar en los hombros, escalar por el ancho de hombros,
   │  forma de cada mano respecto a su muñeca (la cara no se usa: viene pixelada)
   ▼
1104 números por seña
   │  Bosque aleatorio (scikit-learn)
   ▼
Palabra reconocida + confianza
```

**Evaluación honesta:** el modelo siempre se prueba con **personas que no vio durante el entrenamiento**, para medir si generaliza a gente nueva y no solo memoriza a quienes ya conoce. Se apartaron 10 personas (Per61–Per70) que no se usaron ni para elegir el modelo ni para entrenarlo.

## Instalación (Windows, PowerShell)

```powershell
git clone https://github.com/Bayonati/LSC-traductor-prototipo.git
cd LSC-traductor-prototipo
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install mediapipe opencv-python numpy scikit-learn joblib matplotlib
New-Item -ItemType Directory -Force modelos
Invoke-WebRequest 'https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task' -OutFile modelos\holistic_landmarker.task
```

**Datos:** descarga `LSC70.zip` (944 MB) desde [Mendeley Data](https://doi.org/10.17632/9ssyn8tff5.2) y descomprímelo en `datos/`, de modo que exista `datos/LSC70/LSC70W/`.

## Uso

```powershell
# 1. Extraer los puntos de las 700 señas (~10 min; si se corta, retoma donde iba)
.\.venv\Scripts\python.exe preparar_datos.py

# 2. Entrenar, comparar modelos y guardar resultados (~30 s)
.\.venv\Scripts\python.exe entrenar.py

# 3. Probar con una persona que el modelo nunca vio
.\.venv\Scripts\python.exe predecir.py --persona Per65

# 4. Probar una sola seña
.\.venv\Scripts\python.exe predecir.py datos\LSC70\LSC70W\Per65\HOLA

# Pruebas automáticas
.\.venv\Scripts\python.exe test_extraer_puntos.py
.\.venv\Scripts\python.exe test_caracteristicas.py
.\.venv\Scripts\python.exe test_predecir.py
```

## Archivos

| Archivo | Qué hace |
|---|---|
| `extraer_puntos.py` | Extrae 553 puntos clave por cuadro con MediaPipe Holistic |
| `preparar_datos.py` | Procesa las 700 señas de LSC70W y las guarda en `datos/lsc70w_puntos.npz` |
| `caracteristicas.py` | Normaliza los puntos y los convierte en un vector por seña |
| `entrenar.py` | Compara modelos con validación por persona, entrena el final y guarda resultados |
| `predecir.py` | Reconoce una seña o las 10 palabras de una persona |
| `analisis_extra.py` | Revisa fuga de datos y qué información usa el modelo |
| `test_*.py` | Pruebas con `assert` (casos borde: vacío, NaN, duplicados, valores negativos) |
| `resultados/` | Tablas y matriz de confusión |
| `docs/` | Marco teórico con estado del arte y plan de trabajo (PDF) |

## Alcances

- **Generaliza a personas nuevas:** 96 % con 10 personas no vistas. En 3 de los 4 errores la palabra correcta quedó en segundo lugar: con las dos primeras opciones, el acierto sube a 99 %.
- **El movimiento importa:** usar los 6 cuadros da 94.1 %; usar solo el primer cuadro baja a 86.4 % ([`resultados/analisis_extra.md`](resultados/analisis_extra.md)).
- **Las manos llevan casi toda la información:** solo manos 93.9 %; solo cuerpo (hombros, codos, muñecas) 86.7 %.
- **Sin fuga de datos:** se verificó que no hay señas repetidas entre personas.
- **Modelo liviano:** entrena en segundos y corre en CPU, sin GPU.

## Limitaciones

1. **Solo 10 palabras aisladas.** No reconoce oraciones ni la gramática propia de la LSC.
2. **Sin expresiones faciales.** LSC70 publica las caras pixeladas (la cara se detecta en solo 9 % de los cuadros), y en LSC las cejas y la boca marcan preguntas y negaciones.
3. **Depende de que MediaPipe vea las manos.** La persona con peor resultado (Per61, 7 de 10) tenía las manos detectadas en solo 47–65 % de los cuadros, contra 86–90 % en promedio (manga larga cubriendo la mano, tapabocas). En una imagen con brazos cruzados, MediaPipe no encontró ninguna mano.
4. **Pocos cuadros por seña.** Cada seña tiene solo 6 imágenes, poca información del movimiento.
5. **Un solo tipo de grabación.** LSC70 se grabó con celular, de frente a la cámara; no se probó con cámara web, otros ángulos ni otro tipo de video.
6. **Señas parecidas se confunden.** DÍAS, HOLA y NOCHES con TARDES.

## Trabajo futuro

- Evaluar modelos multimodales generales (Gemini, Qwen-VL) sobre las mismas señas.
- Modelos de secuencia (LSTM, CNN 1D + Transformer) y transferencia desde datos de lengua de señas americana.
- Más datos: LSC50 y CoL-SLTD (oraciones con traducción al español).
- Demo en vivo con cámara web.

## Datos y créditos

- **LSC70:** Muñoz Galindez, J. A., Villota Coral, L. V., & Vargas-Canas, R. (2024). *Speak in Colombian Sign Language: A Dynamic LSC70 Database* (v2). Universidad del Cauca. Mendeley Data. https://doi.org/10.17632/9ssyn8tff5.2 – Licencia CC BY 4.0.
- **MediaPipe** (Google) para la extracción de puntos clave.
