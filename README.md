# Reconocimiento de Lengua de Señas Colombiana (LSC) – Prueba de concepto

Proyecto Dirigido – Pontificia Universidad Javeriana Cali.

**Alcances y limitaciones del aprendizaje automático para el reconocimiento de Lengua de Señas Colombiana (LSC) a texto en español.**

Este repositorio reconoce **10 palabras en LSC** (YO, DÍAS, HOLA, AÑOS, LICOR, BUENAS, GUSTAR, NOCHES, NOMBRE, TARDES) a partir de imágenes del dataset [LSC70](https://doi.org/10.17632/9ssyn8tff5.2). Es una **prueba de concepto exploratoria**, no un producto terminado.

## Video explicativo
https://drive.google.com/file/d/1MbGX9DnQzfsRkKh7idxJmEwaZX6vzVUa/view?usp=sharing

**Video (pitch):** _próximamente — aquí va el enlace al video_

<!-- Para poner el video: reemplaza la línea de arriba por
**Video (pitch):** [Ver en YouTube](https://youtu.be/TU_ENLACE) -->

## Resultado principal

| | Acierto |
|---|---|
| Adivinar al azar | 10 % |
| **Modelo final con 10 personas que nunca vio** | **96 %** (96 de 100 señas) |
| Validación cruzada por persona (60 personas, 5 grupos) | 93.5 % ± 3.1 |

![Matriz de confusión](resultados/matriz_confusion.png)

Los pocos errores se concentran en **TARDES**: DÍAS, HOLA y NOCHES se confundieron con ella. "Buenos días", "buenas tardes" y "buenas noches" son señas parecidas. Detalle completo en [`resultados/resultados.md`](resultados/resultados.md).

## Comparación con trabajos en Colombia

Los autores de LSC70 ([Muñoz-Galindez y Vargas-Cañas, 2023](https://doi.org/10.19053/20278306.v13.n2.2023.16840)) evaluaron sus modelos con **las mismas 10 palabras y el mismo tipo de evaluación**: 10 personas de prueba distintas a las de entrenamiento. Sus modelos miran directamente los píxeles de la imagen y se entrenaron con GPU.

| Trabajo | Método | Acierto con personas no vistas |
|---|---|---|
| Muñoz-Galindez y Vargas-Cañas (2023) | VGG16 sobre imágenes sueltas | 66.5 % |
| Muñoz-Galindez y Vargas-Cañas (2023) | VGG16 + LSTM sobre la secuencia de 6 cuadros | 76.0 % |
| **Este proyecto** | **MediaPipe + bosque aleatorio** (CPU, entrena en segundos) | **96.0 %** |

**Con el mismo dataset se llegó a una precisión mayor, con un modelo mucho más liviano.** La explicación más probable: MediaPipe ya convierte la imagen en posiciones de manos y brazos, así que el fondo, la ropa y la luz dejan de importar. Una red que mira píxeles tiene que aprender eso sola, con solo 50 a 60 personas.

*La comparación es orientativa:* ese trabajo no publica cuáles fueron sus 10 personas de prueba, así que probablemente no son las mismas que aquí (Per61–Per70). Otros trabajos colombianos, como [Rivera-Vásquez y González-Serrano, 2025](https://doi.org/10.19053/01211129.v34.n71.2025.18059) (MediaPipe + LSTM, 82 % en 28 palabras), usan otras señas y otra forma de evaluar, así que sus cifras no se comparan directamente.

## Organización del repositorio

```
flujo/                  El ciclo de trabajo, en orden (ver "Uso")
  extraer_puntos.py       Paso 0 (herramienta): foto -> 553 puntos con MediaPipe
  preparar_datos.py       Paso 1: procesa las 700 señas y guarda los puntos
  caracteristicas.py      (lo usan los demás): puntos -> 1104 números por seña
  entrenar.py             Paso 2: compara modelos, entrena el final, guarda resultados
  predecir.py             Paso 3: reconoce señas con el modelo entrenado
  analisis_extra.py       Paso 4: revisa fuga de datos y qué información importa
  ver_bosque.py           Paso 5: muestra por dentro cómo decide el bosque aleatorio
pruebas/                Pruebas automáticas (assert), separadas del flujo
demo_webcam/            Demo con video del celular o cámara web en vivo (experimental)
exploracion_asl_kaggle/ Estudio exploratorio a bajo nivel con lengua de señas americana
resultados/             Tablas y gráficas que generan los pasos 2, 4 y 5
docs/                   Marco teórico con estado del arte y plan de trabajo (PDF)
datos/, modelos/        Se crean al instalar (no se suben a GitHub por su tamaño)
```

## Cómo funciona

```
Imágenes de una seña (6 cuadros)
   │  MediaPipe Holistic                       (flujo/extraer_puntos.py)
   ▼
553 puntos por cuadro (cara, cuerpo y manos)   (flujo/preparar_datos.py los guarda)
   │  centrar en los hombros, escalar por el ancho de hombros,
   │  forma de cada mano respecto a su muñeca (la cara no se usa: viene pixelada)
   ▼
1104 números por seña                          (flujo/caracteristicas.py)
   │  Bosque aleatorio (scikit-learn)          (flujo/entrenar.py)
   ▼
Palabra reconocida + confianza                 (flujo/predecir.py)
```

**Paso 1 en detalle (`preparar_datos.py`).** Recorre las 70 carpetas de personas y, dentro de cada una, las 10 carpetas de palabras.
- A cada seña (6 fotos) le aplica MediaPipe y obtiene un arreglo de 6 × 553 × 3 números: cuadros × puntos × (x, y, z).
- Los puntos que no se ven quedan como `NaN` (vacío).
- Al terminar cada persona guarda `datos/cache/PerXX.npz`. Si el proceso se corta, al volver a correrlo salta las personas ya hechas.
- Al final junta todo en `datos/lsc70w_puntos.npz`, con tres arreglos: `X` (700 × 6 × 553 × 3), `y` (la palabra de cada seña) y `persona` (quién la hizo, para evaluar con personas no vistas).
- Se corre **una sola vez** (~10 min). Los pasos siguientes leen ese archivo y tardan segundos.

**Evaluación honesta:** el modelo siempre se prueba con **personas que no vio durante el entrenamiento**. Así se mide si generaliza a gente nueva y no solo memoriza a quienes ya conoce. Se apartaron 10 personas (Per61–Per70) que no se usaron ni para elegir el modelo ni para entrenarlo.

## El bosque aleatorio por dentro

Un bosque aleatorio son **300 árboles de decisión**. Cada árbol hace unas 15 preguntas seguidas de sí o no sobre los números de la seña y termina en una palabra. Cada árbol se entrena con una muestra distinta de señas, así que se equivocan distinto, y al final **votan**. `flujo/ver_bosque.py` genera estas gráficas (detalle en [`resultados/bosque.md`](resultados/bosque.md)):

**Las primeras 3 preguntas de uno de los 300 árboles:**

![Árbol de ejemplo](resultados/arbol_ejemplo.png)

**Qué información usa más:** la mano derecha (posición y forma de los dedos) y el **primer y último cuadro**, es decir, cómo empieza y cómo termina la seña.

![Importancia](resultados/importancia.png)

**Cómo votan los 300 árboles** para la seña HOLA de una persona que el modelo nunca vio:

![Votos](resultados/votos.png)

## Instalación (Windows, PowerShell)

```powershell
git clone https://github.com/Bayonati/LSC-traductor-prototipo.git
cd LSC-traductor-prototipo
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install mediapipe opencv-python numpy scikit-learn joblib matplotlib pillow
New-Item -ItemType Directory -Force modelos
Invoke-WebRequest 'https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task' -OutFile modelos\holistic_landmarker.task
```

**Datos:** descarga `LSC70.zip` (944 MB) desde [Mendeley Data](https://doi.org/10.17632/9ssyn8tff5.2) y descomprímelo en `datos/`, de modo que exista `datos/LSC70/LSC70W/`.

## Uso

Todos los comandos se corren **desde la carpeta principal** del proyecto.

```powershell
# 1. Extraer los puntos de las 700 señas (~10 min, una sola vez; si se corta, retoma)
.\.venv\Scripts\python.exe flujo\preparar_datos.py

# 2. Entrenar, comparar modelos y guardar resultados (~30 s)
.\.venv\Scripts\python.exe flujo\entrenar.py

# 3. Probar con una persona que el modelo nunca vio, o con una sola seña
.\.venv\Scripts\python.exe flujo\predecir.py --persona Per65
.\.venv\Scripts\python.exe flujo\predecir.py datos\LSC70\LSC70W\Per65\HOLA

# 4. Análisis extra: fuga de datos y qué información importa (~1 min)
.\.venv\Scripts\python.exe flujo\analisis_extra.py

# 5. Ver el bosque aleatorio por dentro
.\.venv\Scripts\python.exe flujo\ver_bosque.py

# Pruebas automáticas (todas de una vez)
.\.venv\Scripts\python.exe pruebas\correr_todas.py

# Demo con cámara web (ver demo_webcam/README.md)
.\.venv\Scripts\python.exe demo_webcam\demo_webcam.py
```

## Pruebas

En `pruebas/` hay un archivo por cada parte del código. Cada `assert` revisa un caso y tiene un comentario que dice qué revisa: entrada vacía, una sola seña, duplicados, valores negativos, puntos no detectados (NaN), carpeta sin imágenes. `test_demo_webcam.py` simula la cámara con un video armado con las fotos de Per65, y la demo acierta 10 de 10.

## Demo

**1. Con el dataset** (la del video): reconoce las 10 señas de una persona que el modelo nunca vio.

```powershell
.\.venv\Scripts\python.exe flujo\predecir.py --persona Per65
```

```
Persona Per65 (NO vista en el entrenamiento) – modelo: Bosque aleatorio (300 árboles)

  Seña real  Reconocida   Confianza  Resultado
  AÑOS       AÑOS               65 %  BIEN
  BUENAS     BUENAS             80 %  BIEN
  DÍAS       DÍAS               41 %  BIEN
  GUSTAR     GUSTAR             91 %  BIEN
  HOLA       HOLA               93 %  BIEN
  LICOR      LICOR              56 %  BIEN
  NOCHES     NOCHES             88 %  BIEN
  NOMBRE     NOMBRE             96 %  BIEN
  TARDES     TARDES             99 %  BIEN
  YO         YO                 98 %  BIEN

  Acertó 10 de 10 señas (100 %)
```

**2. Con tu propia seña** ([`demo_webcam/`](demo_webcam/README.md)):
- **Con un video grabado con el celular:** `demo_webcam\demo_webcam.py --video mi_sena.mp4`.
- **En vivo con la cámara web:** `demo_webcam\demo_webcam.py`. Presionas ESPACIO, haces la seña, el programa graba 2.5 s, escoge 6 cuadros y muestra la palabra reconocida y los puntos que vio MediaPipe.

<img src="demo_webcam/captura_demo.png" width="420" alt="Pantalla de la demo: palabra reconocida, confianza y los 6 cuadros con los puntos de MediaPipe">

La demo con video se probó armando un video con las fotos de Per65 (10 de 10). La cámara en vivo es **experimental**: el modelo aprendió con fotos de celular y su acierto con cámara web y personas reales aún no se ha medido.

## Exploración a bajo nivel con ASL

En [`exploracion_asl_kaggle/`](exploracion_asl_kaggle/README.md) hay un estudio aparte con **Sign Language MNIST** (alfabeto de lengua de señas americana, imágenes de 28×28). Trabaja directo con los píxeles:
- análisis exploratorio;
- preprocesamiento (Otsu, ROI);
- características hechas a mano (HOG, momentos de Hu);
- PCA, validación cruzada y pipelines.

Sirvió para entender el problema a bajo nivel y para ver por qué conviene usar puntos de MediaPipe y validar por persona.

## Alcances

- **Generaliza a personas nuevas:** 96 % con 10 personas no vistas. En 3 de los 4 errores la palabra correcta quedó en segundo lugar: con las dos primeras opciones, el acierto sube a 99 %.
- **El movimiento importa:** usar los 6 cuadros da 94.1 %; usar solo el primer cuadro baja a 86.4 % ([`resultados/analisis_extra.md`](resultados/analisis_extra.md)).
- **Las manos llevan casi toda la información:** solo manos 93.9 %; solo cuerpo (hombros, codos, muñecas) 86.7 %.
- **Sin fuga de datos:** se verificó que no hay señas repetidas entre personas.
- **Modelo liviano:** entrena en segundos y corre en CPU, sin GPU.

## Limitaciones

1. **Solo 10 palabras aisladas.** No reconoce oraciones ni la gramática propia de la LSC.
2. **Sin expresiones faciales.** LSC70 publica las caras pixeladas (la cara se detecta en solo 6 % de los cuadros), y en LSC las cejas y la boca marcan preguntas y negaciones.
3. **Depende de que MediaPipe vea las manos.** La persona con peor resultado (Per61, 7 de 10) tenía las manos detectadas en solo 47–65 % de los cuadros, contra 86–90 % en promedio (manga larga cubriendo la mano, tapabocas). En una imagen con brazos cruzados, MediaPipe no encontró ninguna mano.
4. **Pocos cuadros por seña.** Cada seña tiene solo 6 imágenes, poca información del movimiento.
5. **Un solo tipo de grabación.** LSC70 se grabó con celular, de frente a la cámara; no se probó con cámara web, otros ángulos ni otro tipo de video.
6. **Señas parecidas se confunden.** DÍAS, HOLA y NOCHES con TARDES.

## Trabajo futuro

- Evaluar modelos multimodales generales (Gemini, Qwen-VL) sobre las mismas señas.
- Modelos de secuencia (LSTM, CNN 1D + Transformer) y transferencia desde datos de lengua de señas americana.
- Más datos: LSC50 y CoL-SLTD (oraciones con traducción al español).
- Medir el acierto de la demo con cámara web con personas reales (hoy es experimental).
- Repetir la exploración a bajo nivel con el alfabeto de LSC (LSC70AN / LSC70ANH).

## Datos y créditos

- **LSC70:** Muñoz Galindez, J. A., Villota Coral, L. V., & Vargas-Canas, R. (2024). *Speak in Colombian Sign Language: A Dynamic LSC70 Database* (v2). Universidad del Cauca. Mendeley Data. https://doi.org/10.17632/9ssyn8tff5.2 – Licencia CC BY 4.0.
- **MediaPipe** (Google) para la extracción de puntos clave.
