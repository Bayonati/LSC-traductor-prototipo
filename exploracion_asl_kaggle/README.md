# Exploración a bajo nivel: Sign Language MNIST (ASL)

Ejercicio exploratorio hecho aparte del flujo principal. Sirve para entender **cómo funciona el reconocimiento de señas a bajo nivel**: trabaja con los **píxeles** de la imagen y con características diseñadas a mano. El flujo principal, en cambio, usa los puntos que entrega MediaPipe.

- **Lengua:** lengua de señas americana (ASL), no LSC.
- **Dataset:** [Sign Language MNIST](https://www.kaggle.com/datasets/datamunge/sign-language-mnist) (Kaggle). Se descarga solo con `kagglehub`.
- **Qué contiene:** letras del alfabeto en fotos de **28×28 píxeles en escala de grises** (784 píxeles), recortadas a la mano. Son 24 letras: faltan J y Z porque necesitan movimiento.
- **Tamaño:** 27 455 imágenes de entrenamiento y 7 172 de prueba, con la división oficial del dataset.

## Archivos

| Archivo | Qué es |
|---|---|
| `sign_language_mnist.ipynb` | El notebook, con gráficas y resultados guardados (se abre en Colab o Jupyter) |
| `sign_language_mnist.py` | El mismo código en formato `.py`, exportado desde Colab, para leerlo sin abrir el notebook |

## Qué se hizo, paso a paso

1. **Análisis exploratorio.** Se revisó:
   - cuántas imágenes hay por letra y su distribución en porcentaje;
   - el tamaño de las imágenes y los canales;
   - ejemplos de cada letra;
   - histogramas de intensidad, brillo, contraste y bordes (Canny);
   - qué letras se parecen, usando la imagen promedio de cada una.
2. **Preprocesamiento de imágenes:**
   - normalización a [0, 1];
   - suavizado gaussiano;
   - umbral de Otsu para separar la mano del fondo;
   - recorte de la región de la mano (ROI) y nuevo redimensionado a 28×28.
3. **Extracción de características hechas a mano:**
   - proporción de píxeles claros;
   - área y perímetro de la mano;
   - momentos de Hu (forma);
   - proporción de bordes;
   - HOG (orientación de los bordes).

   Se armaron 3 versiones del dataset:

   | Versión | Números por imagen |
   |---|---|
   | Características | 1 307 |
   | Píxeles | 784 |
   | Híbrido (ambas) | 2 091 |
4. **Modelos.** El notebook trae perceptrón, Adaline, regresión logística, SVM (lineal, polinómico y RBF), KNN, árbol de decisión y bosque aleatorio. En la versión guardada solo está activa la **regresión logística**; los demás están comentados.
5. **PCA:** se necesitan **727 componentes** (de 2 091) para conservar el 95 % de la varianza.
6. **Validación cruzada y búsqueda de hiperparámetros**, con `StratifiedKFold` y `GridSearchCV`.
7. **Pipelines y evaluación final.** Están en el código, pero el notebook guardado **no tiene la salida** de estas dos secciones.

## Resultados guardados en el notebook

| | Acierto |
|---|---|
| Regresión logística, entrenamiento | 100 % |
| Regresión logística, **prueba oficial** | **79.8 %** |
| Regresión logística + PCA, prueba | 79.3 % |
| Validación cruzada de 5 grupos (al azar) dentro del entrenamiento | 99.96 % |

**Las letras más difíciles** fueron N, R, S y M. Todas son señas con la mano cerrada o los dedos juntos, que en 28×28 píxeles se ven casi iguales.

## Lo que se aprendió y cómo se conecta con el proyecto de LSC

- **La validación cruzada al azar puede engañar.** Dio 99.96 %, pero con el conjunto de prueba oficial el acierto fue 79.8 %.
  - Una explicación probable: dentro del entrenamiento hay imágenes muy parecidas entre sí (la misma mano o la misma foto con pequeñas variaciones). Al repartir al azar, quedan a la vez en entrenamiento y en validación, y el modelo "reconoce" en vez de generalizar. Esto no se verificó aquí.
  - **Por eso, en el proyecto de LSC la validación se hace agrupando por persona** (`GroupKFold`). Allí el modelo se prueba siempre con gente que no vio. Además se verificó que no hubiera señas repetidas entre personas.
- **Los píxeles dependen mucho de la imagen:** fondo, luz, tamaño de la mano. Eso motivó usar **MediaPipe** en el flujo principal: convierte la imagen en posiciones de dedos y brazos, que no cambian con el fondo ni la luz.
- **Las señas parecidas se confunden en las dos lenguas.** En ASL fueron M, N, R y S; en LSC70W, DÍAS, HOLA y NOCHES con TARDES.
- **Paso siguiente natural:** repetir este estudio con **LSC70ANH**, el alfabeto de LSC con imágenes de solo la mano (120×120). Tiene un formato muy parecido a este dataset.

## Cómo correrlo

Lo más fácil es en **Google Colab**:

1. Abre [colab.research.google.com](https://colab.research.google.com).
2. Ve a *Archivo → Subir notebook* y escoge `sign_language_mnist.ipynb`.
3. Ve a *Entorno de ejecución → Ejecutar todas*.

El dataset se descarga solo. Si Kaggle pide iniciar sesión, usa tu propia cuenta. **No subas tu `kaggle.json` al repositorio.**
