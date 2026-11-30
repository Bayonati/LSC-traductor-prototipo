# Resultados – LSC70W (10 palabras)

- Señas: 700 (70 personas × 10 palabras, 6 cuadros cada una)
- Características por seña: 1104
- Validación cruzada agrupada por persona (5 grupos) con 60 personas
- Prueba final con 10 personas nunca vistas: Per61, Per62, Per63, Per64, Per65, Per66, Per67, Per68, Per69, Per70

## Comparación de modelos (validación cruzada por persona)

| Modelo | Acierto promedio | Desviación | Tiempo |
|---|---|---|---|
| Azar (siempre la misma palabra) | 10.0 % | ± 0.0 | 0 s |
| k vecinos más cercanos (k=5) | 86.0 % | ± 2.1 | 0 s |
| Regresión logística | 91.3 % | ± 2.0 | 7 s |
| Bosque aleatorio (300 árboles) | 93.5 % | ± 3.1 | 6 s |

## Modelo final: Bosque aleatorio (300 árboles)

**Acierto con personas nunca vistas: 96.0 %** (96 de 100 señas)

| Palabra | Acierto |
|---|---|
| AÑOS | 100 % |
| BUENAS | 100 % |
| GUSTAR | 100 % |
| NOMBRE | 100 % |
| TARDES | 100 % |
| YO | 100 % |
| DÍAS | 90 % |
| HOLA | 90 % |
| LICOR | 90 % |
| NOCHES | 90 % |

![Matriz de confusión](matriz_confusion.png)
