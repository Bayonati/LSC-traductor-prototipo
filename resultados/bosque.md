# Cómo decide el bosque aleatorio

- Árboles: **300**
- Preguntas seguidas por árbol (profundidad): promedio 14.4, máximo 18
- Respuestas finales por árbol (hojas): promedio 57
- Números que mira cada seña: 1104 (6 cuadros × 184)

## Qué información usa más

La importancia mide cuánto ayuda cada número a separar las palabras, sumado en todos los árboles.

| Parte | Importancia |
|---|---|
| Mano der. – posición | 35.1 % |
| Mano der. – forma de los dedos | 23.1 % |
| Mano izq. – forma de los dedos | 18.4 % |
| Mano izq. – posición | 15.9 % |
| Cuerpo (hombros, codos, muñecas) | 7.5 % |
| ¿Se ve cada mano? | 0.0 % |

| Cuadro | Importancia |
|---|---|
| 1 | 20.7 % |
| 2 | 13.0 % |
| 3 | 11.0 % |
| 4 | 13.6 % |
| 5 | 16.0 % |
| 6 | 25.7 % |

Los 10 números más usados:

1. `c6 muñeca_der x` (0.59 %)
2. `c6 mano_der pos pulgar_base x` (0.57 %)
3. `c4 mano_der forma meñique_medio1 y` (0.51 %)
4. `c4 muñeca_izq y` (0.47 %)
5. `c2 muñeca_izq y` (0.47 %)
6. `c5 muñeca_der x` (0.47 %)
7. `c1 mano_der pos anular_medio2 x` (0.46 %)
8. `c1 mano_der forma anular_base x` (0.46 %)
9. `c1 mano_der pos pulgar_medio1 x` (0.45 %)
10. `c6 muñeca_izq x` (0.45 %)

## Votación para HOLA de Per65 (persona no vista)

| Palabra | Árboles que la eligen |
|---|---|
| HOLA | 278 de 300 |
| LICOR | 16 de 300 |
| NOCHES | 3 de 300 |
| TARDES | 1 de 300 |
| AÑOS | 1 de 300 |
| DÍAS | 1 de 300 |

![Árbol de ejemplo](arbol_ejemplo.png)

![Importancia](importancia.png)

![Votos](votos.png)
