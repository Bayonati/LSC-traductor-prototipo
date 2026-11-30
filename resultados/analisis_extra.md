# Análisis extra

## 1. ¿Hay señas repetidas entre personas?

- Distancia mediana al vecino más cercano de **otra** persona: 5.62
- Señas casi idénticas a una de otra persona (distancia < 5 % de la mediana): **0**
- Distancia mínima encontrada: 1.25

## 2. ¿Qué información usa el modelo?

Bosque aleatorio, validación cruzada agrupada por persona (5 grupos, 70 personas).

| Variante | Acierto |
|---|---|
| Completo (6 cuadros, cuerpo + manos) | 94.1 % ± 3.7 |
| Solo el primer cuadro (sin movimiento) | 86.4 % ± 2.6 |
| Solo manos (6 cuadros) | 93.9 % ± 4.1 |
| Solo cuerpo: hombros, codos, muñecas (6 cuadros) | 86.7 % ± 3.3 |
