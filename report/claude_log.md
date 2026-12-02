# Registro de trabajo con Claude

| Fecha | Prompt (resumen) | Que produjo Claude | Error encontrado | Como se detecto | Arreglo |
|---|---|---|---|---|---|
| 2026-11-16 | Solver Euler 2D en JAX con tests (paso 1) | Test de orden 2 sobre mallas 16-32-64 con umbral 1.7 | El orden medido entre 32 y 64 es solo 1.77: esas mallas estan en regimen pre-asintotico (el limitador recorta los extremos) y el test pasaba por un margen minimo, sin demostrar orden 2 | Imprimiendo los errores L1 y los ordenes malla a malla en vez de fiarse de que el test pasaba | Mallas 32-64-128 (orden medido 1.91) y umbral 1.8 |

## Avisos pendientes de comprobar
- El paso 1 se comprobo en el chat con un sustituto NumPy de JAX (sin `jit` ni
  `grad` reales). Falta ejecutar `pytest` con JAX de verdad, en especial
  `tests/test_grad_smoke.py`, que nunca se ha ejecutado.
