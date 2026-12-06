# Reproducibilidad del giro: repetición completa frente a los resultados originales

El 2026-12-05 se repitió de una vez el grupo entero, sin tocar los resultados que había:

    python run_all.py giro --sufijo=_rerun

Portátil enchufado, CPU, 8 hilos; salida `exit=0`. Los ficheros `results/*_rerun.*`
(9 JSON y 3 figuras) se compararon hoja a hoja con los originales y después se retiraron
del repositorio. Siguen en el historial de git: commit `36d5681` de la rama `giro-pulso`.

## Tiempos

| Parte | Original (ejecución suelta) | Repetición |
|---|---|---|
| `giro_grad` | 576 s | 509 s |
| `giro_medidas` | 52 s | 48 s |
| `giro_debil` | 968 s | 973 s |
| `giro_barrido` | 975 s | 970 s |
| `giro_grad_fuerte` | 346 s | 348 s |
| `giro_fuerte` | 4518 s | 4521 s |
| `giro_simplex` | 36 s | 34 s |
| `giro_rampa` | 1741 s | 1742 s |
| `giro_refino` | 8 s | 8 s |
| Total | 9220 s (suma) | 9152 s |

## Números

| Fichero | Diferencia con el original |
|---|---|
| `giro_medidas.json`, `giro_debil.json`, `giro_barrido.json`, `giro_refino.json` | Ninguna: idénticos bit a bit, salvo los campos de tiempo |
| `giro_grad.json` | Idéntico salvo los tiempos (ver abajo) |
| `giro_fuerte.json`, L-BFGS | Ninguna: 70 iteraciones, 132 evaluaciones, historial idéntico bit a bit |
| `giro_fuerte.json`, Adam desde uniforme | Ninguna: 207 iteraciones, historial idéntico bit a bit |
| `giro_fuerte.json`, Adam desde el mejor cuadrado | 210 iteraciones en vez de 211; las 210 comunes, idénticas bit a bit |
| `giro_simplex.json` | Idéntico en los puntos de L-BFGS y de Adam desde uniforme; distinto en el de Adam desde el mejor cuadrado (una iteración antes) |
| `giro_fuerte_rampa.json` | Idéntico (211 iteraciones); solo cambian las dos hojas que lo comparan con el punto de Adam desde el mejor cuadrado |

La única diferencia que no es de tiempos viene de que las ejecuciones de Adam de
`giro_fuerte` se cortaban con el reloj (presupuesto de 4500 s). Con una iteración menos:

| Adam desde el mejor cuadrado | Original (211 it.) | Repetición (210 it.) |
|---|---|---|
| ρ_c(T) | 2,591941 | 2,591808 |
| s_c | 1,00933 | 1,00956 |
| CFL máximo | 0,29485 | 0,29482 |
| Ganancia sobre el mejor cuadrado | +5,008 % | +5,002 % |
| Mach del frente al llegar al centro | 1,113 | 1,117 |
| Dispersión de dρ_c/dP_k entre intervalos activos | 7,2 % | 12,7 % |
| Mayor diferencia de fracciones entre los dos puntos | 1,9e-3 | |

El criterio de éxito (más densidad y menos entropía que el mejor cuadrado) se cumple en
los dos. La dispersión entre activos cambia del 7 % al 13 % con una sola iteración: ese
número oscila de una iteración a otra y no mide lo cerca que está el punto del óptimo.

Desde el 2026-12-06 `run_all.py` lanza Adam con un número fijo de iteraciones (211), sin
corte por reloj. Las ejecuciones guardadas son anteriores a ese cambio y no se han
repetido: 211 iteraciones desde el mejor cuadrado y 207 desde uniforme, cortadas por
tiempo. Una ejecución nueva de `giro_fuerte` daría 211 en las dos.

## Tiempos del gradiente (`giro_grad.json`)

| Medida | Original | Repetición |
|---|---|---|
| Gradiente / simulación, caso débil | 8,36 | 8,53 |
| Gradiente / simulación, caso fuerte (con checkpointing) | 9,45 | 9,18 |
| Gradiente del caso débil con checkpointing | 1,89 s | 2,29 s |
| Gradiente del caso débil sin checkpointing | 2,29 s | 2,09 s |

La comparación con y sin checkpointing en el caso débil cambia de signo entre las dos
ejecuciones: con una medida de cada no está establecido cuál es más rápido.
