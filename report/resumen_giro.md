# Resumen de la sesión autónoma del giro (2026-12-05, de 16:20 a 20:05)

Rama `giro-pulso`, subida a GitHub. No se ha tocado `master`, `giro-fusion`, las etiquetas
`base-v1*`, `euler.py` ni `solver.py`. No se ha escrito nada del notebook ni del informe.

## 1. Estado de cada punto

| Punto | Estado | Commit | Tiempo |
|---|---|---|---|
| 1. Condiciones de óptimo en el símplex | Hecho | `8d71567` | 36 s de cálculo |
| 2. Adam desde la partida rampa | Hecho | `f8ba80f` | 1741 s |
| 3. pytest, README, limitaciones, push | Hecho | `8e19563` | dentro del límite de 1 h |
| 4. Refinamiento del desplazamiento de G1 (opcional) | Hecho | `07e3890` | 8 s de cálculo |
| 5. Repetición completa del giro | Hecho | `36d5681` | 9152 s |
| Resumen final | Hecho | el commit de este fichero | |

Ningún punto falló ni superó su límite. El punto 4 va en un solo commit (código, resultado
y limitación actualizada), separado de los puntos 1 a 3.

## 2. Tabla final del caso fuerte

E_tot = 0,8, T_p = 0,45, 36 intervalos, 2480 pasos.

| Ejecución | Iteraciones | ρ_c(T) | s_c | CFL máx. final | CFL máx. en el camino |
|---|---|---|---|---|---|
| Mejor cuadrado (referencia; inicio 20, 5 intervalos) | – | 2,4683 | 1,0720 | 0,232 | – |
| L-BFGS desde el mejor cuadrado | 70 (132 evaluaciones) | 2,5356 | 1,0423 | 0,236 | 0,238 |
| Adam desde el mejor cuadrado | 211 | 2,5919 | 1,0093 | 0,295 | 0,295 |
| Adam desde uniforme | 207 | 2,4712 | 1,0429 | 0,230 | 0,375 |
| Adam desde rampa | 211 | 2,4560 | 1,0490 | 0,239 | 0,366 |

- El mejor resultado (Adam desde el mejor cuadrado) da un 5,0 % más de densidad que el
  mejor cuadrado, con menos entropía.
- Ninguna ejecución de Adam ha convergido: todas seguían subiendo al cortar.
- La rampa queda un 0,5 % por debajo del mejor cuadrado.

## 3. Resultado del punto 1

El punto donde paró L-BFGS no es un óptimo del símplex: doce intervalos apagados (del 8 al
19) tienen una derivada dρ_c/dP_k mayor que la de los tres activos, hasta un 36 %, y el
softmax no puede volver a encenderlos. Es un artefacto de la parametrización; los puntos de
Adam tampoco son óptimos, porque no han convergido.

## 4. Predicciones de esta sesión

Acertadas:
- Punto 1: en el punto de L-BFGS hay apagados con derivada mayor que los activos, y entre
  los activos las derivadas coinciden (4e-10, previsto < 1e-6).
- Punto 2, las cuatro: la rampa acaba en un pulso creciente pero distinto del de Adam
  desde el mejor cuadrado (distancia 0,41); ρ_c entre 2,40 y 2,55 (2,456); s_c entre 1,02
  y 1,05 (1,049); CFL máximo entre 0,35 y 0,45, en la partida (0,366).
- Punto 3: 131 tests, todos pasan.
- Punto 4: el desplazamiento cambia al refinar y baja; el cociente 128/256 (3,1) cae en el
  intervalo previsto (de 2 a 4).

Falladas:
- Punto 1: los apagados con derivada mayor no son «entre el 19 y el 23», sino del 8 al 19.
- Punto 1: en Adam desde el mejor cuadrado se predijo algún apagado por encima de los
  activos y no hay ninguno.
- Punto 1: dispersión de Adam desde uniforme del 38 %, no «del orden del 10 %».
- Punto 4: el cociente 256/512 es 5,5, fuera del intervalo previsto.
- Punto 4: la apuesta concreta (desplazamiento constante en pasos del solver) es falsa:
  +1,87, +1,19 y +0,43 pasos.

Sin predicción previa: el punto 5 (ver el apartado 7).

## 5. pytest

| Cuándo | Pasan | Fallan | Tiempo |
|---|---|---|---|
| Punto 3 (commit `f8ba80f`) | 131 | 0 | 668 s |
| Código final (commit `36d5681`) | 131 | 0 | 660 s |

Son 111 tests de la base, 16 de `test_drive.py` y 4 de `test_shock.py`. Sin `xfail` y sin
cambiar ninguna cota.

## 6. Reproducibilidad

`python run_all.py giro --sufijo=_rerun`: 9152 s en total, frente a 9220 s de la suma de
las ejecuciones originales sueltas. Por parte, los tiempos difieren menos de un 1 %, salvo
`giro_grad` (509 s frente a 576 s) y las dos partes de menos de un minuto.

Números:
- `giro_medidas`, `giro_debil`, `giro_barrido`, `giro_refino`, L-BFGS, Adam desde uniforme
  y Adam desde rampa: idénticos bit a bit.
- Adam desde el mejor cuadrado: 210 iteraciones en vez de 211, porque se corta con el
  reloj. Las 210 comunes son idénticas bit a bit. Punto final: ρ_c 2,59181 frente a
  2,59194; s_c 1,0096 frente a 1,0093; ganancia +5,002 % frente a +5,008 %.
- Con esa iteración de menos, la dispersión de las derivadas entre los intervalos activos
  de ese punto pasa del 7 % al 13 %: ese número oscila de una iteración a otra.
- Tiempos del gradiente: gradiente/simulación 8,4 → 8,5 (débil) y 9,4 → 9,2 (fuerte).
- La comparación con y sin checkpointing en el caso débil cambia de signo (1,89 s frente a
  2,29 s en la original; 2,29 s frente a 2,09 s en la repetición): no está establecido
  cuál es más rápido.

## 7. Desviaciones del encargo

De esta sesión:
- **Punto 5 sin predicción escrita antes.** Solo estaba escrito, en el README y en las
  limitaciones, que el número de iteraciones de Adam podía cambiar. La primera entrada del
  log la presentaba como predicción previa; está corregida en el log.
- **README con un dato falso, corregido antes del commit.** Decía que `python run_all.py`
  sin argumentos no ejecuta el giro; sí lo ejecuta (unas 3 h y media en total). No se ha
  cambiado el código.
- **Parte nueva `giro_refino` en `run_all.py`** para el punto 4, y opción `--sufijo` para
  el punto 5. La repetición incluye también `giro_refino`.
- **Punto 4 con T = 0,625** (400, 800 y 1600 pasos), como en `giro_medidas`, para que el
  máximo de ρ_c caiga dentro de la simulación. En nx = 128 la ventana de medida es un 20 %
  más ancha (6 celdas).
- **Segundo pytest**, no pedido, sobre el código final.

De G1 y G2, ya comunicadas (detalle en `report/limitaciones_giro.md`):
- Criterio de CFL exigido en los 666 pulsos cuadrados, no solo con la energía en un
  intervalo.
- Ventana del pulso ampliada en el caso fuerte (T_p = 0,45, K = 36).
- Partida «mejor cuadrado» con un 1 % de la energía repartida, para que el gradiente de
  los intervalos apagados no sea nulo.
- Barridos en 8 hilos en vez de `vmap` (medido más lento).
- El plan B sustituyó las partidas rampa y aleatoria de L-BFGS.
- G2.2 medido sin predicción previa.
- G2.4 no se hizo: no aparecieron valores no físicos.

## 8. Lo que queda por decidir

1. **Qué se presenta como resultado del caso fuerte.** El mejor punto (ρ_c = 2,592) no es
   un óptimo: es donde se cortó Adam. Opciones: presentarlo como cota inferior, o dar más
   iteraciones (cada 200 cuestan unos 29 minutos y no se sabe cuántas faltan).
2. **Si se cambia la parametrización.** El softmax apaga intervalos sin vuelta atrás y eso
   paró L-BFGS. Decidir si merece la pena otra parametrización o un suelo en las
   fracciones, o si se deja como limitación documentada.
3. **Si el caso débil se cuenta en la malla de 256.** El intervalo óptimo (10 frente a 9)
   lo decide un error del esquema de 1,2 pasos que baja al refinar; el orden y el límite
   no están medidos.
4. **Qué figura va al notebook:** `giro_fuerte.png`, `giro_fuerte_rampa.png` o las dos.
5. **Si `python run_all.py` sin argumentos debe seguir ejecutando el giro** (3 h y media)
   o solo la base.
6. **Si los ficheros `*_rerun` se quedan en `results/`** o se retiran antes de unir la
   rama.
7. **Cuándo y cómo se une `giro-pulso`** a la base, y los cinco pendientes de la base que
   siguen sin hacer (`CLAUDE.md`).
