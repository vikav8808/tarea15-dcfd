# Cierre del giro: sesión autónoma del 2026-12-08 (19:15 a 20:15)

Rama `giro-cierre`, creada desde la etiqueta `giro-v1` (`c6a0a97`). Partes nuevas en el grupo
`cierre` de `run_all.py` (`python run_all.py cierre` o cada parte por su nombre; no se
calcula por defecto ni con el grupo `giro`). Predicciones previas, salidas completas y
errores: sección «Cierre del giro» de `report/claude_log.md`. Portátil enchufado en todas
las medidas.

## Punto 1. Óptimo en el símplex con SLSQP (`giro_slsqp`, 1169 s)

`results/giro_slsqp.json`, `results/giro_slsqp.png`.

| Ejecución | Iteraciones | Evaluaciones | Cortada | Estado | ρ_c(T) | s_c | CFL máx. | ρ mín. | p mín. |
|---|---|---|---|---|---|---|---|---|---|
| a) Débil, desde uniforme | 4 | 4 | no | 0 | 1,005682 | 1,0000 | 0,292 | 0,994 | 1,0000 |
| b) Fuerte, desde el punto de Adam | 32 | 42 | no | 0 | 2,595190 | 1,0089 | 0,294 | 0,117 | 1,0000 |
| d) Fuerte, desde uniforme | 67 | 93 | no | 0 | 2,595190 | 1,0089 | 0,294 | 0,117 | 1,0000 |

- a) La prueba pasa: fracción 1 en el intervalo 10 y ρ_c − 1 = 5,682362e-3 (cota 5,682e-3).
- b) y d) acaban en el mismo pulso: fracciones a 3,5e-5 y ρ_c a 6e-11. Ninguna se cortó
  por tiempo, así que el número de evaluaciones no depende del reloj.
- ρ_c = 2,59519: +0,13 % sobre el punto de Adam (2,59194) y +5,35 % sobre el mejor
  cuadrado con un 1 % repartido (2,46332).
- Pulso: 8 intervalos activos (13, 17, 18, 20, 21, 22, 23 y 24, con el 32 % en el 24); del
  25 al 36, cero exacto.

Condiciones de óptimo del símplex en el punto final (mismo cálculo que `giro_simplex`):

| Punto | Dispersión de ∂ρ_c/∂P_k entre activos (en λ) | Apagados por encima de λ | Mayor exceso de un apagado (en λ) |
|---|---|---|---|
| Adam, 211 iteraciones (`giro_simplex.json`) | 7,2e-2 | ninguno | −1,6e-1 |
| SLSQP desde el punto de Adam | 5,8e-6 | ninguno | −1,2e-3 (intervalo 19) |
| SLSQP desde uniforme | 2,5e-5 | ninguno | −1,2e-3 (intervalo 19) |

Es un máximo local del símplex a esa tolerancia, alcanzado desde dos partidas. No cumple
el umbral de 1e-6 de `is_simplex_optimum`, no demuestra que sea el máximo global y es de
la malla de 256 (ver el punto 2). Los apagados 14, 15, 16 y 19 quedan solo entre un 0,12 %
y un 0,5 % por debajo de λ.

## Punto 2. Malla del caso fuerte (`giro_malla`, 163 s)

`results/giro_malla.json`. Sin optimizar; simulación seguida sin fuente hasta t = 0,6.

| Pulso | nx | ρ_c(T) | Dif. con NumPy | s_c | CFL máx. | Máx. de ρ_c en el tiempo | Instante |
|---|---|---|---|---|---|---|---|
| Mejor cuadrado (1 % repartido) | 256 | 2,4633203786 | +1,8e-12 | 1,0702 | 0,233 | 2,465535 | 0,50060 |
| | 512 | 2,4764937849 | +1,6e-11 | 1,0735 | 0,233 | 2,476570 | 0,50010 |
| | 1024 | 2,4881582074 | −7,5e-12 | 1,0740 | 0,233 | 2,488432 | 0,49985 |
| Adam | 256 | 2,5919407476 | +8,1e-12 | 1,0093 | 0,295 | 2,592180 | 0,50020 |
| | 512 | 2,6129091122 | −1,3e-11 | 1,0065 | 0,295 | 2,614588 | 0,49950 |
| | 1024 | 2,6188488198 | +2,0e-11 | 1,0074 | 0,295 | 2,623330 | 0,49934 |
| SLSQP | 256 | 2,5951899063 | – | 1,0089 | 0,294 | 2,595887 | 0,50040 |
| | 512 | 2,6169493260 | – | 1,0066 | 0,294 | 2,617686 | 0,49970 |
| | 1024 | 2,6205816186 | – | 1,0080 | 0,294 | 2,622884 | 0,49955 |

- Coincide con el script de NumPy en los seis valores (mayor diferencia 2,0e-11).
- ρ_c(T) no está convergido en malla: el cuadrado sube 0,0132 y 0,0117 al refinar; Adam,
  0,0210 y 0,0059; SLSQP, 0,0218 y 0,0036.
- La ventaja sobre el cuadrado sí es estable: Adam +5,22 %, +5,51 %, +5,25 %; SLSQP
  +5,35 %, +5,67 %, +5,32 %.
- La ventaja de SLSQP sobre Adam (+0,0032, +0,0040, +0,0017) es menor que el cambio de
  cualquiera de los dos con la malla (alrededor de un 1 % entre 256 y 1024). En 1024 el
  máximo en el tiempo de Adam supera al de SLSQP.
- Discrepancia con el encargo, sin ajustar: el instante del máximo de Adam en 1024 es
  0,49934, fuera del intervalo 0,4995–0,5006 por 1,6e-4.

## Punto 3. Rampa lisa (`giro_rampa_lisa`, 266 s)

`results/giro_rampa_lisa.json`. Caso fuerte, malla de 256.

| Caso | t0 | t1 | p | ρ_c(T) | s_c | CFL máx. |
|---|---|---|---|---|---|---|
| a) Punto del encargo | 0 | 0,3006 | 4,427 | 2,504452 (NumPy: 2,5045) | 1,0497 | 0,280 |
| b) Partida referencia (0; 0,3006; 4,427) | 0 | 0,30066 | 3,831 | 2,505365 | 1,0287 | 0,285 |
| b) Partida lineal (0; 0,45; 1), parte de 1,3796 | 0 | 0,30067 | 3,829 | 2,505365 | 1,0287 | 0,285 |
| b) Partida cuadrado (0,2375; 0,30; 0,5), parte de 2,3226 | 0 | 0,30085 | 4,381 | 2,504398 | 1,0482 | 0,280 |

- Mejor rampa: ρ_c = 2,50537, +1,71 % sobre el mejor cuadrado, −3,34 % respecto al punto
  de Adam y −3,46 % respecto al de SLSQP.
- 100 evaluaciones exactas por partida; ningún pulso descartado por CFL (máximo visto
  0,368).
- La partida cuadrado no había terminado: su mejor valor es de la evaluación 99.
- La familia es casi plana en p: entre 4,43 y 3,83 ρ_c cambia 9e-4.

## Punto 4. Cociente gradiente / simulación por malla (`cost_malla`, 63 s)

`results/cost_malla.json`. Base (estado suave, γ = 1,4), 128 pasos, tramo de 1 paso.

| Malla | forward (s) | grad (s) | ckpt (s) | grad / forward | ckpt / forward | Memoria añadida grad (MB) | Memoria añadida ckpt (MB) |
|---|---|---|---|---|---|---|---|
| 16 × 16 | 0,0108 | 0,109 | 0,0400 | 10,1 | 3,7 | 364 | 178 |
| 32 × 32 | 0,0249 | 0,373 | 0,176 | 15,0 | 7,1 | 841 | 171 |
| 64 × 64 | 0,101 | 1,082 | 0,636 | 10,7 | 6,3 | 2765 | 238 |

- **La hipótesis no queda apoyada.** Los cocientes no bajan de forma monótona al reducir
  la malla: el mayor es el de 32 × 32 en los dos casos.
- La única bajada clara (ckpt / forward 3,7 en 16 × 16) no se puede atribuir a la memoria:
  en esa malla la simulación directa cuesta por celda 1,7 veces lo que en 64 × 64, y eso
  sube el denominador.
- Sin checkpointing, el gradiente por celda y paso sube al reducir la malla (2,06, 2,84 y
  3,32 µs) aunque la cinta baja de 2,5 GB a 157 MB. La causa no está medida.
- 64 × 64 repite `cost.json` (11,2 y 6,5).
- Una sola pasada; el 15,0 de la malla de 32 no se ha repetido. La dispersión entre
  repeticiones del gradiente sin checkpointing es del 8–14 %.

## Predicciones

Acertadas:
- P1: no hay corte ni se llega a 200 iteraciones; ρ_c final en 2,595–2,65 (por poco); las
  primeras evaluaciones bajan; energía del 13 al 24 con el máximo en el 24; CFL 0,28–0,33;
  dispersión entre activos por debajo de 1e-3 de λ y por encima de 1e-6.
- P2: coincide con NumPy por debajo de 1e-8; el CFL casi no cambia con la malla; s_c de
  Adam en 1024 dentro del intervalo; el máximo en el tiempo supera a ρ_c(T) en menos de
  1e-3 en 256.
- P3: a) a cuatro decimales (por poco: −4,8e-5); mejor rampa entre 2,505 y 2,53 (por
  poco); parámetros de la mejor rampa; ningún descarte por CFL.
- P4: 64 × 64 repite `cost.json`; ckpt / forward en 16 × 16; grad / ckpt ≥ 1,4.

Falladas:
- P1: SLSQP paró con estado 0, no 8, y en 42 evaluaciones (previsto 60–300); 8 intervalos
  activos (previsto 10–18); desde uniforme acaba en el mismo pulso, no en otro peor.
- P2: s_c de Adam no baja de forma monótona; la ventaja de SLSQP sobre Adam crece en 512
  antes de bajar en 1024.
- P3: dos de las tres partidas sí acaban en los mismos parámetros; la lineal llega a
  2,5054 (previsto < 2,50); la del cuadrado parte de 2,32 (previsto 2,40–2,47).
- P4: ckpt / forward sube en 32 × 32 (previsto que bajara); grad / forward en 16 × 16
  fuera del intervalo por poco; memoria en 16 y 32 (no conté un fijo de unos 200 MB).

Sin predicción previa: el punto 1a.

## Qué falló o se cortó

- **1a se midió antes de escribir su predicción** (era la primera prueba de la función
  nueva). Anotado en el log; no se reconstruyó después.
- **Premisa falsa en un test mío.** En la malla reducida con E_tot = 1e-3 el máximo no es
  un vértice (los intervalos 9 y 10 casi empatan). No se tocó la cota: el test usa 1e-5.
- **Primera versión de la figura de SLSQP engañosa** (scipy pasa al callback el punto de
  prueba, no el aceptado). Corregida antes del commit; los números no cambian.
- Ninguna parte se cortó por tiempo ni superó su límite.

## pytest

`147 passed in 671.08s (0:11:11)`, sobre el código final (commit `03a275d` más este
fichero): los 131 de `giro-v1` y 16 nuevos en `tests/test_cierre.py` (rampa: suma 1, no
negativa y valores exactos; historia con potencia dada; SLSQP en una función lineal, con
corte por tiempo y en el caso débil de la malla reducida). Sin `xfail` y sin cambiar
ninguna cota de los tests que ya había.

## Qué no se ha hecho

- `CLAUDE.md` y `README.md` sin actualizar: no nombran el grupo `cierre`, `tests/test_cierre.py`
  ni el número nuevo de tests.
- Nada de texto para el notebook ni para el informe.
- No se ha reoptimizado en 512 ni en 1024, ni se ha repetido `cost_malla`.
- `limitaciones_giro.md` sigue diciendo que no hay estudio de malla del caso fuerte y que
  ninguna ejecución convergió; los puntos 1 y 2 cambian eso y no se ha reescrito.
- Queda por decidir si el resultado del caso fuerte pasa a ser el punto de SLSQP
  (decisión 1 del 2026-12-06: «mejor pulso encontrado», nunca «el óptimo»).
