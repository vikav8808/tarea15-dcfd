# Tarea 15 — CFD diferenciable con JAX

**Autora:** Viktoria Kvartyuk  
**Asignatura:** Métodos Numéricos Avanzados, Máster en Ciencia y Tecnología Nuclear (UPM); trabajo «CFD con LLMs» (prof. Pedro Velarde)  
**Qué hace:** deriva con `jax.grad` a través de un solver de volúmenes finitos de Euler 2D (MUSCL + HLLC + SSP-RK2), verifica ese gradiente con diferencias finitas, mide su coste en memoria y tiempo, y lo usa para resolver dos problemas inversos (4 parámetros de un pulso y la densidad inicial completa).

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    pytest -q            # 131 tests (111 de la base, 16 de drive y 4 de shock), unos 11 minutos (668 s)
    python run_all.py    # regenera resultados y figuras en results/ (unos 57 minutos la base; con el grupo giro, unas 3 h y media)

Con ROS 2 cargado en la terminal, `pytest` necesita:

    env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q

Notebooks (Restart & Run All; unos 4 minutos con `QUICK = True`, unos 20 con `False`):

- `notebooks/tarea15.ipynb`: importa `src/dcfd` y lee de `results/` los numeros de la
  configuracion completa.
- `notebooks/tarea15_entrega.ipynb`: el mismo notebook, autocontenido (codigo de `dcfd`
  y resultados incrustados; no necesita el repositorio). No se edita a mano: lo genera
  y lo ejecuta, en una carpeta vacia fuera del repositorio, `python tools/build_notebook.py`.

Probado con Python 3.14.4 en Linux; `requirements.txt` fija las versiones exactas
usadas (salida de `pip freeze` del entorno de trabajo).

## `run_all.py`: que genera cada parte y cuanto tarda

Cada parte calcula (guarda numeros en `results/`, JSON o txt) y despues dibuja
(lee solo esos ficheros). Tiempos de la ejecucion completa del 2026-12-05, en un
portatil enchufado y en CPU: 3424 s (57 min 4 s) en total.

| Grupo | Parte | Que genera en `results/` | Tiempo |
|---|---|---|---|
| `validacion` | `sod` | `sod.png`: tubo de Sod frente al Riemann exacto | 2 s |
| | `convergence` | `convergence_<limitador>.txt`, `convergence.png`: orden con la onda de densidad | 46 s |
| | `pulse` | `pulse.png`: pulso de presion 2D | 3 s |
| | `toro123` | `toro123.json`: positividad en el problema 123 de Toro | 13 s |
| `gradiente` | `gradcheck` | `gradcheck.json`, `.txt`, `.png`: `jax.grad` frente a diferencias finitas por `h`; ramas de HLLC | 3 min 35 s |
| | `gradcheck_limiters` | `gradcheck_limiters.json`: gradiente completo con los tres limitadores | 3 min 7 s |
| | `gradcheck_eps` | `gradcheck_eps.json`: van Albada en reposo frente a `eps` | 1 min 33 s |
| | `gradcheck_long` | `gradcheck_long.json`: caso largo (32 x 32, 96-287 pasos), con y sin checkpointing | 1 min 26 s |
| `coste` | `cost` | `cost.json`, `cost.png`: memoria y tiempo del gradiente, 32-2048 pasos | 4 min 27 s |
| | `cost_segment` | `cost_segment.json`: memoria y tiempo segun el tramo del checkpointing | 11 min 16 s |
| `optimizacion` | `opt_params` | `opt_params.json`, `opt_multistart.json`, `opt_params.png`: problema A (4 parametros, 8 partidas) | 7 min 35 s |
| | `opt_field` | `opt_field.json`, `opt_cost.json`, `opt_field.png`, `opt_field_reg.png`: problema B con Adam | 7 min 31 s |
| | `opt_hessian` | `opt_hessian.json`: espectro del hessiano de B (necesita `opt_field.json`) | 1 min 28 s |
| | `opt_lbfgs` | `opt_lbfgs.json`: problema B con L-BFGS y coste frente a Adam | 10 min 46 s |
| | `cfl_history` | `cfl_history.json`: CFL a lo largo de la optimizacion | 3 min 14 s |

### Grupo `giro`: pulso de calentamiento (rama `giro-pulso`)

Problema cuasi-1D sobre el mismo solver (256 x 4, gamma = 5/3, periodico, van Albada,
split): una fuente de calentamiento `P(t) g(x)` centrada en x = 0, con `P(t)` constante
a trozos (softmax de `theta`), y se maximiza la densidad media en |x - 0,5| < 0,02 en
T = 0,5. Codigo en `src/dcfd/drive.py` (fuente, perdida, diagnosticos) y
`src/dcfd/shock.py` (Rankine-Hugoniot y seguimiento del frente, solo NumPy).

Los 57 minutos de arriba son los de la base (`python run_all.py validacion gradiente
coste optimizacion`). En esta rama, `python run_all.py` sin argumentos ejecuta ademas el
grupo `giro`; solo el giro: `python run_all.py giro`. Tiempos medidos el 2026-12-05 al
calcular cada parte por separado (portatil enchufado, CPU, 8 hilos); suman 9220 s
(2 h 33 min 40 s). La columna «Repeticion» es la ejecucion de una vez del grupo entero
(`python run_all.py giro --sufijo=_rerun`, mismo dia): 9152 s (2 h 32 min 32 s) en total.
Los numeros de la repeticion coinciden bit a bit con los originales, salvo los tiempos y
una iteracion menos de Adam en `giro_fuerte` (210 en vez de 211, por el corte con reloj).

| Parte | Que genera en `results/` | Tiempo | Repeticion |
|---|---|---|---|
| `giro_grad` | `giro_grad.json` (bloque `debil`): gradiente frente a diferencias finitas por `h`, modo directo frente a inverso, ruido de redondeo | 9 min 36 s | 8 min 29 s |
| `giro_medidas` | `giro_medidas.json`: desplazamiento del maximo con E_tot, E_tot/10 y E_tot/100 | 52 s | 48 s |
| `giro_debil` | `giro_debil.json`, `giro_debil.png`: caso debil (E_tot = 1,2e-3, 24 intervalos), 300 pulsos cuadrados y Adam (500 iteraciones) | 16 min 8 s | 16 min 13 s |
| `giro_barrido` | `giro_barrido.json`: barrido de E_tot y de la ventana del pulso, CFL de los pulsos cuadrados, choque y Rankine-Hugoniot | 16 min 15 s | 16 min 10 s |
| `giro_grad_fuerte` | `giro_grad.json` (bloque `fuerte`): gradiente del caso fuerte (necesita `giro_barrido.json`) | 5 min 46 s | 5 min 48 s |
| `giro_fuerte` | `giro_fuerte.json`, `giro_fuerte.png`: caso fuerte (E_tot = 0,8, 36 intervalos, 2480 pasos), L-BFGS y Adam | 1 h 15 min 18 s | 1 h 15 min 21 s |
| `giro_simplex` | `giro_simplex.json`: condiciones de optimo en el simplex de los puntos finales (necesita `giro_fuerte.json`) | 36 s | 34 s |
| `giro_rampa` | `giro_fuerte_rampa.json`, `giro_fuerte_rampa.png`: Adam desde la partida rampa | 29 min 1 s | 29 min 2 s |
| `giro_refino` | `giro_refino.json`: desplazamiento del maximo del caso debil con nx = 128, 256 y 512 | 8 s | 8 s |

- `giro_fuerte` se corta por presupuesto de tiempo (4500 s): el numero de iteraciones de
  Adam depende de la maquina.
- `python run_all.py giro --sufijo=_rerun` escribe y lee los ficheros con ese sufijo
  (`giro_fuerte_rerun.json`, ...), sin tocar los que ya hay.
- Limitaciones del giro, cada una con su medida: `report/limitaciones_giro.md`.

### Uso

    python run_all.py --lista            # grupos, partes y ficheros
    python run_all.py cost convergence   # solo esas partes (recalcula y dibuja)
    python run_all.py gradiente          # solo las partes de un grupo
    python run_all.py --solo-figuras     # redibuja todo desde results/, sin recalcular
    python run_all.py --solo-figuras cost opt_params   # redibuja solo esas figuras

- `--solo-figuras` no repite las partes lentas; `sod` y `pulse` se calculan al
  dibujar (segundos).
- Las partes de `coste` miden la memoria con `VmHWM` de `/proc/self/status`: solo
  funcionan en Linux. En otro sistema avisan y se saltan (las figuras salen de los
  ficheros guardados). Los tiempos, con el equipo enchufado y sin otros procesos
  pesados.

Ver `CLAUDE.md` para convenios, referencias y hoja de ruta, y
`report/claude_log.md` para el registro de errores y medidas.
