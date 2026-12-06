# Tarea 15 — CFD diferenciable con JAX

**Autora:** Viktoria Kvartyuk  
**Asignatura:** Métodos Numéricos Avanzados, Máster en Ciencia y Tecnología Nuclear (UPM); trabajo «CFD con LLMs» (prof. Pedro Velarde)  
**Qué hace:** deriva con `jax.grad` a través de un solver de volúmenes finitos de Euler 2D (MUSCL + HLLC + SSP-RK2), verifica ese gradiente con diferencias finitas, mide su coste en memoria y tiempo, y lo usa para resolver dos problemas inversos (4 parámetros de un pulso y la densidad inicial completa).

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    pytest -q            # 111 tests, unos 10 minutos (613 s)
    python run_all.py    # regenera resultados y figuras en results/ (unos 57 minutos)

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
portatil enchufado y en CPU: 3424 s (57 min 4 s) en total. `sod` se midio aparte el
2026-12-06, al anadirle `sod.json` (en aquella ejecucion tardo 2 s).

| Grupo | Parte | Que genera en `results/` | Tiempo |
|---|---|---|---|
| `validacion` | `sod` | `sod.json`, `sod.png`: tubo de Sod frente al Riemann exacto; errores L1 y rebase con los tres limitadores (100, 200 y 400 celdas) | 15 s |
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
