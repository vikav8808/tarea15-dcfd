# Tarea 15: CFD diferenciable con JAX y gradientes automáticos en un solver de Euler 2D

Nombre: Viktoria Kvartyuk Nyunina

**Asignatura:** Métodos Numéricos Avanzados, Máster en Ciencia y Tecnología Nuclear (UPM); trabajo «CFD con LLMs» (prof. Pedro Velarde)  
**Qué hace:** deriva con `jax.grad` a través de un solver de volúmenes finitos de Euler 2D (MUSCL + HLLC + SSP-RK2), verifica ese gradiente con diferencias finitas, mide su coste en memoria y tiempo, y lo usa para resolver dos problemas inversos (4 parámetros de un pulso y la densidad inicial completa). Como ampliación, optimiza la forma temporal de un pulso de calentamiento de energía fija para comprimir el centro del dominio.
**Entrega:** `notebooks/tarea15_entrega.ipynb` (autocontenido y ejecutado), su copia de lectura `notebooks/tarea15_entrega.html` y el informe `report/informe_tarea15.tex` con su PDF `report/informe_tarea15.pdf` (13 páginas; se compila desde `report/` con dos pasadas de pdflatex; lee las figuras de `results/`); etiqueta `entrega-v1` de <https://github.com/vikav8808/tarea15-dcfd>.

## Estructura

| Carpeta | Contenido |
|---|---|
| `src/dcfd/` | El paquete: física y flujo HLLC (`euler.py`), solver (`solver.py`), gemelo en NumPy, Riemann exacto, casos, verificación del gradiente, ramas de HLLC, medida de coste, optimización, y la ampliación (`drive.py`, `shock.py`) |
| `tests/` | 153 tests de `pytest` |
| `notebooks/` | `tarea15.ipynb` (de trabajo), `tarea15_entrega.ipynb` (de entrega, autocontenido) y `tarea15_entrega.html` |
| `results/` | Números (JSON, txt) y figuras (PNG) que generan `run_all.py` y sus partes |
| `report/` | `informe_tarea15.tex` y su PDF `informe_tarea15.pdf` (el informe, 13 páginas) y `claude_log.md` (registro de errores y respuestas engañosas del asistente, y de las medidas) |
| `tools/` | `build_notebook.py` (genera el notebook de entrega y su HTML), `mutate_hllc.py` (pruebas de mutación del flujo HLLC) y `esquema_muscl.py` (dibuja `results/esquema_muscl.png`, la figura 1 del informe; la llama `run_all.py`) |
| raíz | `run_all.py` (calcula y dibuja todo lo de `results/`), `CLAUDE.md` (convenios, decisiones y hoja de ruta), `requirements.txt`, `pyproject.toml` |

## Instalación y uso

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    pytest -q            # 153 tests (117 de la base, 16 de drive, 4 de shock y 16 de cierre), unos 11 minutos
    python run_all.py    # calcula la base (unos 57 minutos) y redibuja las figuras de la ampliacion

Con ROS 2 cargado en la terminal, `pytest` necesita:

    env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q

Notebooks (Restart & Run All; unos 4 minutos con `QUICK = True`, unos 20 con `False`):

- `notebooks/tarea15.ipynb`: importa `src/dcfd` y lee de `results/` los numeros de la
  configuracion completa.
- `notebooks/tarea15_entrega.ipynb`: el mismo notebook, autocontenido y ya ejecutado (lleva
  incrustados el codigo de `dcfd` y los resultados de la configuracion completa; no necesita
  el repositorio). No se edita a mano: lo genera y lo ejecuta, en una carpeta vacia fuera
  del repositorio, `python tools/build_notebook.py`, que deja a su lado
  `notebooks/tarea15_entrega.html`, el mismo notebook exportado con nbconvert como copia de
  lectura (no hace falta instalar nada para abrirlo).
- Para ejecutar el de entrega: copiar el `.ipynb` a una carpeta vacia y lanzar
  `jupyter nbconvert --to notebook --execute --inplace tarea15_entrega.ipynb` (o Restart &
  Run All); unos 4 minutos con `QUICK = True`, en CPU.
- La seccion 7 de los dos (la ampliacion) no se recalcula: muestra los `results/pulso_*.json` y
  dos figuras de `results/`, incrustadas como adjuntos. `tests/test_build_notebook.py`
  comprueba contra `results/` los numeros de esa seccion y los de la revision del 2026-12-08.

Probado con Python 3.14.4 en Linux, con jax 0.12.1, jaxlib 0.12.1, optax 0.2.9, numpy 2.5.5,
scipy 1.18.1, matplotlib 3.11.2, jupyter 1.1.1 y nbconvert 7.17.2; `requirements.txt` fija
las versiones exactas usadas (salida de `pip freeze` del entorno de trabajo).

## Reproducibilidad

**Aviso de tiempos** (portátil, CPU, enchufado): los cálculos completos de `run_all.py`
(`python run_all.py`, `python run_all.py pulso` y `python run_all.py cierre`) tardan en total
unas 4 horas; los tests (`pytest -q`), unos 12 minutos; el notebook de entrega
(`python tools/build_notebook.py`), unos 4 minutos. Con batería, hasta un 60 % más.

Qué hace cada carpeta: `src/dcfd` es el código (solver, gradiente, coste, optimización y
ampliación); `tests` lo comprueba con `pytest`; `tools` guarda los programas auxiliares
(generador del notebook de entrega y pruebas de mutación); `results` recibe los números y
las figuras que calcula `run_all.py`, que son los que leen el notebook y el informe;
`notebooks` contiene el notebook de trabajo y el de entrega con su HTML; `report`, el informe
y el registro de errores del asistente. El detalle está en la tabla de «Estructura».

- `python run_all.py` regenera los numeros y figuras de la base en `results/` (57 min);
  `python run_all.py pulso` (2 h 50 min) y `python run_all.py cierre` (unos 28 min), los de la
  ampliacion (`results/pulso_*`, `cost_malla.json`); `python tools/build_notebook.py`, el
  notebook de entrega y su HTML.
- No son reproducibles bit a bit: los tiempos y las memorias medidos (`cost*.json` y los
  campos de tiempo de los demas) y las dos ejecuciones de Adam de `pulso_fuerte.json`, que
  se cortaron con el reloj (211 y 207 iteraciones; hoy `run_all.py` daria 211 en las dos) y
  de las que dependen `pulso_simplex.json` y las comparaciones de `pulso_fuerte_rampa.json`.
- En la repeticion completa del grupo `pulso` del 2026-12-05 todo lo demas coincidio bit a
  bit; Adam desde el mejor cuadrado se corto en 210 iteraciones (rho_c 2,591808 frente a 2,591941).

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

### Grupo `pulso`: pulso de calentamiento

Problema cuasi-1D sobre el mismo solver (256 x 4, gamma = 5/3, periodico, van Albada,
split): una fuente de calentamiento `P(t) g(x)` centrada en x = 0, con `P(t)` constante
a trozos (softmax de `theta`), y se maximiza la densidad media en |x - 0,5| < 0,02 en
T = 0,5. Codigo en `src/dcfd/drive.py` (fuente, perdida, diagnosticos) y
`src/dcfd/shock.py` (Rankine-Hugoniot y seguimiento del frente, solo NumPy).

Tres formas de lanzar `run_all.py`:

| Orden | Que hace | Tiempo |
|---|---|---|
| `python run_all.py` | Calcula la base (grupos `validacion`, `gradiente`, `coste`, `optimizacion`) y redibuja las figuras de la ampliacion desde `results/`, sin recalcular. Si falta algun resultado de la ampliacion, avisa y sigue | 57 min la base (3424 s) + 3 s de redibujar la ampliacion |
| `python run_all.py pulso` | Calcula y dibuja el grupo `pulso` entero | 2 h 50 min (suma de la tabla de abajo: 10172 s) |
| `python run_all.py --solo-figuras` | Redibuja todo desde `results/`, sin recalcular | no medido (la ampliacion, 3 s) |

Tiempos de cada parte medidos el 2026-12-05 y el 2026-12-06 al calcularla por separado
(portatil enchufado, CPU, 8 hilos). La columna «Repeticion» es la ejecucion de una vez
de las nueve primeras partes el 2026-12-05 (9152 s en total); sus numeros coinciden bit a
bit con los originales salvo los tiempos y una iteracion de Adam
(seccion «Reproducibilidad»).

| Parte | Que genera en `results/` | Tiempo | Repeticion |
|---|---|---|---|
| `pulso_grad` | `pulso_grad.json` (bloque `debil`): gradiente frente a diferencias finitas por `h`, modo directo frente a inverso, ruido de redondeo | 9 min 36 s | 8 min 29 s |
| `pulso_medidas` | `pulso_medidas.json`: desplazamiento del maximo con E_tot, E_tot/10 y E_tot/100 | 52 s | 48 s |
| `pulso_debil` | `pulso_debil.json`, `pulso_debil.png`: caso debil (E_tot = 1,2e-3, 24 intervalos), 300 pulsos cuadrados y Adam (500 iteraciones) | 16 min 8 s | 16 min 13 s |
| `pulso_barrido` | `pulso_barrido.json`: barrido de E_tot y de la ventana del pulso, CFL de los pulsos cuadrados, choque y Rankine-Hugoniot | 16 min 15 s | 16 min 10 s |
| `pulso_grad_fuerte` | `pulso_grad.json` (bloque `fuerte`): gradiente del caso fuerte (necesita `pulso_barrido.json`) | 5 min 46 s | 5 min 48 s |
| `pulso_fuerte` | `pulso_fuerte.json`, `pulso_fuerte.png`: caso fuerte (E_tot = 0,8, 36 intervalos, 2480 pasos), L-BFGS y Adam | 1 h 15 min 18 s | 1 h 15 min 21 s |
| `pulso_simplex` | `pulso_simplex.json`: condiciones de optimo en el simplex de los puntos finales (necesita `pulso_fuerte.json`) | 36 s | 34 s |
| `pulso_rampa` | `pulso_fuerte_rampa.json`, `pulso_fuerte_rampa.png`: Adam desde la partida rampa | 29 min 1 s | 29 min 2 s |
| `pulso_refino` | `pulso_refino.json`: desplazamiento del maximo del caso debil con nx = 128, 256 y 512 | 8 s | 8 s |
| `pulso_debil_512` | `pulso_debil_512.json`: los 24 G_k del caso debil con nx = 512 (necesita `pulso_debil.json`) | 8 s | – |
| `pulso_reinicio` | `pulso_reinicio.json`: L-BFGS reiniciado desde su punto final con un 1 % de energia uniforme (necesita `pulso_fuerte.json`) | 15 min 44 s | – |

- `pulso_fuerte` y `pulso_rampa` lanzan Adam con un numero fijo de iteraciones (211). Los
  resultados guardados de `pulso_fuerte` son anteriores a ese cambio: sus dos ejecuciones
  de Adam se cortaron por tiempo (211 y 207 iteraciones) y no se han repetido. El tiempo
  de la tabla es el de entonces.
- `--sufijo=_rerun` hace que los ficheros se lean y escriban con ese sufijo
  (`pulso_fuerte_rerun.json`, ...), sin tocar los que ya hay.
- Limitaciones de la ampliacion: seccion 7.8 del notebook; el detalle de cada medida, en `report/claude_log.md`.

### Grupo `cierre`: cierre de la ampliacion (2026-12-08)

No se calcula por defecto ni con el grupo `pulso`: `python run_all.py cierre` o cada parte
por su nombre. Sin argumentos, `run_all.py` solo redibuja `pulso_slsqp.png`. Tiempos del
2026-12-08 (portatil enchufado). Tests de lo que
anade a `drive.py`: `tests/test_cierre.py` (16).

| Parte | Que genera en `results/` | Tiempo |
|---|---|---|
| `pulso_slsqp` | `pulso_slsqp.json`, `pulso_slsqp.png`: maximo de rho_c(T) sobre las fracciones de energia (simplex, sin softmax) con SLSQP; prueba en el caso debil y caso fuerte desde el punto de Adam y desde uniforme (necesita `pulso_barrido.json`, `pulso_fuerte.json`, `pulso_simplex.json`) | 19 min 29 s |
| `pulso_malla` | `pulso_malla.json`: mejor cuadrado, punto de Adam y punto de SLSQP con nx = 256, 512 y 1024, sin optimizar | 2 min 43 s |
| `pulso_rampa_lisa` | `pulso_rampa_lisa.json`: rampa lisa de 3 parametros con Nelder-Mead (3 partidas, 100 simulaciones cada una) | 4 min 26 s |
| `cost_malla` | `cost_malla.json`: gradiente / simulacion con 128 pasos en mallas 16, 32 y 64 (base, no de la ampliacion; solo Linux) | 1 min 3 s |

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
