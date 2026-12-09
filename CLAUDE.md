# Tarea 15 — CFD diferenciable con JAX

Trabajo individual "CFD con LLMs" (prof. Pedro Velarde) de la asignatura
Métodos Numéricos Avanzados (Máster en Ciencia y Tecnología Nuclear, UPM).
Entrega: 9 de diciembre de 2026 a las 23:59.

## Objetivo
Derivar con `jax.grad` a traves de un solver de volumenes finitos de Euler 2D
y usar ese gradiente para (a) ajustar una condicion inicial a un estado final
objetivo y (b) optimizar parametros. Validacion exigida: error relativo del
gradiente < 1e-6 frente a diferencias finitas, y convergencia de la optimizacion.
Entregables: historia de la optimizacion y coste en memoria y tiempo del gradiente.

## Estructura
- `src/dcfd/euler.py`   fisica, limitadores, flujo HLLC
- `src/dcfd/solver.py`  MUSCL + HLLC + SSP-RK2, `jit`, `lax.scan`, `vmap`, dt fijo;
  `scheme="split"` (Strang, el de las Tareas 7/9, por defecto) o `"unsplit"`
- `src/dcfd/numpy_reference.py`  gemelo en NumPy puro (validacion JAX = NumPy a redondeo)
- `src/dcfd/exact_riemann.py`  Riemann exacto (NumPy, solo referencia)
- `src/dcfd/cases.py`   condiciones iniciales y casos de validacion
- `src/dcfd/gradcheck.py`  funcional de coste, jax.grad y verificacion con diferencias finitas
  (tabla por h, `H_REQUIREMENT`, `H_INTERVAL`)
- `src/dcfd/branches.py`  cambios de rama de HLLC (min/max de Davis, `where`): distancia
  de cada incognita al cambio de rama mas cercano, con `jax.jvp`
- `src/dcfd/cost.py`  medida de memoria (VmHWM) y tiempo del gradiente (un proceso por medida)
- `src/dcfd/drive.py`, `src/dcfd/shock.py`  la ampliacion (ver la seccion "Ampliacion")
- `src/dcfd/optimize.py`  paso 4: Adam (Optax) dentro de `lax.scan`, apto para `vmap`;
  problema A (4 parametros del pulso periodico, `theta` escalado, anchura en log);
  problema B (densidad inicial completa, `rho0 = exp(q)`) con Adam y con L-BFGS
  (`solve_b_lbfgs`), espectro del hessiano (`H = 2 J^T J / N`), modelo cuadratico,
  CFL a lo largo de la optimizacion y coste del gradiente
- `tools/mutate_hllc.py`  pruebas de mutacion del flujo HLLC sobre una copia temporal
- `tools/esquema_muscl.py`  dibuja `results/esquema_muscl.png` (esquema explicativo de MUSCL, figura 1 del
  informe; no es un resultado del solver); lo llama `run_all.py` (parte `esquema_muscl`)
- `tools/build_notebook.py`  genera y ejecuta (en una carpeta vacia fuera del repositorio)
  `notebooks/tarea15_entrega.ipynb` y lo exporta a `notebooks/tarea15_entrega.html`; esos ficheros no se editan a mano
- `tests/`  pytest (153 tests, ~11 min: 117 de la base, 16 de `test_drive.py`, 4 de `test_shock.py` y 16 de
  `test_cierre.py`; `test_build_notebook.py` comprueba los numeros del notebook contra `results/`) · `run_all.py` regenera todas las figuras en
  `results/` (~57 min la base: grupos `validacion`, `gradiente`, `coste`, `optimizacion`; unas 4 horas con
  `run_all.py pulso` y `run_all.py cierre`; `--lista`)
- `report/`  `claude_log.md` (registro de errores y medidas) e `informe_tarea15.tex`, el informe, con su PDF
  (`informe_tarea15.pdf`, 13 paginas): es un entregable (se compila desde `report/` con dos pasadas de pdflatex; lee las
  figuras de `../results/`; su texto no se edita sin que lo pida la autora; en este equipo no hay pdflatex)
- `notebooks/tarea15.ipynb`  notebook de trabajo: importa `src/dcfd` (no copia codigo);
  `QUICK = True` (< 5 min) lee de `results/*.json` los numeros de la configuracion completa
- `notebooks/tarea15_entrega.ipynb`  notebook de entrega, autocontenido (codigo de `dcfd` y
  resultados incrustados), generado y ejecutado por `tools/build_notebook.py`, que deja a su lado
  `tarea15_entrega.html` (copia de lectura, con nbconvert)

## Convenios
- Estado `U` con forma `(4, nx, ny)`: `[rho, rho*u, rho*v, E]`; primitivas `[rho, u, v, p]`.
- Siempre float64 (`import dcfd` lo activa). gamma = 1.4.
- Codigo derivable: sin in-place, sin `if` sobre valores de arrays, sin `while_loop`;
  paso de tiempo y numero de pasos fijos. Divisiones protegidas con doble `where`.
- Comentarios en espanol, identificadores en ingles.

## Derivabilidad (resultado del paso 2)
- minmod y van Leer no son derivables donde las pendientes valen 0 (estados
  uniformes, gas en reposo): lim(h a, h b) = h lim(a, b). Para optimizar y para
  verificar gradientes se usa `limiter="vanalbada"` (suave, eps = 1e-8).
- La verificacion se hace en `cases.smooth_state`, no en el pulso en reposo.

## Verificacion del gradiente: que h
- No se elige "el mejor h". El requisito (error relativo del gradiente completo
  < 1e-6) se comprueba en los tres h de `gradcheck.H_REQUIREMENT` = (1e-6, 3.16e-7, 1e-7).
  Estos h se fijaron despues de ver la tabla; el primer criterio (eps_maquina^(1/3))
  NO cumple: 2.0e-6 con split.
- Nunca escribir "requisito cumplido" a secas: siempre para que h.
- Por que: por encima de ~1e-6 el error lo dan unas pocas incognitas que cruzan un
  cambio de rama de las velocidades de Davis (meseta, no h^2); por debajo de ~1e-7, redondeo.
- Derivadas direccionales: se comprueban en todo `H_INTERVAL` (1e-5 ... 1e-7).
- En el gas en reposo van Albada converge, pero con error de truncamiento ~ 1/eps:
  a h = 1e-6 no cumple (1.6e-6); a 3.16e-7 si.

## Optimizacion (paso 4)
- Siempre `scheme="split"` y `limiter="vanalbada"`. `dt` y `nsteps` se fijan una
  vez con el estado objetivo, nunca con las incognitas.
- Para problemas con parametros de forma usar `cases.periodic_pulse` (periodico y
  suave), no `pressure_pulse` (gaussiana truncada: salto en el borde si el pulso
  es ancho o esta descentrado).
- Perdida normalizada a 1 en la partida; incognitas de orden 1; antes de
  optimizar, `optimize.gradient_table` (< 1e-6 frente a diferencias finitas).
- Problema B: perdida pequena NO implica densidad inicial bien recuperada (el
  hessiano tiene numero de condicion 6.4e5). Informar siempre de las dos cosas.
- Problema B: el campo SI es recuperable. L-BFGS sin regularizar llega a error L2
  3.1e-5 en 1000 iteraciones (1027 evaluaciones) y 3.5e-7 en 3000; Adam se queda en
  2.3e-3. La regularizacion acelera; no es un requisito.
- El hessiano es local (en la solucion, 32 x 32). No afirmar nada sobre como cambia
  el condicionamiento con la malla: no se ha medido.
- Umbral de autovalores pequenos: relativo, 1e-3 * lambda_max, y dar siempre la
  tabla de 1e-2, 1e-3 y 1e-4.
- Problema B: Adam con paso coseno (`optax.cosine_decay_schedule`, por defecto en
  `solve_b`). Con paso constante la perdida da saltos cerca del minimo; con
  coseno no, pero sin regularizar acaba algo peor en las mismas iteraciones.
  Mirar siempre el historial entero, no solo el ultimo valor.

## Medidas de coste
- Memoria: pico de memoria residente del propio proceso, `VmHWM` de `/proc/self/status`.
  NUNCA `ru_maxrss`: en Linux se hereda del proceso padre (la "base de 1,2 GB" de la
  primera version de `cost.json` era la memoria de `run_all.py`, no la del proceso medido).
- Valores reales (64 x 64): ~275 MB antes de compilar (importar JAX y preparar el estado);
  gradiente ~20 MB por paso (lineal).
- Checkpointing: tramo interior `n_inner = round(sqrt(nsteps / 157))` (`solver.split_steps`).
  157 = `STEP_STORAGE_IN_STATES`: los intermedios de un paso ocupan lo que 157 estados
  (split + van Albada; con unsplit serian 104 y el valor por defecto no se adapta).
  Memoria anadida ~ 0.125 MB * n_outer + 19.6 MB * n_inner; a 2048 pasos baja de
  895 MB (tramo sqrt(n) = 45) a 149 MB (tramo 4) (`cost_segment.json` del 2026-12-05;
  893 y 167 MB el 2026-12-03). Sin penalizacion de tiempo medida.
- Con el tramo por defecto (`cost.json` del 2026-12-05): memoria anadida 35-153 MB entre
  32 y 2048 pasos, exponente ajustado 0.37 (NO 0.47 ni "crece como la raiz": hasta 256
  pasos el tramo es de 1 paso). Gradiente 11.0-11.3 simulaciones; con checkpointing
  6.4-6.5 hasta 256 pasos y 9.3-9.6 de 512 a 2048. Por que es mas rapido: no medido.
- El gradiente con checkpointing coincide con el normal a redondeo (1e-15), no bit a bit.
- En `run_all.py`, los tramos antiguos de `COST_SEGMENTS` van escritos (16, 32, 45): con
  `None` se mediria el tramo por defecto actual.
- Tiempos: medir con el portatil enchufado y sin otros procesos; con bateria salen hasta
  un 60 % mas lentos. `cost.json` guarda `on_ac_power` en cada medida.
- Calculos largos: `systemd-inhibit --what=sleep:idle nohup ... > fichero.log 2>&1 &`
  (una ejecucion lanzada desde la sesion se perdio al cortarse esta).
- Fuera de Linux no hay `VmHWM`: `cost.memory_available()`; `run_all.py` y el notebook
  avisan y usan los ficheros guardados.
- `python run_all.py <parte>` recalcula una parte; `--solo-figuras` redibuja desde `results/`.
  Partes: `sod`, `convergence`, `pulse`, `esquema_muscl` (solo dibuja), `gradcheck`, `gradcheck_limiters`, `gradcheck_eps`,
  `gradcheck_long`, `cost`, `cost_segment`, `opt_params`, `opt_field`, `opt_hessian`
  (necesita `opt_field.json`), `opt_lbfgs`, `toro123`, `cfl_history`.

## Limitaciones conocidas (cada una con su medida en `results/`)
- HLLC con velocidades de Davis: derivable solo a trozos (`gradcheck.json`).
- van Albada no es TVD: en Sod, error L1 un 16-23 % mayor que van Leer y rebase de la
  densidad de 3e-5 a 6e-5 (`sod.json`).
- eps de van Albada absoluto (`gradcheck_eps.json`).
- Sin garantia de positividad; el problema 123 de Toro no la rompe (`toro123.json`).
- dt fijo: CFL maximo durante la optimizacion 0.306 (`cfl_history.json`).
- Perdida sin ponderar: la domina la densidad (84 % en la partida de B).
- No linealidad de la perdida de B a amplitud ~1e-4: causa no medida (no es eps).

## Ampliacion: pulso de calentamiento
- Codigo: `src/dcfd/drive.py` (fuente, perdida, diagnosticos) y `src/dcfd/shock.py`
  (Rankine-Hugoniot, NumPy); grupo `pulso` de `run_all.py`; tests `test_drive.py` (16) y
  `test_shock.py` (4). Limitaciones: seccion 7.8 del notebook;
  reproducibilidad: `README.md`; detalle de cada medida: `report/claude_log.md`.
- `python run_all.py` sin argumentos calcula la base y solo redibuja la ampliacion; el calculo
  de la ampliacion (2 h 50 min) se pide con `python run_all.py pulso`.
- Caso debil: E_tot = 1.2e-3, T_p = 0.3, K = 24, 640 pasos. Caso fuerte: E_tot = 0.8,
  T_p = 0.45, K = 36, 2480 pasos. No son el mismo problema con distinta energia.
- Decisiones (2026-12-06):
  1. El caso fuerte se presenta como MEJOR PULSO ENCONTRADO (rho_c = 2.592, +5.0 % sobre el
     mejor cuadrado), cota inferior del optimo. Nunca "el optimo": Adam no convergio.
  2. La parametrizacion softmax se queda; que apague intervalos sin vuelta atras (punto
     de L-BFGS, 2.5356, no es optimo del simplex) es una limitacion documentada.
  3. El caso debil se mantiene en la malla de 256: con nx = 512 el maximo de G_k sigue en
     el intervalo 10 (G_10 / G_9 = 1.033 frente a 1.035).
  4. Al notebook ira solo `pulso_fuerte.png`; la rampa, como fila de la tabla.
  5. Adam con numero fijo de iteraciones (211). Las ejecuciones guardadas de
     `pulso_fuerte.json` se cortaron por tiempo (211 y 207) y no se repiten.
- Gradiente de la ampliacion: no cumple 1e-6 en los h de `H_REQUIREMENT` (redondeo amplificado
  unas 800 veces en el caso debil); dar siempre la ventana de h de cada tabla.
- La seccion 7 del notebook (la ampliacion) NO recalcula: lee `results/pulso_*.json` (lista `RESULT_FILES`
  de `tools/build_notebook.py`) y lleva `pulso_fuerte.png` y `pulso_slsqp.png` como adjuntos de sus
  celdas de texto. Si cambia un PNG de `results/`, hay que volver a incrustarlo (lo detecta
  `test_pulso_figures_are_embedded_unchanged`).

## Cierre de la ampliacion (2026-12-08, grupo `cierre` de `run_all.py`)
- Partes: `pulso_slsqp`, `pulso_malla`, `pulso_rampa_lisa`, `cost_malla`. No se calculan por defecto
  ni con el grupo `pulso`. Funciones anadidas a `drive.py`: `interval_power`,
  `simulate_history_of_power`, `ramp_fractions`, `maximize_on_simplex`; tests en `test_cierre.py`.
- SLSQP sobre las fracciones (sin softmax): desde el punto de Adam (42 evaluaciones) y desde
  uniforme (93) acaba en el mismo pulso, rho_c = 2.59519 (+0.13 % sobre Adam, +5.14 % sobre el
  mejor cuadrado exacto 2.46833, +5.35 % sobre el cuadrado con un 1 % repartido 2.46332).
- Como decirlo: MAXIMO LOCAL del simplex en la malla de 256, alcanzado desde dos partidas
  (condiciones de optimo a 5.8e-6 de lambda). Nunca "el optimo" ni "maximo global".
- rho_c(T) NO esta convergido en malla (el cuadrado sube 0.0132 y 0.0117 al refinar); la ventaja
  sobre el cuadrado si es estable (+5.2 a +5.7 %). La ventaja de SLSQP sobre Adam (0.13 %) es
  menor que el efecto de la malla (1 %).
- Dos "mejor cuadrado": el exacto (2.4683, `pulso_fuerte.json` `comparison.square`) y el de un
  1 % repartido (2.4633, partida de Adam y el de `pulso_malla.json`). Decir siempre cual.
- Mejor rampa lisa: 2.50537. `cost_malla`: gradiente / simulacion 10.1, 15.0, 10.7 en 16, 32 y 64;
  la hipotesis del trafico de memoria NO queda apoyada (una sola pasada).
- scipy 1.18: el callback de SLSQP recibe el punto de prueba, no el aceptado; la historia fiable
  es la de evaluaciones.

## Soluciones de referencia
- Sod: Riemann exacto, p* = 0.30313, u* = 0.92745 (Toro, tabla 4.2).
- Onda de densidad suave con u, v, p constantes: rho(x - ut, y - vt). Orden esperado 2.
- Conservacion de masa, momento y energia a redondeo con contorno periodico.

## Comandos
    pip install -r requirements.txt
    pytest -q    # con ROS 2 en la terminal: env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
    python run_all.py
    python run_all.py --lista            # grupos y partes; --solo-figuras redibuja
    cd notebooks && jupyter nbconvert --to notebook --execute --inplace tarea15.ipynb
    python tools/build_notebook.py       # regenera y ejecuta notebooks/tarea15_entrega.ipynb y su HTML (con el
                                         # arbol limpio: si no, la primera celda dice "mas cambios sin guardar")

## Reglas de trabajo (de la hoja de tareas)
1. Plan antes de codigo. 2. Tests antes de fiarse. 3. Un cambio por sesion y commit.
4. Toda afirmacion numerica se comprueba con un test.
5. Cada error o respuesta enganosa de Claude se anota en `report/claude_log.md`
   (minimo 5): fecha, prompt, que produjo, error, como se detecto, arreglo.

## Hoja de ruta
- [x] Paso 1: solver 2D + tests (Sod, convergencia, conservacion, simetria)
- [x] Paso 2: gradiente con `jax.grad` y verificacion con diferencias finitas centradas (`src/dcfd/gradcheck.py`)
- [x] Paso 3: checkpointing (`simulate_checkpointed`), memoria y tiempo (`src/dcfd/cost.py`)
- [x] Paso 4: optimizacion con Optax: pocos parametros (pulso) y campo inicial completo (`src/dcfd/optimize.py`)
- [x] Paso 5: figuras finales en `run_all.py`, notebook (`notebooks/tarea15.ipynb`)
- [x] Revision de la base: hessiano 2 J^T J / N, criterio de h, ramas
  de HLLC, tests de valor exacto y mutacion, tramo del checkpointing, L-BFGS, textos
- [x] Ejecucion completa (2026-12-05): `pytest`, `run_all.py` entero, notebook con QUICK
  True y False, clon limpio, notebook de entrega autocontenido (`tools/build_notebook.py`)
- [x] Cierre de la base (2026-12-05): etiqueta `base-v1.1` (commit `009484a` de `master`)
- [x] Pendientes de la base (2026-12-06, etiqueta `base-v1.2`): figuras del notebook (sin la
  linea del requisito en las derivadas direccionales; etiquetas en las barras de color del
  problema B), conclusion 1 (5,9e-8 a 4,4e-7), problema A con los errores medidos (8e-11
  nominal, hasta 7,7e-9), `results/sod.json`, tiempos de los tests.
- [x] Ampliacion (2026-12-05 y 06, commit `c6a0a97`): pulso de calentamiento, fases G1 y G2,
  decisiones y limitaciones (seccion "Ampliacion" de este fichero). Sin seccion en el notebook.
- [x] Cierre de la ampliacion (2026-12-08): SLSQP en el simplex, malla, rampa lisa,
  `cost_malla` (seccion "Cierre de la ampliacion" de este fichero)
- [x] Entrega (2026-12-08, commit `a4975b3`): seccion 7 del notebook (la ampliacion), correcciones de la
  revision, notebook de entrega regenerado
- [x] Paso 6: informe (`report/informe_tarea15.tex` y su PDF, 2026-12-08). El PDF lo compila la autora:
  en este equipo no hay pdflatex
- [x] Cierre de la entrega (2026-12-08, etiqueta `entrega-v1`): estructura de la hoja de tareas (`src/`,
  `tests/`, `notebooks/`, `results/`, `report/`, `CLAUDE.md`), `results/pulso_*`, notebook de entrega y su
  HTML en `notebooks/`
- [ ] Presentacion de 10 min
