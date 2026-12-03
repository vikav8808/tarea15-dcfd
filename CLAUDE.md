# Tarea 15 — CFD diferenciable con JAX

Trabajo individual de la asignatura "CFD con LLMs" (prof. Pedro Velarde, UPM).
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
- `src/dcfd/cost.py`  medida de memoria (VmHWM) y tiempo del gradiente (un proceso por medida)
- `src/dcfd/optimize.py`  paso 4: Adam (Optax) dentro de `lax.scan`, apto para `vmap`;
  problema A (4 parametros del pulso periodico, `theta` escalado, anchura en log);
  problema B (densidad inicial completa, `rho0 = exp(q)`), espectro del hessiano
  y coste del gradiente
- `tests/`  pytest · `run_all.py` regenera todas las figuras en `results/`
- `report/`  informe LaTeX y `claude_log.md`
- `notebooks/tarea15.ipynb`  notebook de entrega: importa `src/dcfd` (no copia codigo);
  `QUICK = True` (< 5 min) lee de `results/*.json` los numeros de la configuracion completa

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

## Optimizacion (paso 4)
- Siempre `scheme="split"` y `limiter="vanalbada"`. `dt` y `nsteps` se fijan una
  vez con el estado objetivo, nunca con las incognitas.
- Para problemas con parametros de forma usar `cases.periodic_pulse` (periodico y
  suave), no `pressure_pulse` (gaussiana truncada: salto en el borde si el pulso
  es ancho o esta descentrado).
- Perdida normalizada a 1 en la partida; incognitas de orden 1; antes de
  optimizar, `optimize.gradient_table` (< 1e-6 frente a diferencias finitas).
- Problema B: perdida pequena NO implica densidad inicial bien recuperada (el
  hessiano tiene numero de condicion 6e5). Informar siempre de las dos cosas.
- Problema B: Adam con paso coseno (`optax.cosine_decay_schedule`, por defecto en
  `solve_b`). Con paso constante la perdida da saltos cerca del minimo; con
  coseno no, pero sin regularizar acaba algo peor en las mismas iteraciones.
  Mirar siempre el historial entero, no solo el ultimo valor.

## Medidas de coste
- Memoria: pico de memoria residente del propio proceso, `VmHWM` de `/proc/self/status`.
  NUNCA `ru_maxrss`: en Linux se hereda del proceso padre (la "base de 1,2 GB" de la
  primera version de `cost.json` era la memoria de `run_all.py`, no la del proceso medido).
- Valores reales (64 x 64): ~275 MB antes de compilar (importar JAX y preparar el estado);
  gradiente ~20 MB por paso (lineal);
  con checkpointing la memoria anadida crece como la raiz del numero de pasos.
- Tiempos: medir con el portatil enchufado y sin otros procesos; con bateria salen hasta
  un 60 % mas lentos. `cost.json` guarda `on_ac_power` en cada medida.
- `python run_all.py <parte>` recalcula una parte; `--solo-figuras` redibuja desde `results/`.

## Soluciones de referencia
- Sod: Riemann exacto, p* = 0.30313, u* = 0.92745 (Toro, tabla 4.2).
- Onda de densidad suave con u, v, p constantes: rho(x - ut, y - vt). Orden esperado 2.
- Conservacion de masa, momento y energia a redondeo con contorno periodico.

## Comandos
    pip install -r requirements.txt
    pytest -q    # con ROS 2 en la terminal: env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
    python run_all.py
    cd notebooks && jupyter nbconvert --to notebook --execute --inplace tarea15.ipynb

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
- [ ] Paso 6: informe LaTeX (6-10 pag.), log, presentacion de 10 min
