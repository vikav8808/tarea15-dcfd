# Registro de trabajo con Claude

| Fecha | Prompt (resumen) | Que produjo Claude | Error encontrado | Como se detecto | Arreglo |
|---|---|---|---|---|---|
| 2026-11-16 | Solver Euler 2D en JAX con tests (paso 1) | Test de orden 2 sobre mallas 16-32-64 con umbral 1.7 | El orden medido entre 32 y 64 es solo 1.77: esas mallas estan en regimen pre-asintotico (el limitador recorta los extremos) y el test pasaba por un margen minimo, sin demostrar orden 2 | Imprimiendo los errores L1 y los ordenes malla a malla en vez de fiarse de que el test pasaba | Mallas 32-64-128 (orden medido 1.91) y umbral 1.8 |
| 2026-12-01 | Que instalar en Ubuntu para ejecutar el repo | Lista de comandos (venv + pip + pytest) | Las instrucciones ignoraban que ROS 2 anade su `PYTHONPATH` a cada terminal: `pytest` intentaba cargar el plugin `launch_testing` de ROS y abortaba con `ModuleNotFoundError: osrf_pycommon` | Al ejecutar `pytest -q` en el entorno virtual | `unset PYTHONPATH` en la terminal de trabajo |
| 2026-12-02 | Paso 2: verificar el gradiente con diferencias finitas | El plan inicial (y `test_grad_smoke.py`) derivaba sobre el pulso de presion con gas en reposo y limitador van Leer | En ese estado el esquema NO es derivable: las pendientes valen exactamente 0 y van Leer/minmod tienen un pico ahi, asi que ninguna diferencia finita puede converger al valor de jax.grad. Tambien minmod falla en estados suaves (pico en \|a\| = \|b\|) | Comparando derivadas laterales hacia delante y hacia atras: su diferencia relativa se queda en ~0.1 al bajar h de 1e-4 a 1e-6 con van Leer, y cae como O(h) con un limitador suave | Limitador de van Albada (suave) para gradientes; verificacion en un estado suave generico; test que documenta el fallo |
| 2026-12-02 | Solver para la Tarea 15 ("JAX finite volume solver from Task 9") | Un solver sin separacion dimensional, sin `vmap` y sin version NumPy, presentado como "el solver de la tarea" | No se ajustaba a la letra del enunciado: la Tarea 7 pide esquema con separacion dimensional y la 9 pide `jit`, `vmap`, `lax.scan` y resultados JAX = NumPy a redondeo. Claude lo menciono solo de pasada | Releyendo el enunciado de las Tareas 7 y 9 y preguntando punto por punto si el solver lo cumplia | Opcion `scheme="split"` (Strang), `simulate_batch` con `vmap`, gemelo `numpy_reference.py` y tests de equivalencia |
| 2026-12-02 | Paso 2: test del requisito "error del gradiente < 1e-6" | Un test que exigia < 1e-6 en derivadas direccionales aleatorias, suponiendo que el error de las diferencias finitas centradas baja como O(h^2) | El supuesto es falso para este esquema: el error baja como O(h) (min/max/where de HLLC lo hacen derivable solo a trozos) y una direccion aleatoria solo proyecta ~1/32 del gradiente, asi que el mejor error alcanzable se queda entre 1e-9 y ~6e-7 segun la direccion: margen insuficiente | Estudio de convergencia de la derivada direccional para h entre 1e-4 y 3e-7 en las dos variantes del esquema | El requisito se comprueba con el gradiente completo (norma) y con la direccion del gradiente; las direcciones aleatorias se documentan con cota 1e-5 |

## Avisos pendientes de comprobar
- Paso 1: comprobado con JAX real el 2026-12-02 (15 tests, jax 0.12.1, CPU).
- Paso 2: en el chat solo se pudo comprobar la parte de diferencias finitas
  (sin JAX no hay `jax.grad`). La comparacion AD vs DF de
  `tests/test_gradient.py` y `results/gradcheck.png` hay que ejecutarla y
  apuntar aqui los errores medidos.
- Solver de la Tarea 9: la equivalencia JAX = NumPy se comprobo en el chat
  ejecutando el codigo JAX sobre NumPy; falta confirmarla con JAX real
  (`tests/test_task9_solver.py`), igual que `vmap`.
- Paso 3: `jax.checkpoint` no existe en el sustituto NumPy, asi que en el chat
  solo se comprobo que la simulacion con checkpointing da el mismo resultado.
  Que el gradiente sea identico y que la memoria baje de verdad hay que
  medirlo con JAX real (`tests/test_checkpoint.py`, `results/cost.png`).
