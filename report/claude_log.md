# Registro de trabajo con Claude

| Fecha | Prompt (resumen) | Que produjo Claude | Error encontrado | Como se detecto | Arreglo |
|---|---|---|---|---|---|
| 2026-11-16 | Solver Euler 2D en JAX con tests (paso 1) | Test de orden 2 sobre mallas 16-32-64 con umbral 1.7 | El orden medido entre 32 y 64 es solo 1.77: esas mallas estan en regimen pre-asintotico (el limitador recorta los extremos) y el test pasaba por un margen minimo, sin demostrar orden 2 | Imprimiendo los errores L1 y los ordenes malla a malla en vez de fiarse de que el test pasaba | Mallas 32-64-128 (orden medido 1.91) y umbral 1.8 |
| 2026-12-01 | Que instalar en Ubuntu para ejecutar el repo | Lista de comandos (venv + pip + pytest) | Las instrucciones ignoraban que ROS 2 anade su `PYTHONPATH` a cada terminal: `pytest` intentaba cargar el plugin `launch_testing` de ROS y abortaba con `ModuleNotFoundError: osrf_pycommon` | Al ejecutar `pytest -q` en el entorno virtual | `unset PYTHONPATH` en la terminal de trabajo |
| 2026-12-02 | Paso 2: verificar el gradiente con diferencias finitas | El plan inicial (y `test_grad_smoke.py`) derivaba sobre el pulso de presion con gas en reposo y limitador van Leer | En ese estado el esquema NO es derivable: las pendientes valen exactamente 0 y van Leer/minmod tienen un pico ahi, asi que ninguna diferencia finita puede converger al valor de jax.grad. Tambien minmod falla en estados suaves (pico en \|a\| = \|b\|) | Comparando derivadas laterales hacia delante y hacia atras: su diferencia relativa se queda en ~0.1 al bajar h de 1e-4 a 1e-6 con van Leer, y cae como O(h) con un limitador suave | Limitador de van Albada (suave) para gradientes; verificacion en un estado suave generico; test que documenta el fallo |
| 2026-12-02 | Solver para la Tarea 15 ("JAX finite volume solver from Task 9") | Un solver sin separacion dimensional, sin `vmap` y sin version NumPy, presentado como "el solver de la tarea" | No se ajustaba a la letra del enunciado: la Tarea 7 pide esquema con separacion dimensional y la 9 pide `jit`, `vmap`, `lax.scan` y resultados JAX = NumPy a redondeo. Claude lo menciono solo de pasada | Releyendo el enunciado de las Tareas 7 y 9 y preguntando punto por punto si el solver lo cumplia | Opcion `scheme="split"` (Strang), `simulate_batch` con `vmap`, gemelo `numpy_reference.py` y tests de equivalencia |
| 2026-12-02 | Paso 2: test del requisito "error del gradiente < 1e-6" | Un test que exigia < 1e-6 en derivadas direccionales aleatorias, suponiendo que el error de las diferencias finitas centradas baja como O(h^2) | El supuesto es falso para este esquema: el error baja como O(h) (min/max/where de HLLC lo hacen derivable solo a trozos) y una direccion aleatoria solo proyecta ~1/32 del gradiente, asi que el mejor error alcanzable se queda entre 1e-9 y ~6e-7 segun la direccion: margen insuficiente | Estudio de convergencia de la derivada direccional para h entre 1e-4 y 3e-7 en las dos variantes del esquema | El requisito se comprueba con el gradiente completo (norma) y con la direccion del gradiente; las direcciones aleatorias se documentan con cota 1e-5 |
| 2026-12-02 | Paso 3: checkpointing del gradiente (`scan` anidado + `jax.checkpoint`) | `simulate_checkpointed` y, en su docstring, la prediccion de que la memoria O(sqrt(nsteps)) se paga con "aproximadamente una simulacion directa adicional" de tiempo | La medida lo desmiente: con checkpointing el gradiente no tarda mas sino MENOS, entre 0.6 y 1.0 simulaciones directas menos (5-10 % mas rapido) en los cuatro tamanos medidos. La prediccion contaba solo el recalculo y no el coste de escribir y leer los intermedios de todos los pasos | `results/cost.json` (n=64, 32-256 pasos, un proceso por configuracion): t_grad_ckpt / t_grad = 0.92, 0.94, 0.90, 0.95 | Docstring corregido con el dato medido; el informe usara los tiempos de `cost.json`, no la estimacion |
| 2026-12-02 | Paso 3: cuanto cuesta el gradiente frente a una simulacion | La prediccion de que `jax.grad` costaria entre 2 y 4 simulaciones directas (regla habitual del modo inverso) | La medida da 10.5-10.8 simulaciones (9.5-10.3 con checkpointing), unas 3 veces por encima del limite superior predicho. La regla 2-4 cuenta operaciones aritmeticas, no el trasiego de memoria de los intermedios de `lax.scan` | `results/cost.json`: t_grad / t_forward = 10.72, 10.54, 10.48, 10.82 para 32, 64, 128 y 256 pasos | Ninguna cifra de coste se da ya sin medir; el entregable de coste sale de `cost.json` |
| 2026-12-02 | Paso 4: plan de la optimizacion (problema A) | Un plan que usaba `cases.pressure_pulse` (gaussiana sin periodizar) en un dominio periodico, con partidas de centro hasta 0.3 y anchura hasta 0.16 | El pulso no es periodico: con centro 0.3 y anchura 0.16 queda un salto de presion en el borde del dominio, que el esquema ve como una discontinuidad que depende de los parametros que se optimizan | Revision del plan por la autora antes de escribir codigo | Caso nuevo `cases.periodic_pulse` (exp de cosenos, periodico y suave, tiende a la gaussiana); `test_periodic_pulse_*` comprueban la periodicidad y que el caso antiguo si tiene salto |
| 2026-12-02 | Paso 4: plan de la optimizacion (problema A) | Optimizar la anchura directamente y contar "anchura negativa" como partida no convergida | El pulso depende de anchura^2: w y -w son el mismo pulso, asi que el signo no es criterio de nada y la incognita tenia dos valores equivalentes | Revision del plan por la autora | Se optimiza log(anchura / 0.1); la amplitud, directa |
| 2026-12-02 | Paso 4: comparar van Albada y van Leer en el problema A (prediccion pedida antes de ejecutar) | Prediccion: "con van Leer la verificacion del gradiente quedara por encima de 1e-6" | Desmentida: el gradiente de los 4 parametros coincide con diferencias finitas a 7.9e-10 con van Leer (6.9e-10 con van Albada). Los parametros solo mueven la presion y la velocidad inicial es 0 para cualquier valor, asi que la perdida no cruza el pico del limitador al variarlos. Si se nota en la convergencia de las diferencias finitas: irregular con van Leer (2.0e-6 con h=1e-5), O(h^2) limpio con van Albada | `results/opt_params.json`, campo `gradcheck` de cada limitador | Ninguno en el codigo; la segunda mitad de la prediccion (misma convergencia de Adam) si se cumplio: 1 % en la iteracion 80 (van Leer) y 81 (van Albada) |
| 2026-12-02 | Paso 4, problema B: informar de la perdida y del error de la densidad recuperada | Un primer resumen hecho solo con los valores de la ultima iteracion, del que salia que la ejecucion con suavidad "tiene mas perdida (2.2e-6) pero menos error (1.7e-4)" que la principal | Enganoso: la iteracion 1000 de la ejecucion regularizada cae en medio de un salto de la perdida (x2.4 por iteracion desde la 990). Antes del salto tenia MENOS perdida (7.0e-9, iteracion 979) y mucho menos error (1.5e-5, iteracion 987) que la principal. La ejecucion principal tiene otro salto (x5.1 en la iteracion 869), del que se recupera | Al mirar `results/opt_field.png` y `opt_field_reg.png` en vez de fiarse de los numeros finales | `opt_field.json` guarda final, minimo e iteracion del minimo y el mayor salto; ejecucion de diagnostico con lr = 0.003, sin saltos (mayor cociente entre iteraciones 0.998). La causa (paso constante de Adam cerca del minimo) es una hipotesis compatible con ese diagnostico, no esta demostrada |
| 2026-12-02 | Paso 4, problema B: explicar por que perdida y error de la densidad no bajan a la vez | Explicacion dada en el plan: "el esquema disipa las escalas cercanas al tamano de celda, asi que la perdida casi no las ve" | Solo a medias: un modo de Fourier puro de escala de malla se ve entre 8 y 34 veces menos que uno de gran escala, lo que no basta para explicar que el error que queda se vea 4500 veces menos (2.1e-5 frente a 9.8e-2 de perdida por unidad de energia). Lo que queda no son modos puros sino combinaciones: el hessiano tiene numero de condicion 6.4e5 y el 97.7 % del error esta en sus 73 direcciones menos visibles (de 1024), que son de escala de malla (99.98 % de su energia en longitudes de onda <= 4 celdas) | `mode_sensitivity` y `hessian_spectrum` en `results/opt_field.json` | La explicacion del informe se apoya en el espectro del hessiano, no en la disipacion modo a modo |
| 2026-12-02 | Paso 4: 8 partidas en paralelo con `jax.vmap` | Se presento `vmap` como la forma de lanzar las 8 optimizaciones "en paralelo" | En CPU no ahorra casi nada: 465 s las 8 juntas frente a 74 s una sola (8 x 74 = 592 s, solo 1.27 veces mas rapido) | Cronometrando las dos ejecuciones | Ninguno; se anota para no prometer en el informe una aceleracion que no hay en esta maquina |
| 2026-12-02 | Paso 4, ajuste: Adam con paso decreciente (`optax.cosine_decay_schedule`) en el problema B | Al dar el resultado con paso constante se atribuyeron los saltos de la perdida al paso constante "como hipotesis", y se dio a entender que un paso decreciente seria una mejora sin mas | Media verdad: los saltos SI desaparecen (mayor subida entre iteraciones 1.01, frente a 5.1 y 2.4), pero la ejecucion sin regularizar acaba PEOR con el mismo numero de iteraciones: perdida 2.4e-7 frente a 2.7e-8 y error L2 de la densidad 2.3e-3 frente a 1.1e-3, porque el paso medio es la mitad. Solo la ejecucion con suavidad mejora (1.5e-4 frente a 1.7e-4 al final) | `results/opt_field.json`: bloques `main`/`regularized` (coseno) frente a `constant_lr` | Coseno como configuracion principal (historial sin saltos, el valor final es representativo); las ejecuciones de paso constante se conservan en el JSON y en `opt_field_reg.png` para comparar |
| 2026-12-02 | Paso 5: notebook de entrega que se ejecute en menos de 5 minutos con `QUICK = True` | Una primera version con una estimacion previa de ~250 s | La estimacion era falsa: tardo 5 min 23 s (318 s). Lo que domina no son las simulaciones sino las compilaciones de JAX (10-20 s por cada `jit` de un gradiente), que la estimacion contaba a la baja | `jupyter nbconvert --execute` con el tiempo por celda | Se quitaron compilaciones repetidas (reutilizar el gradiente ya calculado, la partida nominal de A como fila 0 del lote de `vmap`, la ejecucion con suavidad de B y la comparacion A/B leidas de `results/` en modo rapido): 4 min 4 s medidos |
| 2026-12-02 | Paso 5: textos que comentan cada figura y cada numero del notebook | Comentarios escritos ANTES de ver la salida: "la deriva de conservacion es ~1e-15", "en el estado suave la curva de error del gradiente tiene forma de V", "el 90 % del error esta en direcciones con autovalor < 1e-3 del maximo" | Tres afirmaciones no coincidian con lo que el propio notebook imprimia: la deriva es 1e-13 (1e-16 relativa); la curva del estado suave es irregular (derivable a trozos por HLLC), con un minimo optimista; y en la malla rapida de 16 x 16 no hay ningun autovalor por debajo de ese umbral (condicion 8e2, no 6e5) | Leyendo la salida y las figuras del notebook ejecutado, celda a celda | Textos corregidos; la metrica del hessiano pasa a ser "el 10 % de direcciones menos visibles", valida en las dos mallas |

## Comprobaciones con JAX real (2026-12-02, jax 0.12.1, CPU)
- 54 tests pasan con
  `env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q`.
  Esto cierra los avisos que quedaban de los pasos 2 y 3 y del solver de la
  Tarea 9 (JAX = NumPy con rtol = atol = 1e-11, `vmap`, gradiente con
  checkpointing identico al normal con rtol 1e-10).
- `scheme="split"` (Strang) es ahora el valor por defecto de `simulate`,
  `simulate_checkpointed`, `numpy_reference.simulate`, `build_problem`,
  `run_sod` y `run_density_wave`. La simetria x <-> y deja de ser exacta:
  asimetria en densidad 1.1e-4 (n=32) y 4.1e-5 (n=64). Los tests de simetria
  exacta fijan `scheme="unsplit"`; uno nuevo comprueba que la del separado
  baja al refinar. `sod.png`, `convergence.*` y `pulse.png` regenerados con
  split (orden van Leer: 1.46, 1.78, 1.91).

### Gradiente AD frente a diferencias finitas (`results/gradcheck.txt`, n=16, t=0.1)
- Requisito (< 1e-6), gradiente completo, estado suave + van Albada:
  error relativo 8.50e-08 (split) y 5.21e-09 (unsplit).
- Derivada direccional (semilla 0, split), mejor error al variar h:

| Estado | van Albada | van Leer | minmod |
|---|---|---|---|
| suave | 4.84e-11 | 1.98e-09 | 2.11e-08 |
| gas en reposo + pulso | 1.61e-09 | 9.24e-03 | 1.64e-03 |

### Coste del gradiente (`results/cost.json`, n=64, van Albada, split)
Tiempo de ejecucion (mediana de 3, sin compilacion) y memoria pico por encima
de la base del proceso (1239 MB):

| Pasos | Simulacion (s) | grad (s) | grad + ckpt (s) | grad / sim | ckpt / sim | Mem. grad (MB) | Mem. ckpt (MB) |
|---|---|---|---|---|---|---|---|
| 32 | 0.0267 | 0.287 | 0.264 | 10.7 | 9.9 | +0 | +0 |
| 64 | 0.0537 | 0.566 | 0.535 | 10.5 | 10.0 | +520 | +0 |
| 128 | 0.1071 | 1.123 | 1.015 | 10.5 | 9.5 | +1786 | +0 |
| 256 | 0.2120 | 2.294 | 2.175 | 10.8 | 10.3 | +4294 | +0 |

- "+0" significa que no se supera el pico base de 1239 MB, no que el consumo
  sea nulo: la medida (ru_maxrss) no resuelve por debajo de ese umbral. Por
  eso el gradiente sin checkpointing tampoco se ve con 32 pasos.
- Compilacion: 1.2 s la simulacion, 10.4-10.6 s el gradiente, 11.4-15.3 s el
  gradiente con checkpointing.

### Paso 4, problema A (`results/opt_params.json`, `results/opt_multistart.json`)
Malla 32 x 32, T = 0.2 (62 pasos, CFL final 0.28), split, Adam lr = 0.02, 400 iteraciones.
- Gradiente (4 componentes) frente a diferencias finitas centradas en la
  partida: 6.9e-10 (van Albada), 7.9e-10 (van Leer). Requisito < 1e-6.
- Partida del enunciado, van Albada: perdida 1 -> 2.8e-19; los 4 parametros a
  menos del 1 % desde la iteracion 81; error escalado final 8.1e-11.
- Lo mismo con van Leer: perdida 1 -> 9.4e-19; 1 % desde la iteracion 80;
  error final 6.1e-10. No se aprecia diferencia de convergencia.
- 8 partidas (semillas 0-7, `vmap`, con checkpointing): convergen 8 de 8 con el
  criterio del 1 %; peor error escalado final 7.7e-9. Tiempo: 465 s las 8
  juntas frente a 74 s una sola: en CPU `vmap` no acelera (6.3 veces el coste
  de una para 8 optimizaciones).
- Tests rapidos a 16 x 16 con anchura verdadera 0.20 (3.2 celdas): pasan con
  las cotas fijadas antes de ejecutar (1 %, perdida < 1e-6 de la inicial).

### Paso 4, problema B (`results/opt_field.json`)
Malla 32 x 32 (1024 incognitas), T = 0.1 (39 pasos, CFL final 0.30), van Albada,
split, Adam con paso coseno de 0.01 a 0 en 1000 iteraciones, partida rho = 1.
Sin checkpointing (39 pasos no lo justifican).

| Ejecucion | Perdida final | Error L2 de rho0: inicio -> final | Error maximo final | Mayor subida entre iteraciones |
|---|---|---|---|---|
| coseno, sin regularizar (principal) | 2.4e-7 | 9.95e-2 -> 2.34e-3 | 1.5e-2 | x1.01 (it. 23) |
| coseno, suavidad peso 0.1 | 1.0e-8 | 9.95e-2 -> 1.52e-4 | 1.9e-3 | x1.01 (it. 23) |
| constante, sin regularizar | 2.7e-8 | 9.95e-2 -> 1.10e-3 | 7.7e-3 | x5.1 (it. 869) |
| constante, suavidad peso 0.1 | 2.2e-6 (minimo 7.0e-9, it. 979) | 9.95e-2 -> 1.74e-4 (minimo 1.47e-5, it. 987) | 2.6e-3 | x2.4 (it. 995) |

- Con paso coseno no hay saltos: perdida y error decrecen de forma monotona
  salvo una oscilacion del 1 % en la iteracion 23.
- Principal: la perdida baja 6.6 ordenes de magnitud y el error de la densidad
  42 veces. El 99.5 % de la energia del error final esta en longitudes de onda
  <= 4 celdas; el error inicial estaba entero en la escala del dominio.
- Hessiano en la solucion: autovalores entre 2.8e-7 y 0.18 (condicion 6.4e5);
  los 73 autovalores por debajo de 1e-4 contienen el 91.5 % del error final
  (97.7 % en la ejecucion de paso constante).
- El modelo cuadratico predice una perdida de 3.0e-6 para el error final; la
  real es 2.4e-7 (12 veces menos): el error no es pequeno frente a la escala
  sqrt(eps) = 1e-4 del limitador, asi que la aproximacion cuadratica es solo
  orientativa.
- Tests rapidos a 16 x 16, 200 iteraciones: pasan con las cotas fijadas antes
  del cambio de paso (no se han tocado).

### Coste de un gradiente (`results/opt_cost.json`, malla 32 x 32, mediana de 5)
| Problema | Incognitas | Pasos | Tiempo (ms) | ms por paso |
|---|---|---|---|---|
| A | 4 | 39 | 117.5 | 3.01 |
| B | 1024 | 39 | 123.5 | 3.17 |
| A (T = 0.2) | 4 | 62 | 186.5 | 3.01 |

Con 256 veces mas incognitas el gradiente tarda un 5 % mas (1.5 % en la medida
anterior: la diferencia entre A y B es del orden del ruido de la medida).

### Predicciones del plan del paso 4
Cumplidas: gradiente de A < 1e-6 (6.9e-10); A recupera los parametros en 400
iteraciones; convergen 6-8 de las 8 partidas (8); la perdida de B baja al menos
4 ordenes (7.6 con paso constante, 6.6 con coseno); el error de la densidad baja mucho menos que la perdida; el
tiempo del gradiente de A y B difiere menos de un 20 % (1.5 % y 5 %); van Leer
converge igual que van Albada. No cumplida: la del gradiente con van Leer
(entrada de la tabla).

### Paso 5, notebook (`notebooks/tarea15.ipynb`)
- `QUICK = True`: `jupyter nbconvert --execute` sin errores en 4 min 4 s (240 s
  medidos dentro del notebook; 23 celdas de codigo). Mallas de 16 x 16 en las
  optimizaciones; los numeros de la configuracion completa se leen de `results/`.
- `QUICK = False`: ejecutado una vez sin errores en 22 min 31 s. Reproduce los
  numeros del informe: gradiente completo 8.50e-08; A: gradiente 6.9e-10,
  perdida 2.8e-19, 1 % en la iteracion 81 (van Leer 80), 8 de 8 partidas; B:
  perdida 2.40e-07 y error 2.34e-03 (1.03e-08 y 1.52e-04 con suavidad);
  condicion del hessiano 6.4e5. Los tiempos varian entre ejecuciones:
  gradiente / simulacion 10.7-11.9 (10.5-10.8 en `cost.json`), B / A = 1.08.
- Dato nuevo: la optimizacion nominal de A dentro del lote (`vmap` +
  checkpointing) coincide con la individual sin checkpointing a 8.9e-16 en todo
  el historial de parametros.
- La ejecucion con `QUICK = False` se hizo antes de los ultimos retoques de
  texto (solo celdas de texto); el codigo de las celdas no cambio despues.
