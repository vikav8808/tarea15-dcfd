# Registro de trabajo con Claude

Revisión: repaso posterior del trabajo, también con ayuda de Claude; sus observaciones se contrastaron con medidas.

Nota sobre las fechas: las filas del 2026-11-16 y del 2026-12-01 corresponden a trabajo hecho en el chat antes de crear el repositorio (primer commit, `4368ebd`, del 2026-12-02); por eso son anteriores al historial de git y no tienen commit asociado.

Tests a 2026-12-03: 104 (`pytest --collect-only`); a 2026-12-05: 111. Las cifras de tests de las secciones fechadas (54, 70) son las de ese dia.

| Fecha | Prompt (resumen) | Que produjo Claude | Error encontrado | Como se detecto | Arreglo |
|---|---|---|---|---|---|
| 2026-11-16 | Solver Euler 2D en JAX con tests (paso 1) | Test de orden 2 sobre mallas 16-32-64 con umbral 1.7 | El orden medido entre 32 y 64 es solo 1.77: esas mallas estan en regimen pre-asintotico (el limitador recorta los extremos) y el test pasaba por un margen minimo, sin demostrar orden 2 | Imprimiendo los errores L1 y los ordenes malla a malla en vez de fiarse de que el test pasaba | Mallas 32-64-128 (orden medido 1.91) y umbral 1.8 |
| 2026-12-01 | Que instalar en Ubuntu para ejecutar el repo | Lista de comandos (venv + pip + pytest) | Las instrucciones ignoraban que ROS 2 anade su `PYTHONPATH` a cada terminal: `pytest` intentaba cargar el plugin `launch_testing` de ROS y abortaba con `ModuleNotFoundError: osrf_pycommon` | Al ejecutar `pytest -q` en el entorno virtual | `unset PYTHONPATH` en la terminal de trabajo |
| 2026-12-02 | Paso 2: verificar el gradiente con diferencias finitas | El plan inicial (y `test_grad_smoke.py`) derivaba sobre el pulso de presion con gas en reposo y limitador van Leer | En ese estado el esquema NO es derivable: las pendientes valen exactamente 0 y van Leer/minmod tienen un pico ahi, asi que ninguna diferencia finita puede converger al valor de jax.grad. Tambien minmod falla en estados suaves (pico en \|a\| = \|b\|) | Comparando derivadas laterales hacia delante y hacia atras: su diferencia relativa se queda en ~0.1 al bajar h de 1e-4 a 1e-6 con van Leer, y cae como O(h) con un limitador suave | Limitador de van Albada (suave) para gradientes; verificacion en un estado suave generico; test que documenta el fallo |
| 2026-12-02 | Solver para la Tarea 15 ("JAX finite volume solver from Task 9") | Un solver sin separacion dimensional, sin `vmap` y sin version NumPy, presentado como "el solver de la tarea" | No se ajustaba a la letra del enunciado: la Tarea 7 pide esquema con separacion dimensional y la 9 pide `jit`, `vmap`, `lax.scan` y resultados JAX = NumPy a redondeo. Claude lo menciono solo de pasada | Releyendo el enunciado de las Tareas 7 y 9 y preguntando punto por punto si el solver lo cumplia | Opcion `scheme="split"` (Strang), `simulate_batch` con `vmap`, gemelo `numpy_reference.py` y tests de equivalencia |
| 2026-12-02 | Paso 2: test del requisito "error del gradiente < 1e-6" | Un test que exigia < 1e-6 en derivadas direccionales aleatorias, suponiendo que el error de las diferencias finitas centradas baja como O(h^2) | El supuesto es falso para este esquema (min/max/where de HLLC lo hacen derivable solo a trozos). [Corregido el 2026-12-03: aqui se escribio que el error "baja como O(h)", y eso no es lo medido. Lo medido es una meseta mientras h es mayor que la distancia al cambio de rama mas cercano y una caida brusca por debajo; ver la entrada del 2026-12-03 y `results/gradcheck.json`.] Ademas, una direccion aleatoria solo proyecta ~1/32 del gradiente, asi que el mejor error alcanzable se queda entre 1e-9 y ~6e-7 segun la direccion: margen insuficiente | Estudio de convergencia de la derivada direccional para h entre 1e-4 y 3e-7 en las dos variantes del esquema | El requisito se comprueba con el gradiente completo (norma) y con la direccion del gradiente; las direcciones aleatorias se documentan con cota 1e-5 |
| 2026-12-02 | Paso 3: checkpointing del gradiente (`scan` anidado + `jax.checkpoint`) | `simulate_checkpointed` y, en su docstring, la prediccion de que la memoria O(sqrt(nsteps)) se paga con "aproximadamente una simulacion directa adicional" de tiempo | La medida lo desmiente: con checkpointing el gradiente no tarda mas sino MENOS, entre 0.6 y 1.0 simulaciones directas menos (5-10 % mas rapido) en los cuatro tamanos medidos. La prediccion contaba solo el recalculo y no el coste de escribir y leer los intermedios de todos los pasos | `results/cost.json` (n=64, 32-256 pasos, un proceso por configuracion): t_grad_ckpt / t_grad = 0.92, 0.94, 0.90, 0.95 | Docstring corregido con el dato medido; el informe usara los tiempos de `cost.json`, no la estimacion |
| 2026-12-02 | Paso 3: cuanto cuesta el gradiente frente a una simulacion | La prediccion de que `jax.grad` costaria entre 2 y 4 simulaciones directas (regla habitual del modo inverso) | La medida da 10.5-10.8 simulaciones (9.5-10.3 con checkpointing), unas 3 veces por encima del limite superior predicho. La regla 2-4 cuenta operaciones aritmeticas, no el trasiego de memoria de los intermedios de `lax.scan` | `results/cost.json`: t_grad / t_forward = 10.72, 10.54, 10.48, 10.82 para 32, 64, 128 y 256 pasos | Ninguna cifra de coste se da ya sin medir; el entregable de coste sale de `cost.json` |
| 2026-12-02 | Paso 4: plan de la optimizacion (problema A) | Un plan que usaba `cases.pressure_pulse` (gaussiana sin periodizar) en un dominio periodico, con partidas de centro hasta 0.3 y anchura hasta 0.16 | El pulso no es periodico: con centro 0.3 y anchura 0.16 queda un salto de presion en el borde del dominio, que el esquema ve como una discontinuidad que depende de los parametros que se optimizan | Revision del plan antes de escribir codigo | Caso nuevo `cases.periodic_pulse` (exp de cosenos, periodico y suave, tiende a la gaussiana); `test_periodic_pulse_*` comprueban la periodicidad y que el caso antiguo si tiene salto |
| 2026-12-02 | Paso 4: plan de la optimizacion (problema A) | Optimizar la anchura directamente y contar "anchura negativa" como partida no convergida | El pulso depende de anchura^2: w y -w son el mismo pulso, asi que el signo no es criterio de nada y la incognita tenia dos valores equivalentes | Revision del plan | Se optimiza log(anchura / 0.1); la amplitud, directa |
| 2026-12-02 | Paso 4: comparar van Albada y van Leer en el problema A (prediccion pedida antes de ejecutar) | Prediccion: "con van Leer la verificacion del gradiente quedara por encima de 1e-6" | Desmentida: el gradiente de los 4 parametros coincide con diferencias finitas a 7.9e-10 con van Leer (6.9e-10 con van Albada). Los parametros solo mueven la presion y la velocidad inicial es 0 para cualquier valor, asi que la perdida no cruza el pico del limitador al variarlos. Si se nota en la convergencia de las diferencias finitas: irregular con van Leer (2.0e-6 con h=1e-5), O(h^2) limpio con van Albada | `results/opt_params.json`, campo `gradcheck` de cada limitador | Ninguno en el codigo; la segunda mitad de la prediccion (misma convergencia de Adam) si se cumplio: 1 % en la iteracion 80 (van Leer) y 81 (van Albada) |
| 2026-12-02 | Paso 4, problema B: informar de la perdida y del error de la densidad recuperada | Un primer resumen hecho solo con los valores de la ultima iteracion, del que salia que la ejecucion con suavidad "tiene mas perdida (2.2e-6) pero menos error (1.7e-4)" que la principal | Enganoso: la iteracion 1000 de la ejecucion regularizada cae en medio de un salto de la perdida (x2.4 por iteracion desde la 990). Antes del salto tenia MENOS perdida (7.0e-9, iteracion 979) y mucho menos error (1.5e-5, iteracion 987) que la principal. La ejecucion principal tiene otro salto (x5.1 en la iteracion 869), del que se recupera | Al mirar `results/opt_field.png` y `opt_field_reg.png` en vez de fiarse de los numeros finales | `opt_field.json` guarda final, minimo e iteracion del minimo y el mayor salto; ejecucion de diagnostico con lr = 0.003, sin saltos (mayor cociente entre iteraciones 0.998). La causa (paso constante de Adam cerca del minimo) es una hipotesis compatible con ese diagnostico, no esta demostrada |
| 2026-12-02 | Paso 4, problema B: explicar por que perdida y error de la densidad no bajan a la vez | Explicacion dada en el plan: "el esquema disipa las escalas cercanas al tamano de celda, asi que la perdida casi no las ve" | Solo a medias: un modo de Fourier puro de escala de malla se ve entre 8 y 34 veces menos que uno de gran escala, lo que no basta para explicar que el error que queda se vea 4500 veces menos (2.1e-5 frente a 9.8e-2 de perdida por unidad de energia). Lo que queda no son modos puros sino combinaciones: el hessiano tiene numero de condicion 6.4e5 y el 97.7 % del error esta en sus 73 direcciones menos visibles (de 1024), que son de escala de malla (99.98 % de su energia en longitudes de onda <= 4 celdas) | `mode_sensitivity` y `hessian_spectrum` en `results/opt_field.json` | La explicacion del informe se apoya en el espectro del hessiano, no en la disipacion modo a modo |
| 2026-12-02 | Paso 4: 8 partidas en paralelo con `jax.vmap` | Se presento `vmap` como la forma de lanzar las 8 optimizaciones "en paralelo" | En CPU no ahorra casi nada: 465 s las 8 juntas frente a 74 s una sola (8 x 74 = 592 s, solo 1.27 veces mas rapido) | Cronometrando las dos ejecuciones | Ninguno; se anota para no prometer en el informe una aceleracion que no hay en esta maquina |
| 2026-12-02 | Paso 4, ajuste: Adam con paso decreciente (`optax.cosine_decay_schedule`) en el problema B | Al dar el resultado con paso constante se atribuyeron los saltos de la perdida al paso constante "como hipotesis", y se dio a entender que un paso decreciente seria una mejora sin mas | Media verdad: los saltos SI desaparecen (mayor subida entre iteraciones 1.01, frente a 5.1 y 2.4), pero la ejecucion sin regularizar acaba PEOR con el mismo numero de iteraciones: perdida 2.4e-7 frente a 2.7e-8 y error L2 de la densidad 2.3e-3 frente a 1.1e-3, porque el paso medio es la mitad. Solo la ejecucion con suavidad mejora (1.5e-4 frente a 1.7e-4 al final) | `results/opt_field.json`: bloques `main`/`regularized` (coseno) frente a `constant_lr` | Coseno como configuracion principal (historial sin saltos, el valor final es representativo); las ejecuciones de paso constante se conservan en el JSON y en `opt_field_reg.png` para comparar |
| 2026-12-02 | Paso 5: notebook de entrega que se ejecute en menos de 5 minutos con `QUICK = True` | Una primera version con una estimacion previa de ~250 s | La estimacion era falsa: tardo 5 min 23 s (318 s). Lo que domina no son las simulaciones sino las compilaciones de JAX (10-20 s por cada `jit` de un gradiente), que la estimacion contaba a la baja | `jupyter nbconvert --execute` con el tiempo por celda | Se quitaron compilaciones repetidas (reutilizar el gradiente ya calculado, la partida nominal de A como fila 0 del lote de `vmap`, la ejecucion con suavidad de B y la comparacion A/B leidas de `results/` en modo rapido): 4 min 4 s medidos |
| 2026-12-02 | Paso 5: textos que comentan cada figura y cada numero del notebook | Comentarios escritos ANTES de ver la salida: "la deriva de conservacion es ~1e-15", "en el estado suave la curva de error del gradiente tiene forma de V", "el 90 % del error esta en direcciones con autovalor < 1e-3 del maximo" | Tres afirmaciones no coincidian con lo que el propio notebook imprimia: la deriva es 1e-13 (1e-16 relativa); la curva del estado suave es irregular (derivable a trozos por HLLC), con un minimo optimista; y en la malla rapida de 16 x 16 no hay ningun autovalor por debajo de ese umbral (condicion 8e2, no 6e5) | Leyendo la salida y las figuras del notebook ejecutado, celda a celda | Textos corregidos; la metrica del hessiano pasa a ser "el 10 % de direcciones menos visibles", valida en las dos mallas |
| 2026-12-02 | Paso 3: medir el coste en memoria del gradiente (`src/dcfd/cost.py`, codigo escrito en el chat) | Una medida basada en `resource.getrusage(...).ru_maxrss`, con cada configuracion en un proceso nuevo "para que el pico no se arrastre" | Error del codigo: en Linux `ru_maxrss` se hereda del proceso padre a traves de fork/exec. La "memoria base" (1239.4921875 MB) no era la del proceso medido sino la de `run_all.py`, y tapaba todo lo que quedara por debajo: de ahi salieron las frases "el checkpointing no supera la base" y "+0 MB", que no median nada. La memoria del gradiente normal tambien estaba mal (+520 MB con 64 pasos; real 1272 MB) | La base era identica al byte en los doce procesos independientes de `cost.json`. Comprobado despues con un padre que reserva 0, 400 y 1200 MB: el hijo da `ru_maxrss` = 12, 412 y 1212 MB y `VmHWM` = 9.6 MB en los tres casos | Medida con `VmHWM` de `/proc/self/status`, mas la memoria anadida por las llamadas ya compiladas (reiniciando el pico con `/proc/self/clear_refs`); `tests/test_cost.py` reproduce el fallo (hijo: VmHWM 151 MB, ru_maxrss 1663 MB con un padre de 1.5 GB); barrido repetido y ampliado hasta 2048 pasos |
| 2026-12-02 | Repetir el barrido de coste con la medida corregida | Un primer barrido nuevo cuyos tiempos salian hasta un 60 % mas lentos y con mucha dispersion, que Claude estuvo a punto de guardar como resultado | El portatil estaba funcionando con bateria (y se enchufo a mitad del barrido): los tiempos no eran comparables entre si ni con los anteriores. La memoria no cambiaba | Al comparar con los tiempos de la tarde (0.29 s frente a 0.43-0.60 s el mismo gradiente) y mirar `/sys/class/power_supply` | Barrido repetido entero con el equipo enchufado; cada medida guarda `on_ac_power` |
| 2026-12-02 | Explicaciones causales del notebook (revision pregunta a pregunta) | Frases dadas como hechos: "el gradiente cuesta 10 simulaciones por escribir y leer los intermedios", "el checkpointing es mas rapido porque maneja menos memoria", "solo se cumple 1e-6 si el limitador es suave", "el error esta en los modos que el esquema disipa" | Ninguna estaba medida: las dos primeras son hipotesis; la tercera es falsa tal como esta escrita (van Leer y minmod cumplen 1e-6 en el estado suave); la cuarta contradice el propio dato de `mode_sensitivity` (factor 8-34 de un efecto de 2300) | Preguntando por la medida que respalda cada frase | En la seccion de coste del notebook ya no se afirma ninguna causa sin medida. El resto de frases (limitador, disipacion, condicionamiento "al refinar") sigue pendiente de corregir |
| 2026-12-03 | Paso 4, problema B: espectro del hessiano (`hessian_spectrum`), detectado en la revision | Una funcion que devolvia los autovalores de J^T J / norma y los llamaba "hessiano de la perdida" | Factor 2: como L = r.r / norma, el hessiano en la solucion es 2 J^T J / norma. Los autovalores citados (2.8e-7 a 0.18) eran la mitad de los verdaderos (5.7e-7 a 0.37). La frase "L ~ dq^T H dq" solo era cierta con la matriz que se calculaba, no con el hessiano; el numero de condicion (6.4e5) y la prediccion del modelo cuadratico (3.0e-6) no cambian | Revision; confirmado derivando el factor y comparando con `jax.hessian` en malla 8 x 8 (diferencia maxima 5.8e-15 relativa con el factor 2) | `hessian_spectrum` devuelve 2 J^T J / norma; `quadratic_model` = (1/2) dq^T H dq; tests `test_hessian_spectrum_matches_jax_hessian` y `test_quadratic_model_is_half_dq_H_dq`; el espectro pasa a `results/opt_hessian.json` (parte `opt_hessian` de `run_all.py`) |
| 2026-12-03 | Plan de la correccion del hessiano: umbral de "autovalor pequeno" relativo al maximo | Claude propuso "lambda < 5.6e-4 lambda_max, el mismo conjunto de 73" | Afirmado sin calcular: 1e-4 / 0.1828 = 5.47e-4, no 5.6e-4, y hay un autovalor en 5.52e-4 lambda_max. Con 5.6e-4 son 74 autovalores y el 91.8 % del error, no 73 y el 91.5 % | Al calcular el espectro de 32 x 32 antes de hacer el commit | Se descarta ese umbral (elegido para reproducir un recuento). Criterio nuevo, fijado en la revision sin mirar el resultado: 1e-3 lambda_max como principal y tabla con 1e-2, 1e-3 y 1e-4 |
| 2026-12-03 | Problema B: criterio de "direccion poco visible" del hessiano | Hasta ahora, umbral absoluto "autovalor < 1e-4" (sobre J^T J / norma), del que salian "73 autovalores con el 91.5 % del error" | No es un error de calculo sino de criterio: un umbral absoluto depende de la normalizacion de la perdida (con el factor 2 corregido el mismo numero 1e-4 selecciona otro conjunto) y se eligio despues de ver el espectro. Ademas, una sola cifra oculta cuanto depende del corte: la fraccion va del 54 % al 99 % | Al corregir el factor 2 del hessiano | Umbral relativo a lambda_max (`LOW_EIG_REL = 1e-3`) y tabla de tres umbrales en `results/opt_hessian.json` y en el notebook: 1e-2 -> 229 autovalores, 99.0 %; 1e-3 -> 93, 94.6 %; 1e-4 -> 30, 53.8 % |
| 2026-12-03 | Revision: el requisito < 1e-6 se informaba con el mejor h | `full_gradient_error` devolvia el minimo sobre h = (1e-6, 1e-7) y los tests y el log citaban "mejor error" (8.50e-08; 4.84e-11 en una curva con vecinos de 2.6e-7 y 4.4e-9) | Seleccion a posteriori: el minimo de una curva irregular no es el error de la verificacion. Afectaba a `test_gradient.py`, `test_optimize.py`, `run_all.py`, el notebook y este log | Revision | Ningun minimo sobre h: tabla completa por h en `results/gradcheck.json` y tests que exigen la cota en todos los h de un conjunto fijo |
| 2026-12-03 | Fijar de antemano el h de la verificacion | Claude propuso h = eps^(1/3) ~ 6.1e-6, "optimo de la diferencia centrada" | El criterio supone error de truncamiento O(h^2), que este esquema no tiene (y este log ya decia el 2026-12-02 que es derivable solo a trozos). Con ese h el gradiente completo NO cumple el requisito: 2.02e-6 (split) y 1.89e-6 (unsplit) | Al calcular la tabla por h antes de tocar los tests | Se conserva el dato en la tabla y en `test_full_gradient_at_cube_root_eps_fails_in_a_few_components`. Medido con `dcfd.branches`: en ese h el 99.98 % (split) y el 100.00 % (unsplit) del error al cuadrado esta en las 80 y 47 incognitas (de 1024) que tienen un cambio de rama del min/max de las velocidades de Davis a menos de h; mediana del error del resto, 5e-11 de la norma del gradiente |
| 2026-12-03 | Regla propuesta en la revision para el h del requisito: "h menor que la distancia medida a la rama mas cercana" | Claude la aplico y propuso h = 3.16e-8 | Error de la revision: la regla no es aplicable. La rama mas cercana esta a 7.7e-8 (split), y por debajo de ~1e-7 domina el redondeo (el error crece como 1 / h: 8.5e-8, 2.7e-7, 5.7e-7, 8.2e-7 para h = 1e-7, 3.16e-8, 1.49e-8, 1e-8). Ademas la distancia minima depende del estado y de la malla | Tabla por h hasta 3.16e-9 | Regla retirada. Requisito: gradiente completo < 1e-6 en h = 1e-6, 3.16e-7 y 1e-7 (split y unsplit). Estos h se eligieron DESPUES de ver los datos; la razon es la estructura medida (ramas por encima de ~1e-6, redondeo por debajo de ~1e-7). 3.16e-8 y sqrt(eps) quedan solo en la tabla |
| 2026-12-03 | Prediccion antes de medir: "los problemas A y B cumplen < 1e-6 en los tres h" | Prediccion de Claude | Fallo en B: la derivada direccional del test (16 x 16, direccion aleatoria) da 7.0e-8, 2.6e-7 y 1.01e-6 en h = 1e-6, 3.16e-7 y 1e-7. A si cumple (<= 5.9e-9 a 16 x 16; <= 3.5e-9 a 32 x 32 con los dos limitadores) | Midiendo antes de cambiar el test | Medido: es redondeo. La direccion del test solo ve el 0.6 % del gradiente (derivada 8.5e-3 frente a norma 1.32), el suelo eps L / (h \|derivada\|) vale 3e-7 en h = 1e-7 y el error cambia de signo y tamano de forma erratica entre h vecinos (-5.0e-7, +1.0e-6, -1.1e-6, +6.8e-7). En la direccion del gradiente el error es <= 1.7e-9 en todo el intervalo. Cambio de criterio tras la revision (2026-12-03): `test_b_gradient_matches_finite_differences` exigia < 1e-6 en el MEJOR de tres h con una direccion aleatoria; ahora exige, en todos los h de 1e-5 a 1e-7, < 1e-6 a lo largo del gradiente y < 1e-5 en la direccion aleatoria (el mismo convenio que en `test_gradient.py`). La justificacion es la medida anterior: esa direccion solo ve el 0.6 % del gradiente |
| 2026-12-03 | Predicciones antes de medir el gradiente COMPLETO con los tres limitadores (suave y reposo, h = 1e-6, 3.16e-7, 1e-7) | Predicciones de Claude: (a) suave: van Albada cumple, van Leer cumple con menos margen, minmod falla en algun h; (b) reposo: van Albada cumple, van Leer y minmod entre 1e-3 y 1e-1 | Fallan tres: van Leer en el estado suave NO cumple en h = 1e-6 (4.3e-5; si en 3.16e-7 y 1e-7); van Albada en reposo NO cumple en h = 1e-6 (1.62e-6; si en los otros dos, 1.7e-7); van Leer en reposo queda en 0.17-0.21, por encima del intervalo predicho. Aciertos: van Albada suave, minmod suave (falla en 1e-6 y 3.16e-7, cumple en 1e-7) y minmod en reposo (0.06-0.08) | `results/gradcheck_limiters.json` | Ninguno en el codigo. Los textos del notebook sobre el limitador se reescribiran con esta tabla. La causa del 1.62e-6 de van Albada en reposo no se ha medido: ahi el error NO esta concentrado (las 20 peores incognitas llevan el 31 % del error al cuadrado, frente al 100 % en el estado suave) |
| 2026-12-03 | Predicciones antes de medir el caso largo (32 x 32, cientos de pasos) | Predicciones de Claude: (a) gradiente con y sin checkpointing iguales a mejor que 1e-10; (b) la derivada direccional cumple 1e-6 en h = 3.16e-7 y 1e-7; (c) en h = 1e-6 se cruzan "decenas de veces" mas ramas que en el caso corto | (a) cumplida: son identicos bit a bit. (b) falla en la direccion aleatoria: 1.5e-6 en h = 1e-7 (T = 0.25) y 2.2e-6 en h = 3.16e-7 (T = 0.75); en la direccion del gradiente si (<= 2.2e-8). (c) mal planteada y falsa: comparaba un recuento por incognita con uno por direccion; a lo largo de una direccion se cruzan 1-3 ramas en h = 1e-6 y 16-23 en h = 1e-5, con 3 a 9 millones de indicadores | `results/gradcheck_long.json` | Ninguno en el codigo; la cota de las direcciones aleatorias sigue siendo 1e-5 (peor valor medido 2.2e-6). Otro dato contra lo previsto en el plan: a T = 0.75 el estado ya no es suave (el salto maximo entre celdas se divide por 1.4 al doblar la malla, no por 2), asi que ese caso queda como "con frente", no como verificacion en regimen suave |
| 2026-12-03 | Texto del notebook "el gradiente solo cumple 1e-6 si el limitador es suave" y su revision | La frase original de Claude; la revision la dio por falsa ("van Leer da 2.0e-9 y minmod 2.1e-8 en el estado suave") | Las dos cosas se apoyaban en cifras con el mejor h de una derivada direccional. Con el gradiente completo y h fijados (tabla de `gradcheck_limiters.json`) la frase no es falsa sino imprecisa: en el estado suave los tres limitadores coinciden con diferencias finitas en h = 1e-7 (8.5e-8 a 8.9e-8), pero solo van Albada cumple en toda la ventana (van Leer falla en h = 1e-6, minmod en 1e-6 y 3.16e-7); en reposo van Leer y minmod no convergen a ningun h | Al medir el punto 1.6 | El texto se reescribira en la fase 5 con esa tabla |
| 2026-12-03 | Van Albada en reposo no cumple en h = 1e-6 (1.62e-6): hipotesis de la revision y prediccion de Claude antes de medir | Hipotesis: no es una rama sino truncamiento O(h^2) con constante grande por eps (derivadas terceras ~ 1 / eps). Prediccion: pendiente 2.0 +- 0.1 entre h = 1e-6 y 1e-5, aplanandose hacia 1e-4; error proporcional a 1 / eps (x100 al dividir eps por 100); error no concentrado | Confirmada casi entera. Pendientes con eps = 1e-8: 2.00, 2.00, 1.97 entre 3.16e-7 y 1e-5, y 1.77 entre 3.16e-5 y 1e-4. Error no concentrado (las 20 peores incognitas llevan el 27-46 %). Desviacion: al dividir eps por 100 el error se multiplica por 79-89, no por 100 (no se ha medido por que) | `results/gradcheck_eps.json` (eps = 1e-6, 1e-8, 1e-10; h de 1e-4 a 1e-7) | Ninguno: eps no se cambia. Consecuencia para el informe: eps es un compromiso (cuanto menor, mas se parece a un limitador con pico y mayor es el error de las diferencias finitas a h dado) |
| 2026-12-03 | Prueba de mutacion de HLLC: prediccion antes de medir | Prediccion de Claude: "las cuatro mutaciones hacen fallar Sod; al menos una (min -> max en SL) no hace fallar ningun otro test" | Las dos partes fallan. Quitar el termino p/q de la energia del estado estrella NO hace fallar Sod: con el mismo error en JAX y en NumPy solo fallaba un test, y de rebote (`test_split_xy_asymmetry_is_truncation_error`). Y min -> max si hace fallar otro test (`test_hllc_mirror_symmetry`). Hueco real de la bateria: un error en el flujo de energia pasaba Sod, la convergencia y la conservacion | `tools/mutate_hllc.py` (4 mutaciones x 2 alcances, 27 tests de fisica) | Tests directos del flujo contra valores externos al codigo: contacto aislado (valor analitico exacto) y un caso calculado a mano en el docstring. El caso a mano detecta las cuatro mutaciones en los dos alcances |
| 2026-12-03 | Problema 123 de Toro con van Albada: prediccion antes de medir | Prediccion de Claude: "van Albada da presion negativa o NaN, porque no es TVD y el problema roza el vacio" | Falsa: ni densidad ni presion no positivas ni NaN en ningun paso, con los tres limitadores, 100, 200 y 400 celdas, CFL 0.1, 0.2 y 0.4, split y unsplit (18 ejecuciones). Minimos con 400 celdas: densidad 1.86e-2 (van Albada), 2.03e-2 (van Leer), 1.82e-2 (minmod); presion 3.6e-3, 3.3e-3, 3.9e-3. Exacto: rho* = 2.19e-2, p* = 1.89e-3 | `results/toro123.json` | Ninguno. El esquema sigue sin garantia de positividad (no hay ningun limitador de positividad en el codigo): lo medido es que este caso no la rompe, no que no pueda romperse |
| 2026-12-03 | Paso 3 (revisado): tamano del tramo del checkpointing, detectado en la revision | `split_steps` usaba tramos de sqrt(nsteps) pasos | El optimo sqrt(nsteps) supone que guardar un estado cuesta lo mismo que guardar los intermedios de un paso. Medido: un estado son 0.125 MB y los intermedios de un paso 19.6 MB (585 arrays, 157 estados, contados con `jax.vjp`). El optimo es sqrt(nsteps / 157): con 2048 pasos se guardaba 5.3 veces mas memoria de la necesaria (893 MB frente a 167 MB) | Cuenta de la revision; confirmada con `results/cost_segment.json` (14 medidas, un proceso cada una) | Tramo por defecto sqrt(nsteps / 157) (`STEP_STORAGE_IN_STATES`); `n_inner` configurable; el gradiente es identico con todos los tramos (test parametrizado). El criterio de `test_split_steps_adds_up` cambia: del antiguo "n_outer + n_inner <= 2 sqrt(nsteps) + 2" (que codificaba el supuesto erroneo) a "a menos de un 10 % del minimo del modelo de memoria" |
| 2026-12-03 | Prediccion antes de medir el tramo optimo | Prediccion de Claude: memoria anadida de 100 a 250 MB con 2048 pasos; tiempo entre un 5 % y un 30 % MAYOR por las entradas y salidas de `jax.checkpoint` | Memoria: cumplida (167 MB; la estimacion de la revision era 145 MB). Tiempo: falsa. No empeora en ninguna de las 14 medidas: 17.50 s frente a 17.59 s (2048 pasos), 8.70 s frente a 9.96 s (1024) y 1.40 s frente a 2.30 s (256, tramo de 1 paso) | `results/cost_segment.json`; las tres repeticiones de cada medida no se solapan en 256 y 1024 pasos | Ninguno. No se ha medido por que el tramo de 1 paso es un 39 % mas rapido con 256 pasos |
| 2026-12-03 | Problema B: "esta mal condicionado, por eso el campo no se recupera" (conclusion del paso 4), puesto en duda en la revision | Claude atribuyo al mal condicionamiento del hessiano (6.4e5) que el error de la densidad se quedara en 2.3e-3, y concluyo que "sin regularizacion las escalas de malla no se pueden reconstruir" | Falso tal como estaba escrito: el hessiano no es singular y no hay ruido. Con L-BFGS, misma partida y sin regularizar, el error L2 baja a 3.1e-5 en 1000 iteraciones y a 3.5e-7 en 3000 (perdida 8.2e-13 y 5.4e-17), y sigue bajando. El resultado con Adam mezclaba optimizador y condicionamiento; el mal condicionamiento hace lenta la convergencia, no la impide | `results/opt_lbfgs.json` (parte `opt_lbfgs`, 335 s); test `test_b_lbfgs_recovers_the_field` a 16 x 16 (error 1.2e-9 en 200 iteraciones) | `solve_b_lbfgs` en `optimize.py`. La conclusion del notebook se reescribira: el campo es recuperable en este experimento gemelo sin ruido; con Adam y 1000 iteraciones no se llega. Prediccion previa de Claude (error < 1e-5 y perdida < 1e-12 en 1000 iteraciones): la perdida si (8.2e-13), el error no (3.1e-5) |
| 2026-12-03 | Problema B: por que el modelo cuadratico del hessiano predice 12 veces mas perdida que la real | Claude lo atribuyo a que "el error no es pequeno frente a la escala sqrt(eps) = 1e-4 del limitador", sin medirlo; la revision propuso otra causa (las pendientes por celda del campo, ~0.04) | Las dos explicaciones son falsas. Medido: L(q* + s e) / (0.5 s^2 e^T H e) vale 0.993, 0.937, 0.859, 0.664, 0.349 y 0.081 para s = 1e-3, 1e-2, 3e-2, 0.1, 0.3 y 1: se separa mas de un 10 % entre amplitudes maximas de 1.5e-4 y 4.6e-4, mucho antes que la pendiente por celda (mediana 0.014). Y la curva NO depende de eps: con eps = 1e-6 y 1e-10 sale igual hasta el tercer decimal (0.948 y 0.938 en s = 1e-2; 0.081 en s = 1) | `results/opt_hessian.json`, bloque `quadratic_scan` | Explicacion de sqrt(eps) retirada. Lo que si se ha medido es un efecto de seleccion: con los mismos coeficientes en los autovectores del hessiano y signos al azar (3 sorteos) el cociente en s = 1 es 1.81-1.86, no 0.08, y no pasa del 10 % hasta s = 0.3. La direccion en la que acaba Adam es justo una en la que la no linealidad baja la perdida. Que produce la no linealidad a amplitudes de 1e-4 NO esta medido |
| 2026-12-03 | Medir el coste real de L-BFGS frente a Adam | Claude anadio a `run_all.py` un `assert` que exigia que las 1000 primeras iteraciones de la ejecucion de 3000 fueran identicas bit a bit a las de la ejecucion de 1000 | Supuesto falso y sin comprobar: son dos programas compilados distintos y difieren en 1.5e-10 relativo. El `assert` salto al final de un calculo de 11 minutos, que hubo que repetir | `AssertionError` al terminar la parte `opt_lbfgs` | Se guarda la diferencia en lugar de exigir igualdad (`short_vs_long_run_max_rel_diff`) |
| 2026-12-03 | Limitacion "la perdida sin ponderar la domina la energia" (propuesta en la revision) | Se iba a escribir tal cual en el notebook | Falsa: la domina la densidad. Fraccion de la perdida por variable (rho, rho u, rho v, E): 83.8 %, 9.1 %, 4.2 %, 2.9 % en la partida de B y 65.8 %, 12.5 %, 7.4 %, 14.3 % al final de Adam | `results/opt_hessian.json`, bloque `loss_fraction_by_variable` | La limitacion se escribe con el reparto medido |
| 2026-12-04 | Fase 6.0: borrar `tests/test_grad_smoke.py` (deriva con van Leer en reposo) | Claude recomendo conservarlo y corregir solo el docstring, y llego a editarlo | Recomendacion contraria a lo decidido: el test se borra. Lo unico que comprobaba (gradiente finito con van Leer en reposo) no es una verificacion del gradiente | Revision de la respuesta antes del commit | Edicion deshecha y fichero borrado (commit `94c1177`). Queda sin vigilar que `jax.grad` no de NaN con van Leer en reposo |
| 2026-12-04 | Fase 6.2: lanzar `python run_all.py` entero (57 min) | Claude lo lanzo como tarea en segundo plano de la sesion | El calculo murio a los 13 minutos, en la parte `cost`, al cortarse la sesion (suspension del equipo o reinicio del editor: no se comprobo cual); hubo que repetirlo entero. No quedo ningun resultado a medias (`cost.json` solo se escribe al final de la parte) | El log se cortaba en la medida 10 de 18 y el proceso ya no existia | Calculos largos con `systemd-inhibit` y `nohup`, salida a un fichero con marca de tiempo por linea, y `run_all.py` escribe el tiempo de cada parte |
| 2026-12-05 | Fase 6.2: `run_all.py cost_segment` tras cambiar el tramo por defecto del checkpointing | `COST_SEGMENTS` pedia el tramo antiguo con `None` ("el tramo por defecto"), y el commit que cambio el valor por defecto (`9908786`) no toco esa lista | Al regenerar, `cost_segment.json` perdio las tres medidas del tramo antiguo (16, 32 y 45 pasos; los 893 MB que citan `CLAUDE.md` y este log) y midio dos veces el tramo nuevo | Leyendo el codigo de la parte mientras se ejecutaba, y confirmado con el fichero regenerado | Tramos antiguos escritos de forma explicita y parte repetida: 895 MB frente a 149 MB con 2048 pasos |
| 2026-12-05 | Fase 6.4: avisar cuando acabaran las dos ejecuciones del notebook | Claude escribio "los dos notebooks han terminado" | Falso: esperaba a un proceso auxiliar que ya habia salido, no al trabajo real, que llevaba un minuto en marcha. La comprobacion siguiente (ficheros de salida inexistentes) parecia un fallo del notebook y no lo era | Los ficheros de salida no existian y el proceso seguia vivo | Aviso corregido en el momento; la espera se hace sobre el identificador del proceso que ejecuta el trabajo |
| 2026-12-05 | Fase 6.4: reejecutar el notebook y comparar sus salidas con las guardadas | En la fase 5 se cambiaron el codigo y los textos del notebook, pero se guardo sin reejecutar | Las salidas guardadas eran anteriores a los cambios: todavia imprimian "mejor error relativo" y "REQUISITO (< 1e-6): CUMPLIDO" a secas, justo lo que los textos nuevos decian que ya no se hacia, y la tabla del checkpointing era la del tramo antiguo | Comparando la salida de texto de cada celda con la guardada: cambian 10 de 23 | Notebook guardado ejecutado (202 s, sin errores) despues de actualizar los textos |
| 2026-12-05 | Notebook, problema A: "`vmap` no acelera apenas (465 s las 8 juntas frente a 74 s una sola)" | Cifras del 2026-12-02 que no estaban guardadas en ningun fichero de `results/` | Ya no valen: en la ejecucion completa la parte `opt_params` entera (dos optimizaciones individuales y el lote de 8) tardo 455 s, menos que el lote solo segun el texto | Al cuadrar el tiempo por parte de `run_all.py` con las cifras del notebook | `opt_params.json` y `opt_multistart.json` guardan el tiempo; medido: 269 s el lote y 72 s una sola (2.1 veces menos que 8 seguidas). Texto del notebook corregido |
| 2026-12-05 | Fase 6.5: numeros del notebook frente a la ejecucion completa | La celda de coste y la conclusion 3 daban la memoria con checkpointing como "crece como la raiz (exponente 0.47), de 131 a 894 MB" | Eran medidas del tramo antiguo. Con el tramo sqrt(nsteps / 157): 35-153 MB y exponente ajustado 0.37; hasta 256 pasos el tramo es de 1 paso y la memoria casi no crece, asi que en el intervalo medido no se ve el crecimiento como la raiz | `results/cost.json` regenerado | Textos del notebook con los numeros nuevos; la recta de referencia "raiz de n" de `cost.png` no se ha tocado |
| 2026-12-08 | Sesion de cierre de la ampliacion, punto 1a: SLSQP en el caso debil, con la regla de escribir la prediccion antes de medir | Claude probo la funcion nueva `drive.maximize_on_simplex` lanzandola directamente sobre el caso debil de produccion | Esa prueba ES la medida del punto 1a, y se hizo sin prediccion escrita: el punto 1a no tiene prediccion previa valida | Al ir a escribir la prediccion del punto 1 con el resultado ya en pantalla | Anotado aqui y en la seccion del punto 1; las predicciones de 1b, 1c y 1d se escribieron antes de ejecutar nada del caso fuerte. No se reconstruye una prediccion de 1a despues |
| 2026-12-08 | Cierre de la ampliacion: test minimo de SLSQP en el caso debil (malla reducida 64 x 4, E_tot = 1e-3) | Test que exigia mas del 99 % de la energia en el mejor intervalo suelto | La premisa del test era falsa en esa malla: los intervalos 9 y 10 casi empatan (0.9966) y el maximo es una mezcla 20 % / 80 % (rho_c - 1 = 3.25575e-3 frente a 3.25360e-3 del mejor intervalo solo). SLSQP estaba bien; el test, no | El test fallo (fraccion 0.80) y se comparo rho_c de la mezcla con el del intervalo solo | No se toco la cota (99 %): el test usa E_tot = 1e-5, donde el segundo intervalo queda en 0.937 y el problema es lineal. El motivo esta en el docstring |
| 2026-12-08 | Cierre de la ampliacion, punto 1: figura de la historia de SLSQP | Linea de "iteraciones" uniendo las evaluaciones hechas en los puntos que scipy pasa al callback | Con scipy 1.18 el callback recibe el punto de prueba con el que empieza la busqueda lineal, no el aceptado: la linea bajaba a 2.47 y parecia que SLSQP aceptaba pasos peores. Ademas, la rama de corte por tiempo de `maximize_on_simplex` habria devuelto uno de esos puntos de prueba | Al mirar la figura: iteraciones con rho_c menor que la partida | La figura dibuja cada evaluacion y el mejor valor hasta ese momento; con corte se devuelve la mejor evaluacion admisible. El corte no llego a actuar: los numeros guardados no cambian. El campo `iterations` del JSON sigue siendo el del callback |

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

### Gradiente AD frente a diferencias finitas (`results/gradcheck.json`, n=16, t=0.1)
Rehecho el 2026-12-03: ya no se cita ningun "mejor error". Estado suave, van
Albada, gradiente completo (1024 componentes), error ||g_AD - g_DF|| / ||g_AD||:

| h | split | unsplit | Incognitas con error propio < 1e-6 (split) | Mediana por componente (split) | Direccion del gradiente (split) |
|---|---|---|---|---|---|
| 1e-5 | 2.49e-6 | 2.20e-6 | 950 de 1024 | 7.7e-9 | 2.5e-11 |
| 6.06e-6 = eps^(1/3) | 2.02e-6 | 1.89e-6 | 979 | 4.3e-9 | 1.7e-11 |
| 3.16e-6 | 1.50e-6 | 1.12e-6 | 995 | 4.4e-9 | 1.1e-10 |
| 1e-6 (requisito) | 4.39e-7 | 5.21e-9 | 1001 | 1.2e-8 | 7.3e-11 |
| 3.16e-7 (requisito) | 5.85e-8 | 1.70e-8 | 988 | 3.1e-8 | 1.7e-9 |
| 1e-7 (requisito) | 8.50e-8 | 5.43e-8 | 936 | 1.1e-7 | 3.8e-12 |
| 3.16e-8 | 2.69e-7 | 1.69e-7 | 780 | 3.5e-7 | 4.2e-10 |
| 1.49e-8 = sqrt(eps) | 5.72e-7 | 3.71e-7 | 602 | 7.3e-7 | 2.7e-10 |
| 1e-8 | 8.24e-7 | 5.30e-7 | 504 | 1.1e-6 | 3.3e-8 |
| 3.16e-9 | 2.61e-6 | 1.65e-6 | 203 | 3.3e-6 | 1.2e-7 |

- Requisito (< 1e-6) en h = 1e-6, 3.16e-7 y 1e-7: se cumple en los tres con los
  dos esquemas; peor valor 4.39e-7 (split, h = 1e-6), margen 2.3. En
  h = eps^(1/3), el criterio fijado de antemano, NO se cumple (2.02e-6 y 1.89e-6).
  Los h del requisito se eligieron despues de ver esta tabla.
- Por que: cambios de rama del min/max de las velocidades de Davis en HLLC
  (`dcfd.branches`). Rama mas cercana a 7.7e-8 (split) y 1.01e-6 (unsplit).
  Incognitas con una rama a menos de h (split): 118, 80, 47, 18, 7, 2 y 0 para
  h = 1e-5, eps^(1/3), 3.16e-6, 1e-6, 3.16e-7, 1e-7 y 3.16e-8; (unsplit): 84,
  47, 21 y 0 desde h = 1e-6. Tipo de la rama mas cercana (split): min de SL en
  587 incognitas, max de SR en 422, where del contacto en 15; los where de SL y
  SR, nunca. Por debajo de ~1e-7 el error crece como 1 / h (redondeo).
- Las 5 peores incognitas en h = eps^(1/3) (split) cruzan todas el min de SL:
  rho[5,12] a 7.2e-7 (paso 9 de 20), rho[5,13] a 1.06e-6 (paso 9), rho[5,11] a
  1.50e-6 (paso 9), rho v[0,10] a 1.88e-6 (paso 1) y rho[9,11] a 4.6e-6 (paso 20).
- Modo inverso frente a modo directo (`jax.jvp`): coinciden a mejor que 1e-10
  (test `test_reverse_mode_equals_forward_mode`).
- Derivada direccional (direccion aleatoria, semilla 0, split), error en los
  tres h del requisito (1e-6, 3.16e-7, 1e-7):

| Estado | van Albada | van Leer | minmod |
|---|---|---|---|
| suave | 4.4e-9, 1.8e-8, 4.4e-9 | 2.0e-9, 9.5e-9, 3.3e-8 | 2.1e-8, 3.4e-8, 6.0e-8 |
| gas en reposo + pulso | 1.6e-9, 9.8e-9, 3.6e-8 | 4.4e-2, 2.3e-2, 9.2e-3 | 3.3e-3, 1.6e-3, 9.6e-3 |

### Gradiente completo con los tres limitadores (`results/gradcheck_limiters.json`)
Split, n=16, t=0.1. Error ||g_AD - g_DF|| / ||g_AD|| en h = 1e-6, 3.16e-7 y
1e-7 (los del requisito) y en eps^(1/3). Solo medida, sin cotas en los tests.

| Estado | Limitador | h = 1e-6 | h = 3.16e-7 | h = 1e-7 | eps^(1/3) | < 1e-6 en los tres |
|---|---|---|---|---|---|---|
| suave | van Albada | 4.39e-7 | 5.85e-8 | 8.50e-8 | 2.02e-6 | si |
| suave | van Leer | 4.25e-5 | 6.77e-8 | 8.45e-8 | 2.31e-4 | no (falla en 1e-6) |
| suave | minmod | 2.74e-5 | 6.90e-6 | 8.90e-8 | 1.89e-4 | no (falla en 1e-6 y 3.16e-7) |
| reposo + pulso | van Albada | 1.62e-6 | 1.71e-7 | 1.75e-7 | 5.93e-5 | no (falla en 1e-6) |
| reposo + pulso | van Leer | 2.13e-1 | 1.94e-1 | 1.74e-1 | 2.47e-1 | no |
| reposo + pulso | minmod | 7.66e-2 | 6.95e-2 | 6.34e-2 | 9.06e-2 | no |

- Estado suave: en h = 1e-7 los tres limitadores dan lo mismo (8.5e-8 a
  8.9e-8). Con van Leer y minmod el error crece mucho antes al aumentar h (dos
  ordenes mas que van Albada en h = 1e-6). En h = 1e-6 la mediana por
  componente es la misma con los tres (1.1e-8 a 1.2e-8) y las 20 peores
  incognitas llevan el 100 % del error al cuadrado.
- Gas en reposo: van Leer y minmod no bajan de 6e-2 en ningun h, y el fallo es
  general (solo el 4 % y el 2 % de las incognitas tienen error propio < 1e-6).
  Van Albada cumple en dos de los tres h.

### Van Albada en reposo frente a eps (`results/gradcheck_eps.json`)
Gradiente completo, gas en reposo + pulso, split, n=16. Error en funcion de h:

| h | eps = 1e-6 | eps = 1e-8 (el del codigo) | eps = 1e-10 |
|---|---|---|---|
| 1e-4 | 1.80e-4 | 1.20e-2 | 7.28e-2 |
| 3.16e-5 | 1.82e-5 | 1.56e-3 | 3.89e-2 |
| 1e-5 | 1.95e-6 | 1.61e-4 | 1.07e-2 |
| 3.16e-6 | 2.05e-7 | 1.62e-5 | 1.39e-3 |
| 1e-6 | 3.39e-8 | 1.62e-6 | 1.44e-4 |
| 3.16e-7 | 5.72e-8 | 1.71e-7 | 1.44e-5 |
| 1e-7 | 1.84e-7 | 1.75e-7 | 1.46e-6 |

- Donde no manda el redondeo, la pendiente en log-log es 2 (1.94-2.00) hasta
  h ~ sqrt(eps) / 10 y se aplana por encima (1.77 con eps = 1e-8 entre 3.16e-5
  y 1e-4; 0.55 con eps = 1e-10).
- A h fijo, dividir eps por 100 multiplica el error por 79-89 (casi 1 / eps).
- No es un cambio de rama: es truncamiento de la diferencia centrada, con una
  derivada tercera del limitador del orden de 1 / eps cerca de pendientes nulas.
  Con eps = 1e-10 el gradiente en reposo no cumpliria 1e-6 en ningun h medido.

### Caso largo (`results/gradcheck_long.json`, 32 x 32, van Albada, split)
Estado suave con tres tiempos finales. "Cociente" es el del salto maximo entre
celdas vecinas al pasar de 32 a 64 celdas: 2 si el campo esta resuelto, hacia
1 si se ha formado un frente. Error de la derivada direccional en h = 1e-5,
3.16e-6, 1e-6, 3.16e-7 y 1e-7; entre parentesis, ramas de HLLC cruzadas.

| T | Pasos | Cociente rho / p | Direccion del gradiente | Direccion aleatoria (semilla 0) |
|---|---|---|---|---|
| 0.25 | 96 | 1.97 / 1.87 | 3.8e-11 (3), 4.1e-10 (1), 5.8e-10 (1), 2.7e-9 (1), 3.0e-9 (1) | 8.5e-8 (23), 4.3e-8 (4), 6.7e-8 (2), 1.6e-7 (1), 1.5e-6 (1) |
| 0.50 | 191 | 1.96 / 1.63 | 2.1e-10 (7), 4.9e-11 (3), 4.9e-10 (1), 2.0e-9 (0), 2.2e-8 (0) | 2.3e-8 (21), 2.0e-8 (5), 6.9e-8 (2), 8.7e-8 (1), 8.2e-8 (1) |
| 0.75 | 287 | 1.40 / 1.38 | 7.6e-10 (13), 2.7e-10 (4), 6.1e-10 (2), 7.5e-9 (0), 9.7e-9 (0) | 3.0e-8 (16), 2.8e-7 (5), 3.9e-7 (3), 2.2e-6 (1), 7.4e-7 (0) |

- El gradiente con checkpointing es identico bit a bit al normal en los tres
  casos (diferencia maxima 0), y por tanto los errores son los mismos.
  [2026-12-05: con el tramo sqrt(nsteps / 157) ya no es identico bit a bit:
  diferencia maxima 1.1e-15 a 3.6e-15; ver "Ejecucion completa".]
- Direccion del gradiente: < 1e-6 en todo el intervalo en los tres casos (peor
  valor 2.2e-8). Direccion aleatoria: < 1e-5 en todo el intervalo (peor valor
  2.2e-6); no cumple 1e-6 en dos de los quince puntos.
- T = 0.75 (el previsto) ya no es suave: cociente 1.4. T = 0.25 esta resuelto;
  en T = 0.5 la presion empieza a empinarse (1.63). CFL final 0.29-0.30.
- Con 3.0, 6.1 y 9.1 millones de indicadores, una diferencia finita a lo largo
  de una direccion cruza muy pocas ramas: 0-3 en h <= 1e-6.

### Prueba de mutacion de HLLC (`tools/mutate_hllc.py`, 2026-12-03)
Tests que fallan de los 27 de `test_euler.py`, `test_solver.py` y
`test_task9_solver.py`, ANTES de anadir los tests directos del flujo:

| Mutacion | Solo en JAX | En JAX y en NumPy (mismo error) |
|---|---|---|
| M1 signo de (pR - pL) en S* | 19 | 13 (Sod, conservacion, orden, simetria) |
| M2 min -> max en SL | 9 | 2 (simetria especular de HLLC y Sod) |
| M3 sin el termino p/q en la energia estrella | 8 (ninguno es Sod) | 1 (asimetria x-y del esquema split) |
| M4 FsL y FsR intercambiados | 15 | 9 |

- Ninguna mutacion sobrevive, pero M3 con el mismo error en los dos solvers
  solo la detectaba un test indirecto, y Sod la dejaba pasar.
- Con el error solo en JAX, quien lo detecta casi siempre es JAX = NumPy (6 o 7
  de los fallos): ese test detecta diferencias entre las dos versiones, no
  errores de fisica comunes a ambas.
- Despues de anadir `test_hllc_hand_computed_case` y
  `test_hllc_isolated_contact_is_exact`: el caso a mano falla con las cuatro
  mutaciones en los dos alcances; el contacto aislado solo con M4 (en un
  contacto los terminos de M1 y M3 valen cero).

### Positividad y CFL (`results/toro123.json`, `results/cfl_history.json`, 2026-12-03)
- Problema 123 de Toro (izquierda (1, -2, 0.4), derecha (1, 2, 0.4), t = 0.15):
  ningun valor no fisico en 18 ejecuciones (tabla en la entrada del registro).
  Error L1 de la densidad con 100, 200 y 400 celdas: van Albada 9.4e-3, 5.3e-3,
  2.8e-3; van Leer 6.8e-3, 3.9e-3, 2.0e-3; minmod 1.35e-2, 8.1e-3, 4.5e-3. La
  densidad minima numerica con 400 celdas queda por DEBAJO de la exacta
  (1.86e-2 frente a 2.19e-2 con van Albada).
- CFL maximo sobre toda la simulacion en cada iteracion de Adam (paso de tiempo
  fijo, calculado con el objetivo para CFL 0.3; configuracion completa):
  problema A (400 iteraciones): 0.282 en la partida, maximo 0.306 (iteracion
  61), 0.304 al final y en el objetivo. Problema B (1000 iteraciones): 0.282 en
  la partida, maximo 0.301 (iteracion 31), 0.299 al final. Prediccion previa
  (no pasa de 0.35): cumplida.

### Coste del gradiente (`results/cost.json`, n=64, van Albada, split)
Medida corregida (VmHWM, 2026-12-02 por la noche, equipo enchufado). La tabla
anterior, basada en `ru_maxrss`, era erronea en la memoria y se ha retirado.
Tiempo: mediana de 3 llamadas ya compiladas. Memoria en MB: "pico" es el del
proceso entero (incluye compilar); "anadida" es lo que crece la memoria
residente durante una llamada ya compilada.

| Pasos | Sim. (s) | grad (s) | ckpt (s) | grad/sim | ckpt/sim | Pico sim | Pico grad | Pico ckpt | Anadida grad | Anadida ckpt |
|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 0.0295 | 0.311 | 0.283 | 10.6 | 9.6 | 335 | 1143 | 849 | 642 | 131 |
| 64 | 0.0558 | 0.620 | 0.604 | 11.1 | 10.8 | 330 | 1761 | 728 | 1272 | 174 |
| 128 | 0.1114 | 1.366 | 1.099 | 12.3 | 9.9 | 334 | 3039 | 961 | 2526 | 230 |
| 256 | 0.2164 | 2.565 | 2.143 | 11.9 | 9.9 | 334 | 5550 | 900 | 5037 | 330 |
| 512 | 0.4381 | -- | 4.467 | -- | 10.2 | 334 | -- | 1215 | -- | 465 |
| 1024 | 0.9061 | -- | 9.335 | -- | 10.3 | 333 | -- | 1216 | -- | 640 |
| 2048 | 1.7335 | -- | 18.088 | -- | 10.4 | 331 | -- | 1635 | -- | 894 |

- Memoria antes de compilar (importar JAX y preparar el estado): 273-275 MB en
  los 18 procesos (ya no es la del padre).
- Gradiente normal: la memoria anadida crece linealmente, 19.7-20.1 MB por paso
  (exponente ajustado 0.99). No se mide por encima de 256 pasos (no cabria).
- Con checkpointing la memoria anadida crece como la raiz del numero de pasos:
  exponente ajustado 0.47 entre 32 y 2048 pasos. Equivale a 19.9-21.8 MB por
  cada paso del tramo interior (6, 8, 11, 16, 23, 32 y 45 pasos), es decir, a
  guardar los intermedios de un solo tramo.
- El pico total con checkpointing no es monotono (849, 728, 961, 900, 1215,
  1216, 1635): la memoria residente tras compilar es ~160 MB mayor cuando el
  reparto en tramos deja resto (32, 128, 512 y 2048 pasos). La causa de esa
  diferencia no se ha medido. El exponente del pico menos la base es 0.22.
- Memoria reproducible: cuatro barridos (dos con bateria, uno mixto y este)
  dan los mismos valores con diferencias de pocas decenas de MB.
- Tiempos: gradiente 10.6-12.3 simulaciones; con checkpointing 9.6-10.8. La
  mediana con checkpointing es un 3-20 % menor en las cuatro configuraciones
  comparables, pero las repeticiones se solapan en tres de las cuatro (el
  gradiente normal tiene un rango del 14-15 % entre repeticiones): los datos
  respaldan "no es mas lento", no un porcentaje. En el barrido de la tarde
  (10.5-10.8 y 5-10 %, sin solape) la dispersion era menor.
- Con bateria: tiempos del gradiente hasta un 60 % mayores y dispersos; la
  simulacion directa apenas cambiaba.

### Tramo del checkpointing (`results/cost_segment.json`, n=64, 2026-12-03, enchufado)
Gradiente con checkpointing; memoria anadida por una llamada ya compilada y
tiempo (mediana de 3). "Modelo" = 0.125 MB x tramos + 19.6 MB x pasos por tramo.

| Pasos | Pasos por tramo | Tramos | Anadida (MB) | Modelo (MB) | Tiempo (s) |
|---|---|---|---|---|---|
| 256 | 1 (optimo) | 256 | 53 | 52 | 1.40 |
| 256 | 2 | 128 | 79 | 55 | 2.23 |
| 256 | 4 | 64 | 97 | 86 | 2.11 |
| 256 | 8 | 32 | 173 | 161 | 2.26 |
| 256 | 16 (anterior) | 16 | 329 | 316 | 2.30 |
| 1024 | 2 | 512 | 113 | 103 | 8.88 |
| 1024 | 3 (optimo) | 341 + 1 | 116 | 101 | 8.70 |
| 1024 | 8 | 128 | 185 | 173 | 8.93 |
| 1024 | 16 | 64 | 330 | 322 | 8.86 |
| 1024 | 32 (anterior) | 32 | 638 | 631 | 9.96 |
| 2048 | 2 | 1024 | 181 | 167 | 18.00 |
| 2048 | 4 (optimo) | 512 | 167 | 142 | 17.50 |
| 2048 | 8 | 256 | 200 | 189 | 17.48 |
| 2048 | 16 | 128 | 335 | 330 | 17.67 |
| 2048 | 45 (anterior) | 45 + 23 | 893 | 888 | 17.59 |

- El modelo se cumple con un resto fijo de 2 a 24 MB (mediana 12 MB), que es
  el minimo de memoria que la formula no cuenta.
- Con el tramo optimo la memoria anadida baja 6.2, 5.5 y 5.3 veces (256, 1024
  y 2048 pasos) y el pico total del proceso con 2048 pasos pasa de 1668 a 724 MB.
- El tiempo no empeora en ninguna medida.
- Un paso guarda 585 arrays = 157 estados (19.6 MB): 372 son campos por cara
  de 65 x 64 (62 por cada una de las 6 evaluaciones de `rhs_x` del paso). El
  21 % son duplicados exactos (124 estados sin ellos). Las salidas de las 1058
  operaciones del paso directo suman 534 estados: el modo inverso guarda el 29 %.
- `results/cost.json` y las cifras de checkpointing de mas arriba son del
  tramo anterior; se regeneran en la ejecucion completa.
  [2026-12-05: regenerados; tablas nuevas en "Ejecucion completa".]

### Paso 4, problema A (`results/opt_params.json`, `results/opt_multistart.json`)
Malla 32 x 32, T = 0.2 (62 pasos, CFL final 0.28), split, Adam lr = 0.02, 400 iteraciones.
- Gradiente (4 componentes) frente a diferencias finitas centradas en la
  partida: 6.9e-10 (van Albada), 7.9e-10 (van Leer). Requisito < 1e-6.
- Partida nominal (valores elegidos para este trabajo, no del enunciado), van Albada: perdida 1 -> 2.8e-19; los 4 parametros a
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
- Hessiano en la solucion, H = 2 J^T J / norma (`results/opt_hessian.json`;
  corregido el 2026-12-03, antes se daba J^T J / norma): autovalores entre
  5.7e-7 y 0.37 (condicion 6.4e5, no cambia). Error final de la ejecucion
  principal en las direcciones de autovalor pequeno (umbral relativo a
  lambda_max; el principal, 1e-3, fijado antes de ver el resultado):

| Umbral | Autovalores por debajo (de 1024) | Fraccion del error final |
|---|---|---|
| 1e-2 lambda_max | 229 | 99.0 % |
| 1e-3 lambda_max | 93 | 94.6 % |
| 1e-4 lambda_max | 30 | 53.8 % |

  Con el criterio anterior (absoluto, 1e-4 sobre J^T J / norma) eran 73
  autovalores y el 91.5 % (97.7 % en la ejecucion de paso constante).
- El modelo cuadratico, (1/2) e^T H e, predice una perdida de 3.0e-6 para el
  error final; la real es 2.4e-7 (12 veces menos). La explicacion que se daba
  aqui (escala sqrt(eps) del limitador) se ha retirado: medido el 2026-12-03,
  no depende de eps (ver la entrada del registro y `quadratic_scan`).
- No hecho: la comparacion del condicionamiento entre mallas (16, 24, 32 y 48
  en las mismas condiciones). La frase "el mal condicionamiento se agrava al
  refinar" comparaba 16 x 16 y 32 x 32 con distinto tiempo final y no tiene
  respaldo; se quita del notebook.
- Tests rapidos a 16 x 16, 200 iteraciones: pasan con las cotas fijadas antes
  del cambio de paso (no se han tocado).

### Problema B con L-BFGS (`results/opt_lbfgs.json`, 2026-12-03)
Misma malla, partida y perdida que la ejecucion principal (sin regularizar);
`optax.lbfgs` con memoria 10 y busqueda lineal. 3000 iteraciones en 335 s.

| Iteracion | Perdida | Error L2 de rho0 | Error maximo |
|---|---|---|---|
| 100 | 1.6e-7 | 2.1e-3 | 2.0e-2 |
| 300 | 1.1e-9 | 5.2e-4 | 6.7e-3 |
| 1000 | 8.2e-13 | 3.1e-5 | 2.6e-4 |
| 2000 | 5.5e-15 | 3.6e-6 | 3.9e-5 |
| 3000 | 5.4e-17 | 3.5e-7 | 3.8e-6 |
| Adam, 1000 (coseno) | 2.4e-7 | 2.3e-3 | 1.5e-2 |
| Adam + suavidad, 1000 | 1.0e-8 | 1.5e-4 | 1.9e-3 |

- La perdida no sube en ninguna iteracion (mayor cociente 0.999).
- En 1000 iteraciones L-BFGS deja un error 75 veces menor que Adam y 5 veces
  menor que Adam con regularizacion, sin regularizar.
- Sigue convergiendo en la iteracion 3000 (el error se divide por ~10 cada
  1000 iteraciones): no se ha llegado a un suelo.
- Coste real (la busqueda lineal casi siempre acepta el primer paso: 1.025
  evaluaciones por iteracion de media, maximo 2):

| Ejecucion | Iteraciones | Evaluaciones de perdida + gradiente | Tiempo total (s) | De ellos, compilar (s) | Error L2 de rho0 |
|---|---|---|---|---|---|
| Adam (coseno) | 1000 | 1000 | 108 | 11 | 2.3e-3 |
| Adam + suavidad 0.1 | 1000 | 1000 | 110 | 11 | 1.5e-4 |
| L-BFGS | 1000 | 1027 | 122 | 16 | 3.1e-5 |
| L-BFGS | 3000 | 3076 | 317 | 16 | 3.5e-7 |

  Cada evaluacion es una simulacion directa y una inversa. Todas las
  ejecuciones hacen ademas una simulacion directa por iteracion solo para
  registrar la perdida sin regularizar. El numero de evaluaciones de L-BFGS es
  el contador de pasos de la busqueda lineal de Optax, no un recuento propio.
  A igual numero de evaluaciones (1000 frente a 1027), L-BFGS tarda un 9 % mas
  sin contar la compilacion y deja un error 75 veces menor.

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

### Figuras y `run_all.py` (2026-12-02, noche)
- `run_all.py` separa calculo y dibujo: `python run_all.py <parte>` y
  `--solo-figuras`. `convergence.png` incluye van Albada (ordenes entre 64 y
  128: van Albada 2.09, van Leer 1.91, minmod 1.83); tildes en titulos y ejes;
  una etiqueta por valor medido en los ejes x logaritmicos.
- Recalculado esta noche: sod, convergence, pulse, gradcheck (numeros
  identicos a los anteriores) y cost. `opt_params` y `opt_field*` solo se han
  redibujado desde sus JSON. `python run_all.py` entero sigue sin ejecutarse de
  una vez desde que se anadio el paso 4.

## Ejecucion completa (fase 6, 2026-12-04 y 2026-12-05, jax 0.12.1, Python 3.14.4, CPU)
Todo con el equipo enchufado; los calculos largos, con `systemd-inhibit` y `nohup`.

### Tests
- 2026-12-04, tras la fase 6.0: `107 passed in 667.64s (0:11:07)`. Son los 104
  anteriores, menos `test_grad_smoke.py` (borrado), mas 4 de la medida de coste
  fuera de Linux.
- Con los 4 tests de `tools/build_notebook.py` (2026-12-05) son 111; el
  resultado de la pasada completa esta en la seccion del clon limpio.

### `python run_all.py` entero (2026-12-05, codigo `03348bb`)
3424 s (57 min 4 s), estado de salida 0. Unico aviso: JAX no encuentra una
jaxlib con CUDA y usa la CPU. Tiempo por parte, en segundos:

| sod | convergence | pulse | gradcheck | gradcheck_limiters | gradcheck_eps | gradcheck_long | cost | cost_segment | opt_params | opt_field | opt_hessian | opt_lbfgs | toro123 | cfl_history |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 46 | 3 | 215 | 187 | 93 | 86 | 267 | 676 | 455 | 451 | 88 | 646 | 13 | 194 |

- Identicos byte a byte a los guardados: `sod.png`, `convergence*`, `pulse.png`,
  `gradcheck.*`, `gradcheck_limiters.json`, `gradcheck_eps.json`,
  `opt_field.*`, `opt_hessian.json`, `toro123.json`, `cfl_history.json`.
- Cambian: `cost.json` y `cost.png` (tramo nuevo del checkpointing, tabla
  siguiente); `cost_segment.json`; `gradcheck_long.json`; `opt_multistart.json`
  (redondeo: parametros finales iguales a 6.7e-16, historial a 5.8e-5 relativo
  en valores de ~1e-9); `opt_params.json` (la tabla de gradiente tiene 13 h en
  vez de 7; mismos valores); `opt_cost.json` y `opt_lbfgs.json` (solo tiempos).
- `gradcheck_long.json`: el gradiente con checkpointing ya NO es identico bit a
  bit al normal. Diferencia maxima relativa a la mayor componente: 1.1e-15,
  1.9e-15 y 3.6e-15 (T = 0.25, 0.5 y 0.75); el 2026-12-03, con el tramo de
  sqrt(nsteps) pasos, era 0. Los errores de las tablas cambian en la septima u
  octava cifra. No se ha medido que el cambio de tramo sea la causa.

### Coste del gradiente con el tramo sqrt(nsteps / 157) (`results/cost.json`, 2026-12-05)
Sustituye a la tabla del 2026-12-02 (tramo sqrt(nsteps)). Mismas columnas.

| Pasos | Sim. (s) | grad (s) | ckpt (s) | grad/sim | ckpt/sim | Pico sim | Pico grad | Pico ckpt | Anadida grad | Anadida ckpt | Pasos por tramo |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 0.0249 | 0.273 | 0.160 | 11.0 | 6.4 | 333 | 1130 | 488 | 641 | 35 | 1 |
| 64 | 0.0497 | 0.548 | 0.320 | 11.0 | 6.5 | 328 | 1764 | 500 | 1270 | 38 | 1 |
| 128 | 0.0986 | 1.109 | 0.644 | 11.2 | 6.5 | 331 | 3031 | 513 | 2530 | 41 | 1 |
| 256 | 0.1993 | 2.252 | 1.292 | 11.3 | 6.5 | 336 | 5539 | 528 | 5033 | 50 | 1 |
| 512 | 0.4056 | -- | 3.882 | -- | 9.6 | 327 | -- | 631 | -- | 81 | 2 |
| 1024 | 0.8393 | -- | 7.816 | -- | 9.3 | 329 | -- | 739 | -- | 108 | 3 |
| 2048 | 1.6470 | -- | 15.537 | -- | 9.4 | 335 | -- | 723 | -- | 153 | 4 |

- Memoria antes de compilar: 273-275 MB. Gradiente normal: 19.7-20.0 MB por
  paso (exponente 0.99), sin cambios.
- Con checkpointing la memoria anadida va de 35 a 153 MB (antes 131-894):
  exponente ajustado 0.37 entre 32 y 2048 pasos (antes 0.47). Hasta 256 pasos el
  tramo es de 1 paso y la memoria casi no crece.
- Pico total con checkpointing: 488-739 MB (antes 728-1635).
- Tiempos: gradiente 11.0-11.3 simulaciones; con checkpointing 6.4-6.5 hasta
  256 pasos y 9.3-9.6 de 512 a 2048. En 32-256 pasos la mediana con
  checkpointing es un 41-43 % menor que la del gradiente normal y las tres
  repeticiones de cada uno no se solapan. No se ha medido por que.
- Todos los tiempos de esta ejecucion son un 5-16 % menores que los del
  2026-12-02 (simulacion directa incluida: 0.0249 s frente a 0.0295 s con 32
  pasos); no se ha medido por que.

### Tramo del checkpointing, repetido (`results/cost_segment.json`, 2026-12-05)
Los tramos antiguos (16, 32 y 45 pasos) se miden ahora de forma explicita (ver
la entrada del registro). "Modelo" = 0.125 MB x tramos + 19.6 MB x pasos por tramo.

| Pasos | Pasos por tramo | Tramos | Anadida (MB) | Modelo (MB) | Tiempo (s) |
|---|---|---|---|---|---|
| 256 | 1 (por defecto) | 256 | 60 | 52 | 1.32 |
| 256 | 2 | 128 | 63 | 55 | 2.00 |
| 256 | 4 | 64 | 94 | 86 | 2.08 |
| 256 | 8 | 32 | 173 | 161 | 2.16 |
| 256 | 16 (anterior) | 16 | 331 | 316 | 2.23 |
| 1024 | 2 | 512 | 112 | 103 | 8.28 |
| 1024 | 3 (por defecto) | 341 + 1 | 112 | 102 | 8.37 |
| 1024 | 8 | 128 | 187 | 173 | 8.61 |
| 1024 | 16 | 64 | 330 | 322 | 8.86 |
| 1024 | 32 (anterior) | 32 | 639 | 631 | 9.06 |
| 2048 | 2 | 1024 | 187 | 167 | 16.49 |
| 2048 | 4 (por defecto) | 512 | 149 | 142 | 16.84 |
| 2048 | 8 | 256 | 198 | 189 | 17.19 |
| 2048 | 16 | 128 | 338 | 330 | 17.57 |
| 2048 | 45 (anterior) | 45 + 1 | 895 | 888 | 17.54 |

- La memoria anadida supera al modelo en 7-19 MB (mediana 9 MB).
- Con el tramo por defecto la memoria anadida baja 5.5, 5.7 y 6.0 veces
  (256, 1024 y 2048 pasos) frente al tramo anterior: con 2048 pasos, de 895 a
  149 MB (893 y 167 MB en la medida del 2026-12-03).
- El tiempo no empeora con el tramo por defecto en ninguno de los tres casos.
- Esta parte arranco con carga media 1.5 (acababa de terminar el notebook): sus
  tiempos son un 5-8 % mayores que los de la misma parte en la ejecucion completa.

### Problema A: tiempos (`results/opt_params.json`, `opt_multistart.json`, 2026-12-05)
- Una optimizacion (400 iteraciones, sin checkpointing): 72 s con van Albada y
  84 s con van Leer. Las 8 partidas juntas (`vmap`, con checkpointing):
  269 s. Tiempos de pared con la compilacion incluida.
- 8 x 72 = 574 s: el lote tarda 2.1 veces menos que 8 ejecuciones seguidas
  (3.7 veces el coste de una). El 2026-12-02 eran 465 s y 74 s (1.27 veces).
  El lote usa checkpointing y la individual no: la comparacion no aisla `vmap`,
  y no se ha medido cuanto de la mejora viene del tramo nuevo.
- Resultados sin cambios: perdida 2.8e-19 (van Leer 9.4e-19), 1 % desde la
  iteracion 81 (80), 8 de 8 partidas, peor error escalado final 7.7e-9.

### Problema B: tiempos (`results/opt_lbfgs.json`, `results/opt_cost.json`, 2026-12-05)
Errores, perdidas y numero de evaluaciones identicos a los del 2026-12-03.

| Ejecucion | Tiempo total (s) | De ellos, compilar (s) | Antes (s) |
|---|---|---|---|
| Adam (coseno), 1000 | 103 | 11 | 108 |
| Adam + suavidad 0.1, 1000 | 102 | 11 | 110 |
| L-BFGS, 1000 | 110 | 16 | 122 |
| L-BFGS, 3000 | 300 | 16 | 317 |

- A igual numero de evaluaciones (1000 frente a 1027), L-BFGS tarda un 2 % mas
  que Adam sin contar la compilacion (un 9 % el 2026-12-03).
- Un gradiente, 32 x 32 (mediana de 5): problema A 110.4 ms, problema B
  112.1 ms (39 pasos), A con T = 0.2 177.7 ms (62 pasos). B / A = 1.015.

### Notebook (`notebooks/tarea15.ipynb`, 2026-12-05)
- `QUICK = True`: `jupyter nbconvert --execute` sin errores en 193 s y, con los
  textos actualizados, en 202 s (esta es la version guardada).
- `QUICK = False`: sin errores en 1164 s (19 min 24 s). Mismos numeros que
  `results/`; coste medido dentro del notebook: gradiente 10.6-11.0
  simulaciones, con checkpointing 6.2-10.2, memoria anadida 36-167 MB,
  exponente 0.40.

### Clon limpio (fase 6.6, 2026-12-05)
`git clone` del repositorio local (commit `ac068f5`) en otra
carpeta, entorno virtual nuevo, sin `PYTHONPATH`, equipo enchufado.

- `pip install -r requirements.txt`: sin errores, 27 s; 272 paquetes instalados
  (los 9 fijados y sus dependencias), Python 3.14.4. No falto ninguna dependencia.
- `pytest`: `111 passed in 591.09s (0:09:51)`.
- `python run_all.py` entero: estado 0, 3456 s (57 min 36 s; 3424 s en el
  repositorio de trabajo).
- `git status` al acabar: solo cambian `cost.json`, `cost.png`,
  `cost_segment.json`, `opt_cost.json`, `opt_lbfgs.json`, `opt_multistart.json`
  y `opt_params.json`. En esos ficheros solo difieren los campos de tiempo
  (hasta un 13 %) y de memoria (hasta un 5 %); todos los demas numeros y el
  resto de `results/` salen identicos byte a byte.
- Lo que este clon no prueba: otra maquina, otro sistema operativo ni otra
  version de Python (misma maquina y mismo interprete del sistema; `pip` pudo
  usar su cache de descargas).

### Clon desde GitHub (tras el push de la fase 6.8, 2026-12-05)
`git clone --branch base-v1 https://github.com/vikav8808/tarea15-dcfd.git`
(commit `4751729`), entorno virtual nuevo, `pip install --no-cache-dir -r
requirements.txt` (sin errores, 272 paquetes, Python 3.14.4) y `pytest`:
`111 passed in 592.02s (0:09:52)`. `git status` limpio al acabar. `run_all.py`
no se repitio en este clon (se hizo en el clon local, mismo contenido). Esta
nota es posterior a la etiqueta `base-v1`.

## Ampliacion: pulso de calentamiento que comprime el centro (desde 2026-12-05)

Cuasi-1D sobre el solver 2D (256 x 4, gamma = 5/3, periodico, van Albada, split), con una
fuente de calentamiento P(t) g(x) centrada en x = 0 y 24 incognitas (`src/dcfd/drive.py`).
Las predicciones se escriben aqui ANTES de cada medida; debajo, lo medido.

### G1.1 Montaje (predicciones, escritas antes de ejecutar nada)
- Numero de pasos del caso debil con dy = 8 dx y CFL 0.3: en reposo
  CFL = 1.125 c0 dt / dx, c0 = sqrt(5/3) = 1.29099; dt <= 8.069e-4, 619.7 pasos, y el
  primer multiplo de 40 es N = 640 (384 pasos en [0, T_p], 16 por intervalo; CFL en
  reposo 0.2905).
- Tope del caso fuerte (N = 2480, CFL <= 0.4): |u| + 1.125 c <= 0.4 dx / dt = 7.75.
- dy = dx frente a dy = 8 dx, mismo dt: resultado identico BIT A BIT (diferencia 0), no
  solo a redondeo: con el estado uniforme en y, el barrido en y resta flujos iguales
  (F[j+1] - F[j] = 0 exacto) y devuelve el mismo estado.
- Con E_tot = 0: identico bit a bit a `simulate` (se suma 0.0).
- Balance de energia, masa y momento: a redondeo, error absoluto < 1e-12 (cota del test).
- Simetria respecto a x = 0.5: a redondeo, < 1e-12. Es la prediccion menos segura: no se
  ha comprobado antes que HLLC + van Albada mantengan la simetria especular a lo largo
  de cientos de pasos con la fuente.
- Checkpointing: mismo valor bit a bit; gradiente igual a mejor que 1e-12 relativo (en la
  base, 1e-15).

Medido (G1.1, malla reducida 64 x 4, 160 pasos, theta aleatorio; `tests/test_drive.py`,
`16 passed in 77.70s`). Las siete predicciones se cumplen:

| Comprobacion | E_tot = 1e-3 | E_tot = 0.05 | Cota del test |
|---|---|---|---|
| Balance E(T) - E(0) - E_tot | 1.1e-16 | 4.2e-17 | 1e-12 |
| Masa, variacion | 4.3e-17 | -9.9e-17 | 1e-12 |
| Momento total en x | 7.5e-20 | -1.1e-18 | 1e-12 |
| Simetria respecto a x = 0.5 (maximo) | 6.7e-15 | 1.2e-14 | 1e-12 |
| dy = dx frente a dy = 8 dx (maximo) | 0 (bit a bit) | 0 (bit a bit) | 1e-12 |

- N = 640 con dy = 8 dx (1120 con dy = dx); 384 pasos en [0, T_p], 16 por intervalo; CFL
  en reposo 0.2905; tope del caso fuerte 7.75. Como se predijo.
- Con E_tot = 0, identico bit a bit a `simulate` (estado inicial no trivial).
- Checkpointing: valor identico bit a bit; gradiente, diferencia relativa 3.5e-15 con el
  tramo por defecto y 0 con tramo 7.
- No previsto en el plan: los tests nuevos tardan 78 s (se estimo ~1 min), casi todo
  compilacion; la bateria completa pasara de ~613 s a ~690 s.

### G1.2 y G1.3 Caso debil (predicciones, escritas antes de medir)
- Calibracion de E_tot (sobrepresion maxima en todo el dominio ~1 % con toda la energia
  en un intervalo): sin expansion seria dp = (gamma - 1) E_tot g_max, con
  g_max = 1 / (0.03 sqrt(2 pi)) = 13.3, es decir E_tot = 1.13e-3. Durante los 0.0125 del
  intervalo parte de la presion ya se ha ido (la onda recorre 0.54 anchuras): factor
  ~0.95. Prediccion: E_tot entre 1.1e-3 y 1.3e-3 (valor central 1.2e-3). El valor se
  redondea a dos cifras y se congela.
- Tiempo de un gradiente (640 pasos, con checkpointing): entre 1 y 3 s (en el plan,
  1.5-3 s con 1120 pasos).
- Gradiente frente a diferencias finitas (G1.2): prediccion de que NO cumple 1e-6 en
  h = 1e-7 y queda cerca del limite en 1e-6, por redondeo y no por ramas. La perdida es
  -(rho_c - 1) / escala con escala ~ 1e-3: el redondeo de rho_c (~1e-16 a 1e-15) pasa a
  ~1e-12 en la perdida, y la diferencia centrada lo divide por 2h: ~5e-6 en h = 1e-7,
  ~5e-7 en h = 1e-6, frente a un gradiente de orden 0.1-1. Con h entre 1e-5 y 1e-3
  deberia cumplir con margen (flujo suave, perturbaciones del estado ~ 1e-2 h).
- Suma de las 24 componentes del gradiente: 0 a redondeo (< 1e-10 de la mayor).
- Instante optimo: (a) a mano t* = 0.1127; (b) argmax de G_k = intervalo 10 (contando
  desde 1), con G_10 / G_9 ~ 1.005: empate; el retraso de un paso de la fuente puede
  decidirlo hacia el 9; (c) el maximo del reparto de Adam cae en el 9 o el 10 y la
  fraccion de energia en los dos intervalos mayores crece con las iteraciones.
- Linealidad: rho_c - 1 del reparto uniforme frente a la media de los G_k, desviacion
  < 1 % (cota fijada: 3 %).
- Mejor pulso cuadrado (300 casos): duracion de UN intervalo, el del argmax de G_k. En
  regimen lineal rho_c - 1 es la media de los G_k del pulso, y ninguna media supera al
  maximo. Consecuencia que se predice: en el caso debil Adam NO supera al mejor
  cuadrado; se acerca a el por debajo.

Medido (calibracion): E_tot = 1.1814e-3 da el 1 % exacto (prediccion 1.1e-3 a 1.3e-3:
cumplida); se congela `PULSO_E_WEAK = 1.2e-3` (sobrepresion maxima 1.016 %). La
sobrepresion maxima es la misma con la energia en cualquiera de los 24 intervalos.

Medido (G1.2, `python run_all.py pulso_grad`, `results/pulso_grad.json`; 640 pasos, perdida
normalizada, gradiente completo de las 24 incognitas, con checkpointing):

| h | error, theta uniforme | error, theta aleatorio | error que explica el ruido |
|---|---|---|---|
| 1e-1 | 1.27e-3 | 8.9e-4 | 9e-11 |
| 1e-2 | 1.27e-5 | 8.9e-6 | 9e-10 |
| 1e-3 | 1.27e-7 | 8.9e-8 | 9e-9 |
| 3.16e-4 | 4.9e-8 | 3.0e-8 | 2.8e-8 |
| 1e-4 | 1.4e-7 | 1.1e-7 | 9e-8 |
| 1e-5 | 6.1e-7 | 7.7e-7 | 9e-7 |
| 1e-6 (requisito) | 7.1e-6 | 8.4e-6 | 9e-6 |
| 3.16e-7 (requisito) | 3.5e-5 | 2.5e-5 | 2.8e-5 |
| 1e-7 (requisito) | 8.1e-5 | 9.3e-5 | 9e-5 |
| 1e-8 | 1.0e-3 | 7.1e-4 | 9e-4 |

- El gradiente NO cumple 1e-6 en ninguno de los tres h del requisito de la base. Cumple
  (< 1e-6) en h de 1e-5 a 1e-3 (uniforme) y de 1e-5 a 3.16e-3 (aleatorio).
- Por encima de 1e-3 el error es h^2 limpio (x100 por decada): no hay meseta de ramas.
- Por debajo de 1e-4 crece como 1 / h. Causa medida: redondeo. El ruido de la perdida
  (residuo respecto a la prediccion lineal con perturbaciones de 1e-9) tiene desviacion
  tipica 8.1e-13, que son 4.5 eps en rho_c; el error que ese ruido explica,
  sqrt(K) sigma / (sqrt(2) h |g|), coincide con el medido en todos los h <= 1e-4 (ultima
  columna). La perdida resta 1 a rho_c y divide por 1.24e-3: amplifica el redondeo ~800
  veces.
- Prediccion: acertada en el mecanismo y en "h = 1e-7 no cumple", fallada en la magnitud
  (prediccion 5e-7 en h = 1e-6 y 5e-6 en 1e-7; medido 7e-6 y 8e-5, unas 15 veces mas).
  Error de la prediccion: use sigma / (2 h) para UNA componente con gradiente de orden 1
  y olvide el factor sqrt(24) / |g| = 16 de la norma del gradiente completo.
- Suma de las 24 componentes del gradiente / mayor componente: -9.2e-16 y -6.3e-16.
- Tiempo: gradiente 1.82 s, simulacion 0.218 s (cociente 8.4). Prediccion 1-3 s: cumplida.
- Error de planificacion de Claude: se supuso que `jax.vmap` aceleraria los barridos. La
  parte tardo 576 s: cada lote de 48 simulaciones con `vmap` tarda ~19 s, mas que 48
  simulaciones sueltas (48 x 0.22 = 10.5 s). En esta malla y en CPU, `vmap` no ahorra
  tiempo; el coste de G1.3 y G2.3 se recalcula con este dato antes de lanzarlos.

### G1.3 Configuracion de Adam (fijada antes de lanzar, con el tiempo medido en G1.2)
- Adam con paso constante 0.05 desde theta = 0, 500 iteraciones (1.82 s por gradiente:
  ~15 min). No se alarga para forzar ningun resultado.
- Prediccion: Adam mueve cada theta ~0.05 por iteracion mientras el signo de su gradiente
  no cambie, asi que al final las diferencias entre thetas son de hasta ~25 y la fraccion
  de energia en los dos intervalos mayores pasa del 99 %; el reparto acaba casi entero en
  UN intervalo (el 9 o el 10).

Medido (G1.3, `python run_all.py pulso_debil`, 968 s, de ellos Adam 840 s;
`results/pulso_debil.json`, figura `results/pulso_debil.png`):

| Camino | Resultado |
|---|---|
| (a) a mano | t* = 0.1127, frontera entre los intervalos 9 y 10 |
| (b) respuesta lineal G_k | argmax en el intervalo 10; segundo, el 9; G_10 / G_9 = 1.0352 |
| (c) Adam, 500 iteraciones | maximo en el intervalo 10 (99.05 % de la energia); segundo, el 9 |

- G_k / media en los intervalos 6 a 13: 1.05, 2.10, 3.43, 4.44, 4.59, 3.79, 2.39, 1.10: parecido
  en los intervalos 8 a 11, como se esperaba.
- Prediccion "argmax = 10": cumplida. Prediccion "cociente ~1.005, empate legitimo":
  FALLADA. El cociente es 1.035 y la desviacion de linealidad 0.116 %, asi que
  1.035 > 1.0012 y el empate NO es legitimo: se exige que el maximo de Adam coincida con
  el argmax, y coincide (intervalo 10).
  Lo medido sobre ese fallo: el maximo de G_k (parabola en log G de los intervalos 9 a 11)
  esta en t = 0.1144, 0.0017 (2.2 pasos del solver) mas tarde que t* a mano, y la anchura
  temporal ajustada es 0.0262 frente a anchura / c0 = 0.0232. La estimacion a mano no
  tenia en cuenta nada que desplazara el maximo; la causa del desplazamiento no se ha
  medido.
- Fraccion de energia en los dos intervalos mayores (contiguos, 9 y 10), cada 50
  iteraciones: 0.083, 0.599, 0.946, 0.983, 0.991, 0.995, 0.996, 0.997, 0.998, 0.998,
  0.9984. Crece siempre; la perdida baja de forma monotona de -1 a -4.584. Prediccion
  (> 99 %, casi todo en un intervalo): cumplida.
- Linealidad: rho_c - 1 del reparto uniforme 1.238552e-3 frente a la media de los G_k
  1.237114e-3: desviacion +0.116 % (prediccion < 1 %, cota 3 %). En los 300 pulsos
  cuadrados, la mayor diferencia con la media de sus G_k es el 0.61 % del mayor G_k.
- Mejor pulso cuadrado de los 300: intervalo 10, duracion 1 (el argmax de G_k, como se
  predijo), rho_c - 1 = 5.6824e-3. Adam: 5.6772e-3, cociente 0.99909: en el caso debil la
  optimizacion NO supera al mejor cuadrado, se acerca por debajo (prediccion cumplida).
- Malla de produccion, toda la energia en el intervalo 10: balance de energia 9.0e-17,
  masa -1.1e-16, momento en x -1.6e-19, simetria respecto a x = 0.5 1.2e-14, uniformidad
  en y 0. Sobrepresion maxima 1.016 %, CFL maximo 0.292, rho minima 0.9937, p minima
  0.99999. Sin avisos.
- Entropia central final (p / rho^gamma): 1.0000000183 (Adam), 1.0000000185 (mejor
  cuadrado), 1.00000000007 (uniforme).
- Error de Claude en el primer resultado guardado: la "desviacion maxima de los cuadrados
  respecto a la prediccion lineal" se calculo como cociente y dio 2.7, porque en los
  pulsos tempranos G_k es practicamente 0 (cociente de dos numeros ~1e-9). Detectado al
  leer el JSON. Ahora es la diferencia en unidades del mayor G_k (0.61 %), recalculada
  sobre los datos guardados sin repetir simulaciones.

### Dos medidas antes de G2 (predicciones, escritas antes de medir)
1. Gradiente sin h: `jax.grad` (modo inverso, con checkpointing) frente a `jax.jacfwd`
   (modo directo) en los dos theta de G1.2. Prediccion: diferencia relativa
   ||g_inv - g_dir|| / ||g_inv|| < 1e-10 (del orden de 1e-13 a 1e-11: la perdida
   amplifica el redondeo ~800 veces).
2. Desplazamiento del maximo de G_k. Hipotesis (de la revision): la onda de amplitud
   finita viaja mas rapido que c0, a c0 + (gamma + 1) / 2 * u, y por eso el optimo esta en
   una emision posterior a t*. Medida: toda la energia en el intervalo 10, instante del
   maximo de rho_c(t) (parabola por los tres pasos mayores) con E_tot, E_tot / 10 y
   E_tot / 100; la simulacion se alarga a T = 0.625 (800 pasos, mismo dt) porque el maximo
   puede caer despues de 0.5. Desplazamiento = 0.5 / c0 - tiempo de viaje (desde el centro
   del intervalo, 0.11875).
   Prediccion: desplazamiento = a E_tot + b. Estimacion de a E_tot para E_tot = 1.2e-3:
   cada onda lleva la mitad de la sobrepresion (~0.5 %), u_pico ~ 0.005 / c0 = 3.9e-3,
   y (gamma + 1) / 2 * u_pico / c0 * 0.5 / c0 = 1.55e-3 (lo observado en G_k: 1.7e-3).
   b (parte numerica): |b| < un paso (7.8e-4), probablemente negativo.
   Con tres energias solo se podra decir "compatible con". Si no sale una recta, queda
   como causa no medida.

Medido (`python run_all.py pulso_medidas`, 52 s, `results/pulso_medidas.json`):

1. Modo inverso frente a modo directo (sin h), caso debil: diferencia relativa en norma
   3.1e-15 (theta uniforme) y 4.9e-15 (theta aleatorio); peor componente 3.3e-15 y
   4.6e-15. Prediccion (< 1e-10): cumplida con mucho margen. El gradiente de `jax.grad`
   es correcto a redondeo; lo que no cumple 1e-6 en h pequenos es la diferencia finita.
2. Llegada al centro con toda la energia en el intervalo 10 (T = 0.625, 800 pasos):

| E_tot | instante del maximo | tiempo de viaje | velocidad / c0 | desplazamiento | u del pico | estimacion (gamma+1)/2 u/c0 0.5/c0 |
|---|---|---|---|---|---|---|
| 1.2e-3 | 0.50430 | 0.38555 | 1.00453 | +1.75e-3 | 3.95e-3 | 1.58e-3 |
| 1.2e-4 | 0.50501 | 0.38626 | 1.00268 | +1.04e-3 | 4.03e-4 | 1.61e-4 |
| 1.2e-5 | 0.50512 | 0.38637 | 1.00240 | +9.27e-4 | 4.04e-5 | 1.62e-5 |

   - Ajuste desplazamiento = a E_tot + b: a = 0.677, b = +9.4e-4 (+1.2 pasos); residuos
     de los tres puntos -1.7e-6, +1.9e-5 y -1.7e-5 (un 2 % de la parte que depende de la
     energia). Con tres energias: compatible con una recta.
   - a es 0.51 veces la estimacion de la hipotesis (1.317). La parte que depende de la
     amplitud tiene el signo previsto, pero la mitad del tamano estimado: en E_tot = 1.2e-3
     son 8.1e-4 de los 1.75e-3, el 46 %.
   - El resto, b = +9.4e-4, NO depende de la amplitud y es positivo. Prediccion de Claude
     sobre b ("|b| < un paso, probablemente negativo"): fallada en el signo y en el tamano.
   - Conclusion: la velocidad de amplitud finita es compatible con algo menos de la mitad
     del desplazamiento del maximo de G_k; la otra mitad es independiente de la amplitud
     y su causa NO se ha medido. No se investiga mas.
   - Con E_tot = 1.2e-3 el maximo de rho_c llega en t = 0.5043, despues de T = 0.5.

### G2.1 Pulso fuerte (predicciones, escritas antes de medir; inicio de G2: 14:13)
Caso fuerte con N = 2480 pasos (el mayor multiplo de 40 por debajo de 2500; 62 pasos por
intervalo), tope |u| + 1.125 c <= 7.75.
- Que limita E_tot: la zona calentada, no el centro (alli sube la velocidad del sonido:
  p alta y rho baja; en x = 0, u = 0 por simetria, asi que el tope es c <= 6.9).
- E_tot maximo admisible: entre 0.2 y 1.5 (valor central 0.5). Estimacion gruesa: a
  volumen constante p = 1 + (gamma - 1) E_tot g_max = 1 + 8.9 E_tot daria E_tot <= 3; la
  zona se vacia mientras se calienta y eso lo baja.
- El caso mas desfavorable para el CFL puede NO ser el de un solo intervalo: un pulso
  largo sigue calentando una zona ya vaciada. Se comprueban los 24 de un intervalo y los
  300 cuadrados.
- Mach del choque al llegar al centro, con el mejor cuadrado en el E_tot elegido: entre
  1.2 y 1.5. Compresion central rho_c(T): entre 1.5 y 2.2, lejos de los limites 4 y 10.
- Rankine-Hugoniot: el salto de densidad medido detras del choque coincide con el que da
  su velocidad medida a mejor que un 5 %.
- El choque del ultimo intervalo NO llega al centro antes de T (necesitaria Mach medio
  > 1.94 para recorrer 0.5 en 0.2): no se alarga la ventana.

Medido (G2.1, `python run_all.py pulso_barrido`, 975 s, `results/pulso_barrido.json`; N = 2480,
mejor pulso cuadrado buscado para cada E_tot entre todos los pares (inicio, duracion)):

| Ventana | E_tot | mejor cuadrado (inicio, duracion) | rho_c(T) | s_c | Mach al llegar | llegada | CFL max. de todos los cuadrados | rho min. | llega el ultimo intervalo | admisible |
|---|---|---|---|---|---|---|---|---|---|---|
| T_p = 0.3, K = 24 | 0.2 | 16, 2 | 1.594 | 1.0095 | 1.239 | 0.4814 | 0.130 | 0.398 | no | si |
| | 0.4 | 17, 5 | 1.939 | 1.0258 | 1.345 | 0.4843 | 0.181 | 0.194 | no | si |
| | 0.8 | 20, 5 | 2.468 | 1.0720 | 1.545 | 0.4850 | 0.331 | 0.064 | SI | si |
| | 1.2 | 24, 1 | 2.743 | 1.1205 | 1.711 | 0.4801 | 0.530 | 0.027 | si | no |
| T_p = 0.45, K = 36 | 0.4 | 17, 5 | 1.939 | 1.0258 | 1.345 | 0.4843 | 0.189 | 0.179 | no | si |
| | 0.8 | 20, 5 | 2.468 | 1.0720 | 1.545 | 0.4850 | 0.375 | 0.051 | no | si |
| | 0.9 | 19, 7 | 2.580 | 1.0665 | 1.493 | 0.4836 | 0.435 | 0.039 | no | no |
| | 1.0 | 21, 5 | 2.682 | 1.0978 | 1.627 | 0.4853 | 0.502 | 0.030 | no | no |
| | 1.2 | 21, 6 | 2.889 | 1.1156 | 1.646 | 0.4847 | 0.656 | 0.018 | no | no |

- p minima 0.9999 en todos los casos; ningun valor no fisico en este barrido. (En una
  exploracion previa, fuera de `run_all.py`, con E_tot = 3.2 a 6.4 y K = 24 si aparecieron
  NaN y valores negativos en 1, 64 y 105 de los 300 cuadrados.)
- Eleccion. En la ventana del caso debil el mayor E_tot admisible del barrido es 0.8, y
  alli el choque del ultimo intervalo SI llega al centro antes de T (rho_c - 1 = 0.45 con
  toda la energia en el intervalo 24). Por tanto, CAMBIO respecto al caso debil: solo en
  el caso fuerte, ventana T_p = 0.45 con K = 36 (mismo Dt_k = 0.0125, 62 pasos por
  intervalo). Con esa ventana: E_tot = 0.8 (CFL maximo 0.375); 0.9 ya no cumple (0.435).
  El barrido va de 0.1 en 0.1 alrededor del limite: no se ha afinado mas.
- Criterio usado para "admisible", distinto de la letra de las instrucciones: CFL <= 0.4 y sin
  valores no fisicos en TODOS los pulsos cuadrados (666), no solo en los de un intervalo.
  Motivo medido: el caso mas desfavorable para el CFL no es un solo intervalo (0.227 con
  E_tot = 0.8) sino el pulso que ocupa toda la ventana (0.375), que sigue calentando una
  zona ya vaciada. Con el criterio de un solo intervalo se habria elegido un E_tot en el
  que el reparto uniforme, que es una de las partidas, incumple el CFL.
- Que limita E_tot: la zona calentada. Con el pulso de CFL maximo (toda la ventana), CFL
  local maximo 0.375 en x = 0.998, t = 0.450, con rho minima 0.051 y c maxima 6.45; en el
  centro (|x - 0.5| < 0.1), 0.093, con c maxima 1.46.
- Rankine-Hugoniot, mejor cuadrado con E_tot = 0.8: velocidad del frente entre x = 0.38 y
  0.46, 1.9944, Mach 1.5449; salto de densidad medido detras del frente 1.7353, el de ese
  Mach 1.7723: -2.1 %. Mach segun el salto de presion medido, 1.5206 (-1.6 %). El estado
  de detras se toma 6 celdas por detras de la punta y no es uniforme.
- El Mach no crece de forma monotona con E_tot (1.545, 1.493, 1.627 en 0.8, 0.9, 1.0)
  porque el mejor cuadrado cambia de forma entre energias.

Predicciones de G2.1:
- "Limita la zona calentada": cumplida. "E_tot maximo entre 0.2 y 1.5": cumplida (0.8).
- "El caso peor para el CFL puede no ser el de un intervalo": cumplida.
- "Rankine-Hugoniot a mejor que un 5 %": cumplida (-2.1 %).
- "Mach entre 1.2 y 1.5": fallada por poco (1.545). "Compresion entre 1.5 y 2.2":
  fallada (2.47).
- "El choque del ultimo intervalo no llega antes de T": FALLADA (llega con E_tot = 0.8;
  la estimacion suponia Mach medio < 1.94 y no conto con que cerca de la fuente el
  frente es mucho mas rapido). Consecuencia: ventana alargada.
- Error de planificacion ya anotado (vmap): los barridos se lanzan como simulaciones
  sueltas en 8 hilos (8 simulaciones en 1.6 s frente a 8.6 s en serie; resultados
  identicos bit a bit en rho_c).

Medido (G2.2, `python run_all.py pulso_grad_fuerte`, 346 s, `results/pulso_grad.json`, bloque
`fuerte`; E_tot = 0.8, T_p = 0.45, K = 36, 2480 pasos; gradiente completo de las 36
incognitas, con checkpointing):

| h | theta uniforme | mejor cuadrado (con un 1 % repartido) |
|---|---|---|
| 1e-2 | 1.1e-2 | 4.7e-4 |
| 1e-3 | 1.9e-4 | 8.6e-5 |
| 1e-4 | 2.0e-6 | 1.3e-7 |
| 1e-5 | 3.9e-8 | 6.0e-8 |
| 1e-6 | 7.7e-8 | 7.6e-7 |

- Ventana de h (de los cinco medidos) con error < 1e-6: 1e-5 y 1e-6 con theta uniforme;
  1e-4, 1e-5 y 1e-6 con el mejor cuadrado. No se han medido h menores que 1e-6.
- Modo inverso frente a modo directo (sin h): 6.5e-15 (uniforme) y 1.7e-14 (cuadrado).
- Suma de las componentes / mayor componente: -2.5e-16 y -4.3e-14.
- Tiempo: gradiente con checkpointing 7.30 s, simulacion 0.773 s (cociente 9.4). Sin
  checkpointing harian falta ~12 GB (estimacion con 157 estados por paso; el equipo tiene
  7 GB libres): no se mide. En el caso debil (640 pasos), donde si cabe: 1.89 s con
  checkpointing y 2.29 s sin el. Se usa el gradiente con checkpointing.
- Error de proceso de Claude: esta medida se lanzo SIN escribir antes su prediccion (la
  regla es prediccion escrita antes de cada medida). No hay prediccion previa de G2.2; no
  se reconstruye una despues de ver los numeros.
- La partida "mejor cuadrado" no es el cuadrado exacto: lleva un 1 % de la energia
  repartido por igual entre los 36 intervalos. Con el cuadrado exacto el softmax esta
  saturado y el gradiente respecto a los intervalos apagados es nulo.

### G2.3 Optimizacion del pulso fuerte (configuracion y predicciones, antes de lanzar)
- Metodo: L-BFGS (optax.lbfgs, memoria 10, busqueda lineal de zoom), partidas en serie:
  mejor cuadrado, uniforme, rampa, aleatoria. Presupuesto: 75 min (4500 s) en total,
  1125 s por partida. Con 7.3 s por gradiente, ~1.1 evaluaciones por iteracion y 0.8 s de
  la simulacion de control de cada iteracion (~9 s por iteracion): 110 iteraciones por
  partida, fijadas ahora. Si una partida agota su parte del presupuesto, se corta.
- Criterio de parada alternativo (decidido en la revision): si la busqueda lineal pasa de 5 evaluaciones por
  iteracion de media o la perdida no baja en 10 iteraciones, Adam (paso 0.05) desde el
  mejor cuadrado y desde uniforme con el presupuesto que quede.
- Prediccion, forma: SI, rampa creciente. Potencia nula al principio, un tramo activo
  que acaba entre los intervalos 22 y 26, potencia creciente dentro del tramo y maximo
  al final (centro de energia del tramo activo > 0.5): primero una compresion debil y
  despues ondas mas fuertes que la alcanzan cerca del centro.
- Prediccion, numeros: rho_c del optimo entre 2.8 y 3.3 (mejor cuadrado: 2.468); s_c
  entre 1.03 y 1.06 (mejor cuadrado: 1.072). Criterio de exito (mas densidad y menos
  entropia que el mejor cuadrado): se cumple.
- Prediccion, partidas: cuadrado, uniforme y rampa acaban a menos de un 2 % entre si en
  rho_c, pero NO en el mismo pulso (diferencias de fraccion > 0.01): 110 iteraciones no
  bastan para converger. La aleatoria, peor o igual.
- Prediccion, metodo: menos de 2 evaluaciones por iteracion de media; no hace falta el
  criterio de parada alternativo. CFL maximo del optimo < 0.4.

Medido (G2.3, `python run_all.py pulso_fuerte`, 4518 s; `results/pulso_fuerte.json`, figura
`results/pulso_fuerte.png`). Presupuesto de 75 min agotado; las dos ejecuciones de Adam
NO han convergido.

| Ejecucion | Iteraciones | Evaluaciones | Tiempo | rho_c(T) | s_c | CFL max. | rho min. | norma del gradiente al final |
|---|---|---|---|---|---|---|---|---|
| Mejor cuadrado del barrido (referencia) | - | - | - | 2.4683 | 1.0720 | 0.232 | 0.192 | - |
| L-BFGS desde el mejor cuadrado | 70 | 132 | 1019 s | 2.5356 | 1.0423 | 0.236 | 0.190 | 4.3e-10 |
| Criterio de parada alternativo: Adam desde el mejor cuadrado | 211 | 211 | 1730 s | 2.5919 | 1.0093 | 0.295 | 0.115 | 1.3e-2 |
| Criterio de parada alternativo: Adam desde uniforme | 207 | 207 | 1699 s | 2.4712 | 1.0429 | 0.230 (0.375 en la partida) | 0.051 en la partida | 1.4e-2 |

(Norma del gradiente en las partidas: 0.099 en el mejor cuadrado y 0.313 en uniforme.)

- Criterio de parada alternativo activado en la primera partida. L-BFGS cumplio la condicion "la perdida no baja
  en 10 iteraciones" en la iteracion 70. Medido despues: no era un atasco de la busqueda
  lineal (1.89 evaluaciones por iteracion de media, maximo 20 en una) sino CONVERGENCIA a
  un punto estacionario: la norma del gradiente alli es 4.3e-10 (0.099 en la partida) y
  rho_c no cambia desde la iteracion 60. Ese punto tiene la energia en tres intervalos
  (57 % en el 20, 12 % en el 23, 31 % en el 24) y el resto con fraccion ~0: con softmax,
  un intervalo apagado tiene gradiente nulo. La condicion del criterio de parada alternativo, tal como se fijo,
  no distingue convergencia de atasco; se aplico tal cual.
- Consecuencia: las partidas "rampa" y "aleatoria" NO se han ejecutado (ni con L-BFGS ni
  con Adam): el criterio de parada alternativo las sustituyo por Adam desde el mejor cuadrado y desde uniforme.
- Mejor resultado: Adam desde el mejor cuadrado. rho_c = 2.5919 frente a 2.4683 del mejor
  cuadrado (+5.0 %) y s_c = 1.0093 frente a 1.0720. Criterio de exito fijado de antemano
  (mas densidad y menos entropia central que el mejor cuadrado con la misma energia):
  CUMPLIDO. Sigue subiendo al cortar (+1e-4 por iteracion en las ultimas 10).
- Adam desde uniforme llega a 2.4712 (+0.1 % sobre el mejor cuadrado) con s_c = 1.0429, y
  tambien sigue subiendo (+1.7e-4 por iteracion).
- Las ejecuciones NO acaban en el mismo pulso: diferencia maxima de fraccion entre ellas
  0.43, 0.45 y 0.56; rho_c entre 2.471 y 2.592 (4.8 % de diferencia).
- Forma del mejor resultado: energia entre los intervalos 10 y 24 (99.95 %), nada antes
  de t = 0.11 ni despues de 0.30; maximo en el ultimo intervalo activo (el 24, 30.4 %);
  centro de energia del tramo activo en 0.77 (0 = principio, 1 = final). Fracciones (%)
  de los intervalos 12 a 24: 0.6, 2.6, 6.6, 2.0, 1.2, 2.7, 11.3, 0.4, 14.4, 5.2, 9.5,
  12.8, 30.4. Creciente en conjunto, NO monotona (10 subidas y 4 bajadas).
- Choque de cabeza y Rankine-Hugoniot:
  - Mejor cuadrado: Mach al llegar al centro 1.545, llegada en t = 0.4850; un choque de
    ese Mach comprime 1.772 y con su reflexion 2.861 (s = 1.0844). Medido en T = 0.5:
    2.468 y s_c = 1.072 (T llega 0.015 despues del choque; la ventana no esta toda
    detras del choque reflejado).
  - Mejor resultado: el frente de cabeza es debil, Mach 1.113 (llegada 0.4784); un choque
    de ese Mach y su reflexion darian solo 1.355 (s = 1.0017). La densidad medida, 2.592,
    es casi el doble: la compresion no la hace un choque y su reflexion, sino una
    sucesion de ondas detras del frente de cabeza, con entropia central 1.0093. El
    seguimiento del frente es aqui menos fiable (residuo del ajuste 2.1e-3 frente a
    2.0e-4 en el cuadrado; salto de densidad medido un 6 % mayor que el de su Mach).
  - Contexto: limites de Mach infinito con gamma = 5/3, 4 (un choque) y 10 (con
    reflexion). Los dos casos quedan muy lejos.
- Sin valores no fisicos en ninguna iteracion (rho minima 0.051, p minima 0.99997); CFL
  maximo 0.375, en la partida uniforme. No se hace G2.4 (van Leer).

Predicciones de G2.3:
- "Rampa creciente, tramo activo que acaba entre los intervalos 22 y 26, maximo al final,
  centro de energia > 0.5": cumplida (acaba en el 24, maximo en el 24, 0.77), con el
  matiz de que no es monotona.
- "rho_c entre 2.8 y 3.3": FALLADA (2.592; la optimizacion no ha convergido, asi que no
  se sabe cuanto falta). "s_c entre 1.03 y 1.06": FALLADA, es menor (1.0093).
- "Criterio de exito: se cumple": cumplida.
- "Las partidas acaban a menos de un 2 % entre si pero no en el mismo pulso": la primera
  mitad FALLADA (4.8 %), la segunda cumplida; solo hay dos partidas distintas.
- "Menos de 2 evaluaciones por iteracion; no hace falta el criterio de parada alternativo": la primera mitad
  cumplida (1.89), la segunda FALLADA.
- "CFL maximo del optimo < 0.4": cumplida (0.295).
- Error de Claude en la figura: la primera version rotulaba el mejor resultado como
  "L-BFGS" y el panel de la historia como "cuatro partidas"; es Adam y son tres
  ejecuciones. Detectado al mirar la figura; corregido antes del commit.

## Ampliacion, sesion autonoma (2026-12-05, desde las 16:20)

### Punto 1. Condiciones de optimo en el simplex (prediccion, antes de medir)
En el simplex (sum s_k = 1, s_k >= 0), un maximo local de rho_c exige la misma derivada
d rho_c / d P_k en todos los intervalos activos y una derivada menor o igual en los
apagados. Se calcula d rho_c / d P_k (respecto a la potencia de cada intervalo, no a
theta) en los tres puntos finales de G2.3. lambda = media de las derivadas de los
activos (s_k > 1e-3) ponderada por s_k.
- Hipotesis (de la revision): L-BFGS se paro por saturacion del softmax, no en un optimo.
- Prediccion: en el punto de L-BFGS SI hay algun intervalo con s_k < 1e-3 con derivada
  mayor que lambda (probablemente entre los intervalos 19 y 23, junto a los activos), y la
  diferencia entre la mayor y la menor derivada de sus tres intervalos activos es
  practicamente nula (< 1e-6 de lambda), porque alli el gradiente en theta es 4e-10.
  Conclusion esperada: artefacto de la parametrizacion.
- En los dos puntos de Adam (no convergidos): diferencia entre activos del orden del 10 %
  de lambda y tambien algun apagado por encima de lambda.

Medido (punto 1, `python run_all.py pulso_simplex`, 36 s, `results/pulso_simplex.json`):

| Punto final | Intervalos activos (s_k > 1e-3) | lambda | Mayor exceso de un apagado sobre lambda | Apagados por encima de lambda | Mayor - menor derivada entre activos |
|---|---|---|---|---|---|
| L-BFGS (mejor cuadrado) | 20, 23, 24 | 0.02376 | +0.00856 (+36 %) en el intervalo 10 (s = 1.1e-12) | 12: del 8 al 19 | 9.9e-12 (4.2e-10 de lambda) |
| Adam (mejor cuadrado) | del 10 al 24 | 0.01916 | -0.00298 (-16 %) en el intervalo 9 (s = 3.3e-4) | ninguno | 1.4e-3 (7.2 % de lambda); mayor en el 22, menor en el 10 |
| Adam (uniforme) | 10, 11 y del 16 al 24 | 0.01642 | +0.00382 (+23 %) en el intervalo 13 (s = 3.7e-4) | 4: del 12 al 15 | 6.2e-3 (38 % de lambda); mayor en el 20, menor en el 10 |

(Derivadas d rho_c / d P_k, densidad por unidad de potencia de un intervalo.)

- Conclusion: el punto de L-BFGS NO es un optimo del simplex, es un artefacto de la
  parametrizacion. Entre sus tres intervalos activos las derivadas son iguales (4e-10 de
  lambda), pero doce intervalos apagados (del 8 al 19) tienen una derivada mayor que
  lambda, hasta un 36 %: pasarles energia subiria rho_c. El softmax no puede: con
  s_k ~ 1e-12 el gradiente respecto a theta_k es s_k veces esa diferencia. Hipotesis de
  la revision: confirmada.
- Los dos puntos de Adam tampoco son optimos (no han convergido): entre sus activos las
  derivadas difieren un 7 % y un 38 % de lambda. En el de Adam desde el mejor cuadrado
  ningun apagado supera a lambda; en el de uniforme, cuatro (del 12 al 15).
- Prediccion: cumplida en lo esencial (hay apagados por encima de lambda; dispersion
  entre activos < 1e-6 en L-BFGS; Adam sin converger). Fallos de detalle: los intervalos
  no son "entre el 19 y el 23" sino del 8 al 19, con el maximo en el 10; en Adam desde el
  mejor cuadrado no hay ningun apagado por encima de lambda (se predijo que si); y la
  dispersion de Adam desde uniforme es del 38 %, no "del orden del 10 %".

### Punto 2. Partida rampa con Adam (prediccion, antes de lanzar)
Adam (paso 0.05) desde la rampa (fraccion proporcional a k, k = 1..36), 211 iteraciones
(las de Adam desde el mejor cuadrado; la de uniforme hizo 207), sin alargar. Limite 40 min.
- Prediccion, forma: SI acaba en una rampa creciente (tramo activo que termina en el
  intervalo 24 +- 1, centro de energia del tramo activo > 0.5), pero NO en el mismo pulso
  que Adam desde el mejor cuadrado: distancia maxima de fracciones > 0.1.
- Prediccion, numeros: rho_c entre 2.40 y 2.55, por debajo de Adam desde el mejor
  cuadrado (2.592): la rampa empieza con el 54 % de la energia despues del intervalo 24,
  que no llega al centro antes de T, y tiene que traerla antes, como la partida uniforme
  (que acabo en 2.471). s_c entre 1.02 y 1.05.
- Prediccion, CFL: el maximo se da en la partida (energia concentrada al final, sobre una
  zona ya vaciada): entre 0.35 y 0.45. Puede pasar de 0.4 y saltar el aviso: la rampa no
  estaba entre los 666 cuadrados con los que se eligio E_tot.

Medido (punto 2, `python run_all.py pulso_rampa`, 1741 s; `results/pulso_fuerte_rampa.json`,
figura nueva `results/pulso_fuerte_rampa.png`; `pulso_fuerte.json` y `pulso_fuerte.png` no se
tocan). Adam, paso 0.05, 211 iteraciones (1716 s), sin alargar. Tabla de G2 completa:

| Ejecucion | Iteraciones | rho_c(T) | s_c | CFL max. final | CFL max. en el camino |
|---|---|---|---|---|---|
| Mejor cuadrado del barrido (referencia) | - | 2.4683 | 1.0720 | 0.232 | - |
| L-BFGS desde el mejor cuadrado | 70 | 2.5356 | 1.0423 | 0.236 | 0.238 |
| Adam desde el mejor cuadrado | 211 | 2.5919 | 1.0093 | 0.295 | 0.295 |
| Adam desde uniforme | 207 | 2.4712 | 1.0429 | 0.230 | 0.375 |
| Adam desde rampa | 211 | 2.4560 | 1.0490 | 0.239 | 0.366 |

- La rampa sube de 1.3823 a 2.4560 y se queda un 0.5 % POR DEBAJO del mejor cuadrado
  (con menos entropia: 1.049 frente a 1.072). No cumple por si sola el criterio de exito.
  Sigue subiendo al cortar, mas despacio que las otras (+5.3e-5 por iteracion).
- Forma: energia entre los intervalos 10 y 24 (99.4 %), maximo en el 22 (50 %), centro de
  energia del tramo activo 0.85; 10 subidas y 4 bajadas.
- Distancia maxima de fracciones: 0.41 a Adam desde el mejor cuadrado, 0.15 a Adam desde
  uniforme, 0.57 al punto de L-BFGS. Uniforme y rampa acaban en pulsos parecidos entre si
  (maximo en el 22, rho_c 2.471 y 2.456) y distintos del de la partida mejor cuadrado.
- CFL maximo 0.366 (en la iteracion 1); rho minima en el camino 0.059; sin valores no
  fisicos ni avisos.
- Predicciones: las cuatro cumplidas (rampa creciente que acaba en el intervalo 24, pero
  no el mismo pulso; rho_c entre 2.40 y 2.55; s_c entre 1.02 y 1.05; CFL maximo entre
  0.35 y 0.45, en la partida). Matiz: el maximo de potencia no esta en el ultimo
  intervalo activo sino en el 22.

### Punto 3 (2026-12-05): pytest completo, README y limitaciones

Prediccion (antes de lanzarlo): 131 tests (111 + 16 de `test_drive.py` + 4 de
`test_shock.py`), todos pasan, unos 690 s (613 s de la base + 78 s de los nuevos).

Medido (`env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q`,
portatil enchufado, lanzado a las 17:01:49):

    131 passed in 668.09s (0:11:08)

Acierto en el numero y en que pasan; el tiempo, 22 s menos que la suma prevista.

Error de Claude al escribir el README: la primera redaccion decia que el grupo `pulso`
no entra en `python run_all.py` sin argumentos. Es falso: sin argumentos se ejecutan
todas las partes de `PARTS`, incluidas las de la ampliacion. Detectado al leer el `main` de
`run_all.py` antes del commit; corregido en el README (no se ha cambiado el codigo).

Limitaciones de la ampliacion, cada una con su medida: fichero de limitaciones de `report/`
(retirado en el cierre de la entrega; quedan en la seccion 7.8 del notebook).

### Punto 4 (2026-12-05): refinamiento del desplazamiento de G1. Prediccion ANTES de medir

Medida: el mismo pulso de `pulso_medidas` (toda la energia en el intervalo 10, E_tot / 100
= 1.2e-5, T = 0.625), con nx = 128, 256 y 512 y el mismo CFL (400, 800 y 1600 pasos;
8, 16 y 32 pasos por intervalo); instante del maximo de rho_c y desplazamiento
0.5 / c0 - (t_max - t_emision). A esta amplitud la parte de amplitud finita es
a * E_tot = 8e-6, despreciable frente a los 9.3e-4 medidos en nx = 256.

Criterio, fijado antes:
- desplazamiento que baja ~4 veces al duplicar nx (~ dx^2): error de fase del esquema;
- baja ~2 veces (~ dx, constante en pasos del solver): error de primer orden (la fuente
  se suma despues de cada paso, o el recorte del limitador en el maximo);
- no cambia: no es del esquema (geometria de la fuente y de la ventana, o la estimacion).

Prediccion de Claude: cambia al refinar y baja, con un factor entre 2 y 4 por cada
duplicacion (nx = 128: entre 1.9e-3 y 3.7e-3; nx = 512: entre 2.3e-4 y 4.6e-4). Apuesta
concreta: mas cerca de 2 (constante en pasos, ~ +1.2 pasos en las tres mallas).
Duda escrita antes de medir: el signo. Sumar la fuente al final del paso retrasa la
emision dt / 2 y daria desplazamiento negativo, y lo medido es positivo; por eso la
prediccion del factor 2 es debil.

Medido despues (`python run_all.py pulso_refino`, 8 s, `results/pulso_refino.json`):

         nx   pasos  celdas   CFL     t_max     desplaz.   en pasos   rho_c max - 1
        128    400     6   0.2905  0.503132  +2.917e-03  +1.867   5.4322e-05
        256    800    10   0.2905  0.505121  +9.273e-04  +1.187   5.8417e-05
        512   1600    20   0.2905  0.505878  +1.700e-04  +0.435   5.8910e-05
       cocientes del desplazamiento: 128/256 = 3.145, 256/512 = 5.456
       Richardson con las tres mallas: orden 1.39, limite -2.96e-04 (extrapolacion, sin residuo)

- La fila de nx = 256 repite la de `pulso_medidas` (+9.27e-4).
- Acierto: el desplazamiento cambia al refinar y baja (17 veces entre 128 y 512). Segun
  el criterio fijado antes, es error del esquema, no de la geometria ni de la estimacion.
- Acierto a medias: el factor 128/256 (3.1) cae en el intervalo previsto; el 256/512
  (5.5) no (nx = 512 previsto entre 2.3e-4 y 4.6e-4, medido 1.7e-4).
- Fallo: la apuesta concreta. No es constante en pasos (+1.87, +1.19, +0.43): no es un
  error proporcional a dt. Tampoco es dx^2 limpio (los cocientes serian 4 y 4).
- No medido: el orden y el limite. Los dos cocientes son distintos, asi que tres mallas
  no bastan; la extrapolacion (orden 1.39, limite -3.0e-4) no tiene residuo y no se usa
  como resultado. No se sabe si el desplazamiento tiende a 0 o a un valor pequeno.
- Diferencia entre mallas que no es solo resolucion: la ventana |x - 0.5| < 0.02 tiene
  6, 10 y 20 celdas (anchura 0.047, 0.039 y 0.039): en nx = 128 es un 20 % mas ancha.
- Primera ejecucion: la columna "celdas" salia 0 (contaba la suma de los pesos
  normalizados, no las celdas). Corregido antes del commit; los demas numeros no cambian.

### Punto 5 (2026-12-05): repeticion completa del grupo pulso (`--sufijo=_rerun`)

Error de proceso de Claude: la prediccion NO se escribio en este log antes de lanzar la
repeticion. Lo unico escrito antes (commits `8e19563` y `07e3890`, README y
fichero de limitaciones) era que `pulso_fuerte` se corta con el reloj y que repetirlo puede
dar otro numero de iteraciones de Adam. Lo que sigue se redacto despues de ver el
resultado y no cuenta como prediccion: mismos numeros en lo que no depende del reloj y
tiempos dentro de un 10 %. (La primera redaccion de esta entrada, en el commit
`36d5681`, la presentaba como prediccion previa; corregido aqui.)

Lanzado a las 17:15 con `systemd-inhibit --what=sleep:idle nohup`, portatil enchufado al
empezar y al acabar. `python run_all.py pulso --sufijo=_rerun`, salida `exit=0`:

    parte              original   repeticion
    pulso_grad             576 s      509 s
    pulso_medidas           52 s       48 s
    pulso_debil            968 s      973 s
    pulso_barrido          975 s      970 s
    pulso_grad_fuerte      346 s      348 s
    pulso_fuerte          4518 s     4521 s
    pulso_simplex           36 s       34 s
    pulso_rampa           1741 s     1742 s
    pulso_refino             8 s        8 s
    total                9220 s     9152 s   (el original es la suma de ejecuciones sueltas)

Comparacion hoja a hoja de los JSON (original frente a `_rerun`):

- `pulso_medidas`, `pulso_debil`, `pulso_barrido`, `pulso_refino`: identicos bit a bit
  (salvo los campos de tiempo).
- `pulso_grad`: identicos salvo los tiempos. Gradiente / simulacion: 8.36 -> 8.53 (debil),
  9.45 -> 9.18 (fuerte). La comparacion de tiempos del caso debil con y sin
  checkpointing cambia de signo: original 1.89 s (con) frente a 2.29 s (sin);
  repeticion 2.29 s (con) frente a 2.09 s (sin). "Con checkpointing es mas rapido en el
  caso debil" NO es reproducible con una sola medida de cada; queda como no establecido.
- `pulso_fuerte`: L-BFGS identico (70 iteraciones, 132 evaluaciones, todo el historial bit
  a bit). Adam desde uniforme identico (207 iteraciones). Adam desde el mejor cuadrado:
  210 iteraciones en vez de 211; las 210 comunes, identicas bit a bit. Punto final:
  rho_c 2.591808 frente a 2.591941 (-5.1e-5 relativo), s_c 1.00956 frente a 1.00933,
  CFL 0.29482 frente a 0.29485, fracciones distintas hasta en 1.9e-3; ganancia sobre el
  mejor cuadrado +5.002 % frente a +5.008 %; criterio de exito, igual (se cumple).
  Mach del frente 1.117 frente a 1.113.
- `pulso_simplex`: puntos de L-BFGS y de Adam-uniforme identicos. Punto de Adam-cuadrado
  (una iteracion antes): la dispersion de las derivadas entre intervalos activos es
  12.7 % en vez de 7.2 %; ningun apagado por encima de los activos en los dos.
- `pulso_fuerte_rampa`: identico (211 iteraciones); solo cambian las dos hojas que comparan
  con el punto de Adam-cuadrado.

Lo escrito antes (otro numero de iteraciones de Adam) se cumplio en una de las tres
ejecuciones de Adam con reloj. `pulso_grad` tardo un 12 % menos. Dato nuevo: la dispersion del punto de Adam-cuadrado
pasa de 7 % a 13 % con una sola iteracion de diferencia, es decir, ese numero oscila de
una iteracion a otra y no mide lo cerca que esta del optimo.

### Cierre de la sesion autonoma (2026-12-05)

pytest repetido sobre el codigo final (commit `36d5681`, despues de anadir `pulso_refino`):

    131 passed in 659.56s (0:10:59)

Resumen de la sesion: fichero de resumen de `report/` (retirado en el cierre de la entrega).

## Ampliacion: decisiones tras el resumen (2026-12-06)

Decisiones de las instrucciones de hoy: (1) el caso fuerte se presenta como mejor pulso
encontrado, cota inferior del optimo, sin mas iteraciones; (2) la parametrizacion softmax
se queda, como limitacion documentada; (3) el caso debil se mantiene en la malla de 256;
(4) al notebook ira solo `pulso_fuerte.png`, la rampa como fila de la tabla; (5)
`run_all.py` sin argumentos calcula la base y redibuja la ampliacion; (6) los `*_rerun` se
resumen en un fichero de reproducibilidad de `report/` (hoy, en el `README.md`) y se retiran; (7) Adam con numero de
iteraciones fijo (211), sin repetir las ejecuciones hechas.

### Decision 3: los 24 G_k con nx = 512. Prediccion ANTES de medir

Medida: toda la energia (E_tot = 1.2e-3) en un intervalo cada vez, nx = 512, 1280 pasos
(mismo CFL que 256 con 640), T = 0.5; G_k = rho_c(T) - 1.
- Prediccion de las instrucciones: argmax en el intervalo 10, porque con b -> 0 la parte de
  amplitud (a E_tot ~ 8e-4) deja el pico en ~0.1135, dentro del intervalo 10 (que empieza
  en 0.1125).
- Anadido de Claude: el segundo sigue siendo el 9 y el cociente G_10 / G_9 baja respecto a
  la malla de 256 (1.035): entre 1.005 y 1.03, porque el pico queda mas cerca de la
  frontera entre los dos intervalos (con b = 1.7e-4, pico ~0.1137).

### Decision 2 (opcional): L-BFGS reiniciado. Prediccion ANTES de medir

Medida: L-BFGS (misma configuracion que G2.3) desde el punto final de L-BFGS mezclado con
un 1 % de energia uniforme: s = 0.99 s_LBFGS + 0.01 / 36. Limite 20 min: presupuesto de
900 s de optimizacion, 110 iteraciones como maximo, mismos criterios de parada.
- Prediccion de las instrucciones: vuelve a subir por encima de 2.5356.
- Anadido de Claude: la mezcla por si sola (iteracion 0) deja rho_c a menos de 0.01 de
  2.5356 (por encima o por debajo); en 900 s acaba entre 2.55 y 2.60, sin llegar a un
  optimo del simplex, y puede volver a pararse en otro punto con intervalos apagados.

Medido, decision 3 (`python run_all.py pulso_debil_512`, 8 s, `results/pulso_debil_512.json`):

       nx256: 640 pasos; argmax de G_k en el intervalo 10, segundo el 9; G_10 / G_9 = 1.0352; maximo de la parabola por los tres G_k de alrededor en t = 0.1145
       nx512: 1280 pasos; argmax de G_k en el intervalo 10, segundo el 9; G_10 / G_9 = 1.0331; maximo de la parabola por los tres G_k de alrededor en t = 0.1142
       intervalos 8 a 12, nx = 256: ['4.2408e-03', '5.4892e-03', '5.6824e-03', '4.6867e-03', '2.9622e-03']
       intervalos 8 a 12, nx = 512: ['4.2809e-03', '5.5970e-03', '5.7821e-03', '4.6443e-03', '2.8603e-03']
       diferencia maxima entre mallas, relativa al mayor G_k: 1.90e-02; CFL maximo en 512: 0.2922

- Prediccion de las instrucciones (argmax en el 10): cumplida. El intervalo optimo del caso debil
  NO cambia al refinar: la eleccion del 10 frente al 9 en la malla de 256 no la decide el
  error del esquema.
- Anadido de Claude: el segundo es el 9 (acierto); el cociente G_10 / G_9 = 1.0331 queda
  fuera del intervalo previsto (1.005 a 1.03), por poco: casi no baja (1.0352 -> 1.0331).
- Lo que no encaja con el argumento de la prediccion: el pico interpolado apenas se mueve
  (0.1145 -> 0.1142, 3e-4), cuando el desplazamiento del maximo de rho_c medido en
  `pulso_refino` baja 7.6e-4 de 256 a 512. No se ha medido por que; la parabola por tres
  medias de intervalo de 0.0125 es una interpolacion gruesa y no vale como medida del
  instante optimo. Queda sin causa: la ventaja del intervalo 10 sobre el 9 (3.3 %) no esta
  explicada por la estimacion a mano mas la amplitud finita.
- Los G_k cambian hasta un 1.9 % (del mayor) entre las dos mallas.

Correccion de una afirmacion de Claude (2026-12-05, fichero de limitaciones, punto 5): decia
que "en la malla de 256 el intervalo optimo del caso debil (el 10 frente al 9) lo decide
un error numerico de 1,2 pasos". Era una inferencia sin medida y la medida de hoy la
desmiente: con nx = 512 el maximo sigue en el 10 con casi el mismo cociente. Retirada.

Medido, decision 2 (`python run_all.py pulso_reinicio`, 944 s en total, lanzado con
systemd-inhibit y nohup, portatil enchufado; `results/pulso_reinicio.json`):

       L-BFGS reiniciado: 41 iteraciones, 116 evaluaciones, 882 s, parada: criterio de parada alternativo: la perdida no baja en 10 iteraciones; rho_c antes de mezclar 2.5356, con la mezcla 2.5288, final 1.9541; s_c 1.0190; CFL maximo final 0.272, en el camino 0.272; rho minima en el camino 0.1265
       simplex: activos [9, 10, 20, 23, 24]; apagados por encima de lambda: [13, 14, 15, 16, 17, 18, 19, 21, 22] (mayor exceso +74.9% en el 16); dispersion entre activos 1.2e+00 de lambda; optimo del simplex: False

    rho_c por iteracion: 2.5288 (mezcla), 2.5346 (it. 9), 2.5356 (it. 15) ... 2.5356 (it. 39),
    2.5432 (it. 40), 1.9541 (it. 41)
    evaluaciones de la busqueda lineal: 1-3 hasta la it. 22; 14 (it. 23), 8 (it. 27),
    13 (it. 34), 19 (it. 40), 20 (it. 41, el maximo)

- Prediccion de las instrucciones (vuelve a subir por encima de 2.5356): cumplida solo en una
  iteracion. Durante 39 iteraciones L-BFGS vuelve al mismo valor (2.53558918 frente a
  2.53558916) y se queda; en la iteracion 40 sube a 2.5432; en la 41 la busqueda lineal
  agota sus 20 evaluaciones y deja 1.9541, y el criterio de parada corta. El punto final
  guardado NO esta por encima de 2.5356.
- Anadido de Claude: la mezcla deja rho_c a menos de 0.01 (acierto: -0.0068); "acaba entre
  2.55 y 2.60" (fallo: maximo 2.5432, final 1.9541); "sin llegar a un optimo del simplex"
  (acierto, pero por un fallo de la busqueda lineal, no previsto).
- Defecto de la medida: `_pulso_optimize` guarda el ultimo punto, no el mejor, y no guarda
  el reparto de cada iteracion; las condiciones del simplex del JSON son las del punto de
  1.9541 y no dicen nada del de 2.5432. No se repite: el limite eran 20 minutos.
- Causa del fallo de la busqueda lineal: no medida.
## Pendientes de la base (2026-12-06, etiqueta `base-v1.2`)

Los cinco pendientes anotados al cerrar `base-v1.1`:

1. Figuras del notebook: quitada la linea "requisito 1e-6" de la figura de las derivadas
   direccionales (el requisito es del gradiente completo); etiquetas en las barras de
   color de la figura de campos del problema B.
2. Conclusion 1: "(entre 5e-9 y 4,4e-7)" era el intervalo de unsplit; con split, los
   errores en los tres h del requisito van de 5,9e-8 a 4,4e-7 (`results/gradcheck.json`).
3. Problema A: "precision de maquina" sustituido por los errores medidos de los parametros
   escalados: 8e-11 en la partida nominal (`opt_params.json`) y de 3e-10 a 7,7e-9 en las 8
   partidas (`opt_multistart.json`). Estaba en dos sitios (resumen y conclusion 4); el
   segundo se encontro al comprobar el notebook ya ejecutado y obligo a repetir la
   ejecucion.
4. `python run_all.py sod` guarda `results/sod.json`: errores L1 y rebase con los tres
   limitadores y 100, 200 y 400 celdas (15 s). Van Albada sobre van Leer: +15,9 % (rho),
   +18,7 a +19,4 % (u), +23,1 a +23,2 % (p); rebase de la densidad 2,7e-5, 4,1e-5 y
   6,1e-5; cero con van Leer y minmod. Coincide con lo que ya decia el notebook.
5. README y CLAUDE.md: tests ~10 min (613 s).

Comprobaciones (portatil enchufado, lanzadas con systemd-inhibit y nohup):
- `notebooks/tarea15.ipynb` con `QUICK = True`: ejecutado sin errores en 3 min 7 s (y otra
  vez, tras el segundo retoque del punto 3).
- `python tools/build_notebook.py`: notebook de entrega ejecutado fuera del repositorio,
  186 s, 0 errores; copiado a `entrega/` junto con su HTML.
- pytest de la base: `111 passed in 582.66s (0:09:42)`. Despues del segundo retoque del
  notebook (solo texto) se repitio `tests/test_build_notebook.py`, no la bateria entera.

## Union de la base y la ampliacion (2026-12-06, commit `c6a0a97`)

- `master` (`base-v1.2`) unido en la rama de la ampliacion: conflictos en `CLAUDE.md` (hoja de ruta),
  `README.md` (lineas de pytest y de `run_all.py`) y este log (dos anadidos al final);
  resueltos conservando los dos lados. `run_all.py` se unio sin conflicto.
- pytest completo despues de la union: `131 passed in 656.15s (0:10:56)`.
- No se ha repetido ningun calculo de la ampliacion despues de la union. Lo unico de la base que
  toca a la ampliacion es `run_all.py` (parte `sod`), que no interviene en sus resultados.

## Cierre de la ampliacion, sesion autonoma (2026-12-08, desde las 19:15)

Rama de trabajo creada desde el commit `c6a0a97`. Partes nuevas en el
grupo `cierre` de `run_all.py`, que no se ejecuta por defecto ni con el grupo `pulso`.
Funciones anadidas al final de `src/dcfd/drive.py` (nada modificado): `interval_power`,
`simulate_history_of_power`, `ramp_fractions`, `maximize_on_simplex`.

### Punto 1. Optimo en el simplex con SLSQP (prediccion de 1b, 1c y 1d, antes de medir)

Error de proceso de Claude en 1a: la prueba del caso debil se lanzo ANTES de escribir
ninguna prediccion (era la primera prueba de `maximize_on_simplex` y coincide con la
medida que pide 1a). Resultado de esa prueba (script suelto, luego repetido dentro de
`pulso_slsqp`): desde el reparto uniforme, 4 iteraciones y 4 evaluaciones, estado 0
("Optimization terminated successfully"), fraccion del intervalo 10 igual a 1 (las demas,
0 exacto), rho_c - 1 = 5.682362e-3 (cota de las instrucciones: >= 5.682e-3), suma - 1 = 9e-14.
1a cumple, pero SIN prediccion previa; no se escribe una despues.

Configuracion de 1b (fijada antes de lanzar): fracciones de partida, las de
`runs.cuadrado_adam` de `pulso_fuerte.json` (rho_c = 2.5919); SLSQP con maxiter 200,
ftol 1e-10, cotas (0, 1), igualdad sum(f) = 1; funcion -(rho_c - 1) / 0.45304582729454346;
corte a los 3600 s (se mira el reloj antes de cada evaluacion). En cada evaluacion, ademas
del gradiente, una simulacion con diagnosticos (s_c, CFL, rho y p minimas).

Predicciones de Claude (ninguna medida del caso fuerte hecha todavia en esta sesion):
1. 1b NO llega al corte de 60 min ni a las 200 iteraciones: SLSQP para antes, entre 60 y
   300 evaluaciones. Apuesta debil (60 %). Apuesta concreta sobre la parada: estado 8
   (la busqueda lineal no encuentra descenso), no estado 0, porque la funcion es
   derivable solo a trozos.
2. rho_c final por encima del punto de Adam (2.5919): entre 2.595 y 2.65. s_c entre 1.00
   y 1.02.
3. Las primeras evaluaciones BAJAN de 2.5919: el primer paso de SLSQP (hessiano inicial
   identidad, gradiente de orden 1 en fracciones) es demasiado largo.
4. Forma final: energia solo en los intervalos 9 a 24, maximo en el 24, del 25 al 36
   cero exacto; entre 10 y 18 intervalos activos (fraccion > 1e-3; el punto de Adam
   tiene 15).
5. 1c: CFL maximo entre 0.28 y 0.33 (<= 0.4); rho y p minimas positivas.
6. 1c, condiciones del simplex: dispersion de d rho_c / d P_k entre activos por debajo
   de 1e-3 de lambda (Adam: 7e-2), pero NO por debajo de 1e-6 (`is_simplex_optimum`
   falso); ningun apagado por encima de lambda en mas de 1e-3 de lambda.
7. 1d (si se lanza): desde uniforme acaba en otro pulso (distancia maxima de fracciones
   > 0.05 al de 1b) y con menos densidad (entre 2.50 y 2.59). Apuesta debil.

### Punto 2. Malla del caso fuerte (prediccion, antes de medir; escrita a las 19:35)

Medida: mejor cuadrado, punto de Adam y punto de SLSQP (si existe), sin optimizar, con
nx = 256, 512 y 1024 (2480, 4960 y 9920 pasos), y la misma simulacion seguida sin fuente
hasta t = 0.6. Lo que las instrucciones ya dan (script de NumPy) NO es prediccion mia: rho_c(T)
del cuadrado 2.46332, 2.47649, 2.48816 y del punto de Adam 2.59194, 2.61291, 2.61885
(ventaja de Adam sobre el cuadrado: +5.22 %, +5.51 %, +5.25 %; el cuadrado sube 0.0132 y
0.0117 al refinar, no converge; Adam 0.0210 y 0.0059), y el maximo en el tiempo entre
t = 0.4995 y 0.5006.

Predicciones de Claude:
1. JAX coincide con el script de NumPy por debajo de 1e-8 en los seis valores. Espero
   <= 1e-10 en 256 y algo peor en 1024 (9920 pasos con choques amplifican el redondeo).
2. CFL maximo casi igual en las tres mallas (mismo dt / dx): cambia menos de 0.02; sube
   un poco al refinar. Cuadrado ~0.23, Adam ~0.295.
3. s_c del punto de Adam baja al refinar (menos disipacion numerica en la compresion
   suave): de 1.0093 a entre 1.004 y 1.009 en 1024. El del cuadrado cambia menos de 0.01.
4. Punto de SLSQP (optimizado en 256): su ventaja sobre el punto de Adam se reduce al
   refinar (en 1024, menos que en 256; puede cambiar de signo). Depende de 1b.
5. Maximo de rho_c en el tiempo: en los pulsos optimizados supera a rho_c(T) en menos de
   1e-3 relativo en 256 (estan ajustados a T en esa malla); en ninguno cae al final de la
   simulacion alargada.

### Punto 3. Rampa lisa (prediccion, antes de medir; escrita a las 19:35)

Familia f_k ~ integral de (t - t0)^p en [t0, t1] (`drive.ramp_fractions`). Nelder-Mead de
scipy con cotas (t0 y t1 en [0, T_p], p en [0, 20]; la cota de p es mia), simplex inicial
con pasos (0.02, 0.02, 0.5), exactamente 100 evaluaciones por partida (se corta en la
101). Partidas, fijadas antes: (0, 0.3006, 4.427) (la de las instrucciones), (0, 0.45, 1) (rampa
lineal en toda la ventana) y (0.2375, 0.30, 0.5) (sobre el mejor cuadrado, intervalos 20
a 24). Pulsos con CFL > 0.4: descartados (valor 0, el peor posible).

Predicciones de Claude:
1. a) rho_c = 2.5045 a cuatro decimales (|diferencia| < 5e-5).
2. b) La mejor rampa queda entre 2.505 y 2.53: por encima del mejor cuadrado (2.4633) y
   por debajo del punto de Adam (2.5919). Tres parametros no reproducen el pulso
   escalonado de Adam.
3. Las tres partidas NO acaban en los mismos parametros en 100 evaluaciones (diferencia
   > 0.01 en t1 o > 0.5 en p). La lineal parte por debajo de 2.3 y acaba por debajo de
   2.50; la del cuadrado parte entre 2.40 y 2.47 y acaba entre 2.47 y 2.52.
4. Mejor rampa: t1 entre 0.295 y 0.31, p entre 3 y 8, t0 < 0.1; s_c entre 1.02 y 1.06.
5. Ningun pulso descartado por CFL (toda la energia en un intervalo da 0.227).

### Punto 4. Cociente gradiente / simulacion por malla (prediccion, antes de medir; 19:35)

Medida (base: estado suave, gamma = 1.4, split, van Albada): `dcfd.cost.run_matrix`,
128 pasos, mallas 16, 32 y 64; forward, grad y grad_ckpt (tramo por defecto: 1 paso).
Referencia (`cost.json`, 64 x 64, 128 pasos): grad / forward 11.2, ckpt / forward 6.5.

Hipotesis de las instrucciones: el cociente baja en mallas pequenas porque el coste lo domina el
trafico de memoria.

Cuentas previas: la cinta de un paso ocupa 157 estados = 1.2 MB (16), 4.9 MB (32) y
19.6 MB (64); la de los 128 pasos, 157 MB, 628 MB y 2.5 GB. Con checkpointing de tramo 1
solo vive la de un paso. Es decir: sin checkpointing la cinta NO cabe en cache en ninguna
de las tres mallas; con checkpointing cabe en 16 y probablemente en 32.

Predicciones de Claude:
1. 64 x 64 repite `cost.json`: grad / forward entre 10.5 y 12, ckpt / forward entre 6 y 7.
2. ckpt / forward baja al reducir la malla: entre 5 y 6.5 en 32 y entre 3.5 y 5.5 en 16.
3. grad / forward baja MENOS que ckpt / forward (su cinta sigue sin caber en cache):
   entre 6 y 10 en 16; grad / ckpt >= 1.4 en las tres mallas.
4. Memoria anadida del gradiente proporcional a n^2: ~2750 MB (64), entre 600 y 800 (32)
   y entre 150 y 250 (16). Con checkpointing: ~240 (64), 60-150 en las otras dos.
Criterio, fijado antes, para dar por apoyada la hipotesis: (i) los cocientes bajan de
forma monotona al reducir n, mas que la dispersion entre repeticiones, Y (ii) el tiempo
de forward por celda y paso no sube mas de 1.5 veces en las mallas pequenas. Si (ii)
falla, la bajada del cociente puede venir del coste fijo por operacion de XLA en la
simulacion directa (que encarece el denominador) y no del trafico de memoria: en ese caso
la hipotesis queda SIN establecer, aunque el cociente baje. Si se cumple mi prediccion 3
(baja ckpt / forward pero no grad / forward), eso si apunta a la memoria.

### Punto 1. Medido despues (`python run_all.py pulso_slsqp`, 1169 s, enchufado)

`results/pulso_slsqp.json`, `results/pulso_slsqp.png`. Lanzado con systemd-inhibit y nohup.

       a) caso debil desde uniforme: 4 iteraciones, 4 evaluaciones, 22 s; estado 0
          fraccion del intervalo 10: 1.000000; rho_c - 1 = 5.682362e-03; prueba superada: True
       b) caso fuerte desde el punto de Adam: 32 iteraciones, 42 evaluaciones, 361 s; cortado por tiempo: False; estado 0
          rho_c 2.591941 -> 2.595190; s_c 1.0089; CFL maximo 0.294 (en el camino 0.297); rho minima 0.1169, p minima 1.0000
          simplex: activos [13, 17, 18, 20, 21, 22, 23, 24]; lambda = 0.02053; dispersion entre activos 5.8e-06 de lambda;
          apagados por encima de lambda: [] (mayor exceso -1.2e-03 de lambda, intervalo 19); optimo del simplex (1e-6): False
          distancia maxima de fracciones al punto de Adam: 0.0674
       d) caso fuerte desde uniforme (tiempo disponible 4763 s): 67 iteraciones, 93 evaluaciones, 763 s; cortado: False; estado 0
          rho_c 1.453046 -> 2.595190; s_c 1.0089; CFL maximo 0.294 (en el camino 0.375); rho minima 0.1169
          simplex: mismos activos; dispersion 2.5e-05 de lambda; ningun apagado por encima (-1.2e-03, intervalo 19)
          distancia maxima de fracciones al punto de b): 0.0000 (3.5e-5)

    fracciones finales (b): 13: 0.0933, 17: 0.0706, 18: 0.1282, 20: 0.1091, 21: 0.0561,
    22: 0.1500, 23: 0.0719, 24: 0.3208; las demas < 2e-13 (25 a 36: 0 exacto)
    rho_c final: 2.5951899063 (b) y 2.5951899063 (d): difieren 6e-11

- Ninguna de las dos ejecuciones se corto: el numero de evaluaciones (42 y 93) no depende
  del reloj. El tiempo disponible de 1d si se calculo con el reloj, pero no llego a actuar.
- Resultado: las dos partidas (punto de Adam y uniforme) acaban en el MISMO pulso
  (fracciones a 3.5e-5, rho_c a 6e-11): rho_c = 2.59519, +0.13 % sobre el punto de Adam y
  +5.35 % sobre el mejor cuadrado con un 1 % repartido (2.46332). Cumple las condiciones
  de optimo del simplex a 5.8e-6 de lambda (2.5e-5 desde uniforme), no al 1e-6 que usa
  `is_simplex_optimum`. Es un maximo local del simplex encontrado desde dos partidas; no
  demuestra que sea el maximo global, y es de la malla de 256.
- Casi degenerado: los apagados 14, 15, 16 y 19 tienen la derivada entre un 0.12 % y un
  0.5 % por debajo de lambda.
- Prediccion 1: acierto en que no llega al corte ni a 200 iteraciones; fallo en el numero
  de evaluaciones (42, previsto 60-300) y en la apuesta concreta (estado 0, no 8).
- Prediccion 2: acierto por poco (2.59519, previsto 2.595-2.65; s_c 1.0089). La mejora
  sobre Adam es mucho menor de lo que sugeria el intervalo.
- Prediccion 3: acierto (segunda evaluacion: 2.4747).
- Prediccion 4: acierto en la forma (energia del 13 al 24, maximo en el 24, 25-36 cero
  exacto); fallo en el numero de activos (8, previsto 10-18): el pulso es mas escalonado
  que el de Adam, con huecos en 14-16 y 19.
- Prediccion 5: acierto (CFL 0.294; rho minima 0.117, p minima 1.0000).
- Prediccion 6: acierto (5.8e-6: por debajo de 1e-3 y por encima de 1e-6; ningun apagado
  por encima de lambda).
- Prediccion 7: FALLO. Desde uniforme no acaba en otro pulso ni con menos densidad:
  acaba en el mismo.
- 1a: sin prediccion previa (error de proceso anotado arriba).
- Dos errores mios detectados al revisar (filas del 2026-12-08 en la tabla): la linea de
  "iteraciones" de la primera version de la figura y la premisa del test de la malla
  reducida. Tests nuevos: `tests/test_cierre.py`, 16 pasan en 19 s.

### Punto 2. Medido despues (`python run_all.py pulso_malla`, 163 s, `results/pulso_malla.json`)

    pulso     nx   celdas  rho_c(T)       dif. NumPy  s_c      CFL max  max en t   instante  max/rho_c(T)-1
    cuadrado   256   10    2.4633203786   +1.8e-12    1.07018  0.2329   2.465535   0.50060   9.0e-4
    cuadrado   512   20    2.4764937849   +1.6e-11    1.07347  0.2329   2.476570   0.50010   3.1e-5
    cuadrado  1024   40    2.4881582074   -7.5e-12    1.07398  0.2329   2.488432   0.49985   1.1e-4
    Adam       256   10    2.5919407476   +8.1e-12    1.00933  0.2949   2.592180   0.50020   9.2e-5
    Adam       512   20    2.6129091122   -1.3e-11    1.00654  0.2950   2.614588   0.49950   6.4e-4
    Adam      1024   40    2.6188488198   +2.0e-11    1.00735  0.2950   2.623330   0.49934   1.7e-3
    SLSQP      256   10    2.5951899063   -           1.00894  0.2938   2.595887   0.50040   2.7e-4
    SLSQP      512   20    2.6169493260   -           1.00665  0.2940   2.617686   0.49970   2.8e-4
    SLSQP     1024   40    2.6205816186   -           1.00803  0.2940   2.622884   0.49955   8.8e-4

    cambio de rho_c(T), 256->512 y 512->1024: cuadrado +0.01317, +0.01166 (cociente 1.13);
    Adam +0.02097, +0.00594 (3.5); SLSQP +0.02176, +0.00363 (6.0)
    ventaja sobre el cuadrado: Adam +5.22 %, +5.51 %, +5.25 %; SLSQP +5.35 %, +5.67 %, +5.32 %
    SLSQP - Adam en rho_c(T): +0.00325, +0.00404, +0.00173

"Cuadrado" es el mejor cuadrado con un 1 % repartido (`runs.cuadrado.start_fractions`).
En todas las filas rho y p minimas positivas (rho minima entre 0.115 y 0.187). El maximo
en el tiempo es el de la muestra (un valor por paso); con parabola por tres puntos el
instante cambia menos de 1e-4.

- Comprobacion de las instrucciones: los seis valores coinciden con el script de NumPy; mayor
  diferencia 2.0e-11 (cota 1e-8).
- Discrepancia pequena con las instrucciones, sin ajustar: el instante del maximo del punto de
  Adam en 1024 es 0.49934, fuera (por 1.6e-4) del intervalo 0.4995-0.5006 que daba el
  script. Los demas caen dentro.
- rho_c(T) NO esta convergido en malla: el cuadrado sube casi lo mismo en cada
  refinamiento (cociente 1.13). La ventaja de los pulsos optimizados sobre el cuadrado si
  es estable: entre +5.2 % y +5.7 % en las tres mallas.
- En 1024 los pulsos optimizados en 256 ya no tienen el maximo en T: lo adelantan 4.5e-4
  (SLSQP) y 6.6e-4 (Adam), y el maximo en el tiempo de Adam (2.62333) supera al de SLSQP
  (2.62288). La ventaja de SLSQP sobre Adam (0.07 % a 0.16 %) es menor que el cambio de
  cualquiera de los dos con la malla (0.9 % a 1.1 % entre 256 y 1024).
- Prediccion 1: acierto (2e-11; no empeora de forma apreciable en 1024).
- Prediccion 2: acierto en que casi no cambia (menos de 2e-4); "sube un poco" no se ve.
- Prediccion 3: acierto en el intervalo (1.0074 en 1024) y en el cuadrado (+0.0038), pero
  la bajada no es monotona: 1.0093, 1.0065, 1.0074.
- Prediccion 4: acierto a medias: en 1024 la ventaja de SLSQP sobre Adam es menor que en
  256 (+0.0017 frente a +0.0032) y no cambia de signo, pero en 512 es mayor (+0.0040).
- Prediccion 5: acierto (9.2e-5 y 2.7e-4 en 256; ningun maximo al final de la simulacion).

### Punto 3. Medido despues (`python run_all.py pulso_rampa_lisa`, 266 s, `results/pulso_rampa_lisa.json`)

       a) t0 = 0.0, t1 = 0.3006, p = 4.427: rho_c = 2.504452 (NumPy: 2.5045); s_c 1.0497; CFL maximo 0.280
       b) partida referencia (0.0, 0.3006, 4.427): 100 evaluaciones; rho_c 2.5045 -> 2.505365 en t0 = 0.0000, t1 = 0.3007, p = 3.831 (evaluacion 95); s_c 1.0287; CFL 0.285
       b) partida lineal (0.0, 0.45, 1.0): 100 evaluaciones; rho_c 1.3796 -> 2.505365 en t0 = 0.0000, t1 = 0.3007, p = 3.829 (evaluacion 98); s_c 1.0287; CFL 0.285
       b) partida cuadrado (0.2375, 0.3, 0.5): 100 evaluaciones; rho_c 2.3226 -> 2.504398 en t0 = 0.0000, t1 = 0.3009, p = 4.381 (evaluacion 99); s_c 1.0482; CFL 0.280
       mejor rampa (partida referencia): t0 = 0.00000, t1 = 0.30066, p = 3.8307; rho_c = 2.505365, s_c 1.0287, CFL 0.285; frente al mejor cuadrado +1.71%, frente al punto de Adam -3.34%

    mejor valor hasta la evaluacion 1, 10, 25, 50, 75, 100:
    referencia  2.50445  2.50445  2.50479  2.50535  2.50537  2.50537
    lineal      1.37959  1.54235  1.81907  2.49738  2.50530  2.50537
    cuadrado    2.32262  2.41255  2.48280  2.48634  2.48769  2.50440

- Las tres partidas hicieron exactamente 100 evaluaciones; ninguna descartada por CFL
  (maximo visto 0.368) ni no valida.
- Mejor rampa: 2.50537, +1.71 % sobre el mejor cuadrado con un 1 % repartido (2.46332) y
  -3.34 % respecto al punto de Adam (-3.46 % respecto al de SLSQP). 19 intervalos activos;
  t1 = 0.30066 deja un 1.1 % de la energia en el intervalo 25.
- La partida cuadrado NO habia terminado: su mejor valor es de la evaluacion 99 y aun
  subia. Referencia y lineal coinciden en (t1, p) a (4e-6, 1.5e-3) y en rho_c a 7e-8.
- La familia es plana en p: de 4.427 a 3.831 rho_c solo cambia 9e-4, pero s_c pasa de
  1.0497 a 1.0287.
- Prediccion 1: acierto por poco (diferencia con 2.5045: -4.8e-5, cota 5e-5; el dato de las
  instrucciones tiene cuatro decimales).
- Prediccion 2: acierto por poco (2.50537, previsto 2.505-2.53).
- Prediccion 3: fallo en lo principal: dos de las tres partidas SI acaban en los mismos
  parametros. La lineal parte de 1.38 (acierto: < 2.3) pero acaba en 2.50537 (fallo:
  previsto < 2.50). La del cuadrado parte de 2.3226 (fallo: previsto 2.40-2.47) y acaba
  en 2.5044 (acierto).
- Prediccion 4: acierto (t1 = 0.3007, p = 3.83, t0 = 0, s_c = 1.029).
- Prediccion 5: acierto (0 descartados).

### Punto 4. Medido despues (`python run_all.py cost_malla`, 63 s, `results/cost_malla.json`)

Lanzado a las 19:58 sin ningun otro calculo en marcha; `on_ac_power` verdadero en las
nueve medidas (portatil enchufado). Un proceso por medida, mediana de 3 repeticiones.

      n   forward (s)  grad (s)  ckpt (s)  grad/fwd  ckpt/fwd  grad/ckpt  mem. grad (MB)  mem. ckpt (MB)  us/celda/paso fwd, grad, ckpt
     16   0.01076    0.10874  0.03998    10.11      3.72     2.72        363.6           178.4        0.328, 3.319, 1.220
     32   0.02485    0.37255  0.17632    14.99      7.09     2.11        841.5           171.4        0.190, 2.842, 1.345
     64   0.10101    1.08195  0.63620    10.71      6.30     1.70       2764.8           237.9        0.193, 2.064, 1.213
   referencia de cost.json (64 x 64, 128 pasos): grad/fwd 11.24, ckpt/fwd 6.53

    dispersion entre las 3 repeticiones, (max - min) / mediana: forward 0.5-1.9 %,
    grad 8-14 %, grad_ckpt 0.6-1.8 %
    memoria anadida de forward: 52, 54 y 58 MB

- Veredicto sobre la hipotesis de las instrucciones ("el cociente baja en mallas pequenas porque
  el coste lo domina el trafico de memoria"): los datos NO la apoyan. Con el criterio
  fijado antes: (i) falla, los cocientes no bajan de forma monotona (grad / forward
  10.1, 15.0, 10.7; ckpt / forward 3.7, 7.1, 6.3: el mayor es el de 32 en los dos);
  (ii) falla en 16: el forward por celda y paso cuesta 1.70 veces lo que en 64 (0.328
  frente a 0.193 us), asi que la bajada de ckpt / forward en 16 puede venir del
  denominador. La hipotesis queda sin establecer; no se da por buena.
- Lo que si se ve, sin causa medida: el gradiente sin checkpointing por celda y paso SUBE
  al reducir la malla (2.06, 2.84, 3.32 us) aunque su cinta baja de 2.5 GB a 157 MB; con
  checkpointing es casi plano (1.21, 1.35, 1.22). grad / ckpt crece al reducir la malla
  (1.70, 2.11, 2.72). Eso apunta a un coste por paso que no escala con el numero de
  celdas (no medido cual), no a un coste proporcional a los bytes movidos.
- Memoria anadida del gradiente: se ajusta a 200 MB + 0.626 MB * n^2 (los tres puntos:
  360, 841 y 2765 frente a 364, 841 y 2765); la parte en n^2 son 20.0 MB por paso en
  64 x 64, lo de siempre. No es proporcional a n^2 por ese fijo de ~200 MB.
- Limites de la medida: una sola pasada (3 repeticiones dentro de cada proceso), tres
  mallas, un solo numero de pasos. El 15.0 de la malla de 32 no se ha repetido.
- Prediccion 1: acierto (10.71 y 6.30).
- Prediccion 2: fallo en 32 (7.09, previsto 5-6.5: SUBE respecto a 64); acierto en 16
  (3.72).
- Prediccion 3: fallo por poco en el intervalo (10.11, previsto 6-10); acierto en que
  grad / forward baja menos que ckpt / forward (en 16 casi no baja) y en grad / ckpt
  >= 1.4. Pero mi lectura previa ("eso apunta a la memoria") no vale: falla el
  criterio (ii) y el 32 va al reves.
- Prediccion 4: acierto en 64 (2765 MB); fallo en 32 (841, previsto 600-800) y en 16
  (364, previsto 150-250), y con checkpointing (171 y 178, previsto 60-150): no conte el
  fijo de ~200 MB (unos 170 MB con checkpointing).

### Cierre de la sesion (2026-12-08, 20:15)

- pytest completo sobre el codigo final: `147 passed in 671.08s (0:11:11)` (131 del
  commit `c6a0a97` mas 16 de `tests/test_cierre.py`). Ninguna cota cambiada.
- Diferencias con `c6a0a97` en ficheros que ya existian: `src/dcfd/drive.py` (118 lineas
  anadidas al final, ninguna modificada), `run_all.py` (bloque del grupo `cierre` y una
  linea del arranque cambiada para que `cierre` no se calcule por defecto) y este log.
- Resumen: fichero de resumen del cierre en `report/` (retirado en el cierre de la entrega). `CLAUDE.md` y `README.md` no se han tocado.

## Entrega: seccion de la ampliacion en el notebook y correcciones de la revision (2026-12-08, sesion autonoma, rama `entrega-final`)

Prompt (resumen): dejar la entrega cerrada. Seccion nueva del notebook con la ampliacion (sin
recalcular), 15 correcciones de la revision, `README.md`, `CLAUDE.md` y
el fichero de limitaciones al dia, regenerar la entrega, pytest completo y, solo si todo
pasa, unir a `master` y etiquetar. Ningun calculo nuevo; cada numero, de
`results/*.json`.

Que se ha hecho:

- `notebooks/tarea15.ipynb`: seccion 7 (la ampliacion) con 5 celdas de codigo que solo leen
  `results/pulso_*.json`; las figuras `pulso_fuerte.png` y `pulso_slsqp.png` van como adjuntos de
  las celdas de texto. Las 15 correcciones de la revision. Seccion "Uso de IA" reescrita con
  hechos del repositorio y cinco lineas marcadas para que las escribiera la autora.
- `tools/build_notebook.py`: incrusta `drive.py` y los siete JSON de la ampliacion.
- `tests/test_build_notebook.py`: 6 tests nuevos (numeros de la seccion 7 y de las
  correcciones contra `results/`, figuras incrustadas sin cambios, la seccion 7 no simula,
  numero de tests citado). Total: 153 tests.

Errores y desajustes de esta sesion:

1. Las instrucciones daban por hecho "el test que ya comprueba los numeros del notebook". No
   existia: `test_build_notebook.py` solo comprobaba la construccion. Se han escrito los
   tests nuevos en ese fichero. Como se detecto: al ir a anadir los numeros al test.
2. Escribi "150 tests" en el notebook antes de terminar los tests nuevos; son 153. Lo
   detecto `--collect-only`; ahora lo comprueba
   `test_number_of_tests_quoted_in_the_notebook_and_readme`.
3. La funcion que escribe numeros en notacion cientifica producia `$-$$...$` con valores
   negativos. Detectado al ver la tabla en el notebook ejecutado; arreglado pasando el signo
   dentro de la formula.
4. Las celdas nuevas no llevaban `id` (aviso `MissingIDFieldWarning` en la primera
   ejecucion). nbconvert los anade al ejecutar; el fichero guardado ya los tiene.
5. Fecha: las instrucciones situan la sesion autonoma de la ampliacion el 6 de diciembre; el repositorio
   (el resumen de esa sesion, `git log`) dice 5 de diciembre, 16:20-20:05. El notebook usa la
   del repositorio.
6. Dos numeros de las correcciones no estan en ningun JSON y se calculan en el propio
   notebook: las celdas que ocupa el choque de Sod (2 con van Leer, 4 con van Albada, entre
   el 5 y el 95 % del salto de presion, 100 celdas) y el minimo del limitador de van Albada
   (-0,21 en a = -0,41, que tambien comprueba un test). No son simulaciones nuevas de la ampliacion
   ni tocan `results/`.

### Cierre de la sesion (2026-12-08, 21:25)

- `tools/build_notebook.py` con el arbol limpio (commit `7016d7e`): 210 s, 0 errores, 3,46 MB.
  La primera celda cita el commit sin la nota de cambios sin guardar.
- Copia de `entrega/tarea15_entrega.ipynb` ejecutada con nbconvert en una carpeta vacia fuera
  del repositorio: 3 min 32 s, 0 errores, ninguna salida por stderr en las celdas. Crea
  `_dcfd_src/` y `_dcfd_results/` a su lado.
- HTML regenerado desde `entrega/tarea15_entrega.ipynb`. Unico aviso de nbconvert: 10 figuras
  sin texto alternativo (las de matplotlib).
- pytest completo: `153 passed in 746.95s (0:12:26)`. Ninguna cota cambiada. No se ha
  tocado `results/` ni `src/dcfd`.

## Cierre de la entrega con el informe (2026-12-08, sesion autonoma, commit `cdcd1a7`)

Prompt (resumen): quitar las lineas pendientes del notebook, compilar
`report/informe_tarea15.tex` sin cambiar su texto, comparar sus numeros con `results/` y con
el notebook, actualizar `CLAUDE.md` y `README.md`, regenerar la entrega y etiquetar.

- El notebook del arbol de trabajo no era el del ultimo commit: se habia guardado encima una
  copia anterior (salidas del 6 de diciembre, "150 tests", sin los tres textos de la autora y
  sin salidas en la seccion 7). Ninguna diferencia era texto nuevo. Se restauro el del commit
  `f880041` y sobre el se hicieron los dos cambios pedidos. Como se detecto: `git status` y
  una linea pendiente de la autora que ya estaba sustituida.
- `report/informe_tarea15.tex` no estaba en `report/`: se copio sin cambios desde
  `~/Descargas/informe_tarea15.tex` (28237 bytes, 21:14).
- No hay pdflatex (ni otro motor de LaTeX) en este equipo: el PDF NO se ha compilado y el
  numero de paginas no se ha comprobado.
- Numeros del informe: comparados uno a uno con `results/*.json` y con el notebook. Las
  discrepancias estan en el informe final de la sesion; el `.tex` no se ha editado.

## Cierre de la entrega: vocabulario, estructura y publicacion (2026-12-08, sesion autonoma, etiqueta `entrega-v1`)

Prompt (resumen): dejar el repositorio con la estructura de la hoja de tareas y sin jerga de
trabajo; no cambiar ningun numero ni relajar ningun test; del informe, solo los nombres de
fichero de dos figuras; pytest completo, notebook de entrega regenerado y publicacion.

- Vocabulario: la extension pasa a llamarse "la ampliacion" en textos, comentarios y mensajes;
  grupo y partes de `run_all.py` y ficheros de `results/` con el prefijo `pulso_` (`git mv`).
  La cadena de parada guardada en `pulso_fuerte.json` y `pulso_reinicio.json` se cambio igual
  que en el codigo (una linea en cada fichero); ningun numero tocado.
- Limpieza: retirados la carpeta de entrega y los cuatro resumenes de `report/` (siguen en el
  historial de git). Lo esencial de reproducibilidad esta en el `README.md`; el detalle de las
  limitaciones de la ampliacion ya no esta en un fichero propio (queda la seccion 7.8 del
  notebook). `tools/build_notebook.py` deja el HTML junto al notebook de entrega.
- Las figuras PNG no se han redibujado: ningun titulo ni rotulo llevaba el vocabulario retirado.
- El notebook de trabajo no se ha vuelto a ejecutar: solo cambian textos y nombres; sus
  salidas guardadas son las de antes.
- `report/informe_tarea15.pdf` no esta en el repositorio y aqui no hay pdflatex. El `.tex`
  conserva su texto (solo cambian los nombres de fichero de `pulso_fuerte.png` y
  `pulso_slsqp.png`): mantiene tres recuadros por rellenar y el vocabulario anterior.
- Numeros del informe comparados con `results/*.json` y con el notebook; las discrepancias
  estan en el informe final de la sesion. El `.tex` no se ha editado.
- pytest completo sobre el commit `86026a3`: `153 passed in 762.10s (0:12:42)`. Ninguna cota cambiada.
