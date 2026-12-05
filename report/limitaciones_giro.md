# Limitaciones del giro (pulso de calentamiento)

Rama `giro-pulso`, 2026-12-05. Cada limitación va con la medida que la respalda y el
fichero de `results/` donde está. El detalle, las predicciones previas y los errores
están en `report/claude_log.md`.

Problema: cuasi-1D sobre el solver 2D (256 × 4, γ = 5/3, periódico, van Albada, split),
fuente de calentamiento P(t) g(x) centrada en x = 0, objetivo ρ_c(T) (densidad media en
|x − 0,5| < 0,02 en T = 0,5). Caso débil: E_tot = 1,2e-3, T_p = 0,3, K = 24, 640 pasos.
Caso fuerte: E_tot = 0,8, T_p = 0,45, K = 36, 2480 pasos.

## 1. La fuente calienta una zona fija que se vacía de masa

No es un modelo de absorción ni de ablación: la energía se deposita siempre en la misma
gaussiana, aunque el gas se haya ido de ahí. Con el pulso que ocupa toda la ventana y
E_tot = 0,8 la densidad en la zona calentada baja a 0,051 y la velocidad del sonido sube
a 6,45 (`giro_barrido.json`).

Eso es lo que limita E_tot, no el centro: el CFL local máximo es 0,375 en x = 0,998
(t = 0,450), frente a 0,093 en |x − 0,5| < 0,1. Con E_tot = 0,9 el CFL máximo ya es 0,435.
El barrido de E_tot va de 0,1 en 0,1; el límite no se ha afinado más.

En una exploración previa, fuera de `run_all.py`, con E_tot entre 3,2 y 6,4 (K = 24)
aparecieron NaN y valores negativos en 1, 64 y 105 de los 300 pulsos cuadrados. El
esquema no tiene ningún arreglo de positividad.

## 2. Las ejecuciones de Adam no convergieron

Las tres se cortaron por presupuesto o por número de iteraciones, todavía subiendo
(`giro_fuerte.json`, `giro_fuerte_rampa.json`, `giro_simplex.json`):

| Ejecución | Iteraciones | ρ_c(T) | Subida por iteración al cortar | Derivadas entre intervalos activos |
|---|---|---|---|---|
| Adam desde el mejor cuadrado | 211 | 2,5919 | +1,0e-4 | difieren un 7 % (un 13 % una iteración antes) |
| Adam desde uniforme | 207 | 2,4712 | +1,7e-4 | difieren un 38 % |
| Adam desde rampa | 211 | 2,4560 | +5,3e-5 | no medido |

No se sabe cuánto falta ni a qué pulso tienden. Las partidas no acaban en el mismo pulso:
la distancia máxima de fracciones es 0,45 entre mejor cuadrado y uniforme, 0,41 entre
mejor cuadrado y rampa y 0,15 entre uniforme y rampa. La partida aleatoria no se ha
ejecutado, y la rampa y la uniforme no se han probado con L-BFGS.

El resultado del caso fuerte (ρ_c = 2,592, s_c = 1,0093, +5,0 % sobre el mejor cuadrado)
se presenta por tanto como el mejor pulso encontrado: una cota inferior de lo que se puede
conseguir con esta energía, no el óptimo. No se le dan más iteraciones.

Las ejecuciones guardadas de Adam desde el mejor cuadrado y desde uniforme se cortaron por
tiempo (presupuesto de 4500 s), no por número de iteraciones: por eso tienen 211 y 207.
Desde el 2026-12-06 `run_all.py` usa un número fijo (211); no se han repetido.

## 3. La condición del plan B no distinguía atasco de convergencia

El criterio «la pérdida no baja en 10 iteraciones», fijado en la revision del plan,
saltó en la iteración 70 de L-BFGS. No era un atasco de la búsqueda lineal (1,89
evaluaciones por iteración de media): L-BFGS había llegado a un punto estacionario en
theta, con norma del gradiente 4,3e-10 (0,099 en la partida). El criterio se aplicó tal
cual y sustituyó las partidas rampa y aleatoria de L-BFGS por dos ejecuciones de Adam.

## 4. El punto de L-BFGS es un artefacto del softmax, no un óptimo

Condiciones de óptimo en el símplex (`giro_simplex.json`): en un máximo local, la
derivada dρ_c/dP_k es igual en los intervalos activos y menor o igual en los apagados.

En el punto de L-BFGS (activos 20, 23 y 24) las derivadas de los activos coinciden a
4e-10, pero doce intervalos apagados (del 8 al 19) tienen una derivada mayor, hasta un
36 % (intervalo 10, s_k = 1,1e-12). Pasarles energía subiría ρ_c; con softmax, el
gradiente respecto a theta_k lleva el factor s_k y es nulo. La parametrización no deja
volver a encender un intervalo apagado.

La parametrización se mantiene; esto queda como limitación.

Reinicio de L-BFGS desde ese punto mezclado con un 1 % de energía uniforme
(`giro_reinicio.json`, 41 iteraciones, 116 evaluaciones, 882 s):

- La mezcla baja ρ_c de 2,5356 a 2,5288. En 15 iteraciones L-BFGS vuelve a 2,5356 y se
  queda ahí otras 24 (2,53558918 frente a 2,53558916 del punto original).
- En la iteración 40, tras 19 evaluaciones de la búsqueda lineal, sube a 2,5432
  (s_c = 1,0294, CFL 0,242): por encima del punto original.
- En la iteración 41 la búsqueda lineal agota sus 20 evaluaciones y deja ρ_c = 1,9541. El
  criterio de parada corta ahí. El punto final guardado es ese, no el mejor; el reparto
  de energía del punto de 2,5432 no se guardó.
- Conclusión: con un 1 % de energía en los intervalos apagados L-BFGS sale del punto, pero
  tarda 40 iteraciones y la búsqueda lineal falla a continuación. No se ha medido por qué
  falla ni hasta dónde subiría.

Los dos puntos de Adam medidos tampoco son óptimos del símplex (ver el punto 2). En el
de Adam desde el mejor cuadrado ningún intervalo apagado supera a los activos; en el de
uniforme, cuatro (del 12 al 15, hasta un 23 %).

## 5. Desplazamiento del máximo en el caso débil: error del esquema, sin orden medido

La estimación a mano del instante óptimo (t* = 0,1127) queda en la frontera entre los
intervalos 9 y 10 y predecía un empate; lo medido es G_10/G_9 = 1,035, con el máximo de
G_k en t = 0,1144.

Medido con la energía en el intervalo 10 y E_tot, E_tot/10 y E_tot/100
(`giro_medidas.json`): el desplazamiento es +1,75e-3, +1,04e-3 y +9,27e-4, compatible con
una recta a·E_tot + b con a = 0,677 y b = +9,4e-4.

- La parte que depende de la amplitud (8,1e-4, el 46 %) tiene el signo de la velocidad de
  amplitud finita, c0 + (γ+1)/2·u, pero la mitad del tamaño estimado (0,51).
- La parte independiente de la amplitud (+1,2 pasos en la malla de 256) cambia al refinar
  con el mismo CFL (`giro_refino.json`, E_tot/100):

  | nx | Pasos | Desplazamiento | En pasos del solver |
  |---|---|---|---|
  | 128 | 400 | +2,92e-3 | +1,87 |
  | 256 | 800 | +9,27e-4 | +1,19 |
  | 512 | 1600 | +1,70e-4 | +0,43 |

  Baja 3,1 veces de 128 a 256 y 5,5 veces de 256 a 512: es error del esquema en la malla
  de 256, no un efecto físico ni de la estimación. No es proporcional al paso de tiempo
  (no es constante en pasos) ni a dx² (los cocientes serían 4 y 4).
- Sin medir: el orden y el límite al refinar. Con tres mallas y cocientes distintos no se
  puede decir si tiende a cero; qué parte del esquema lo produce, tampoco. La ventana de
  medida tiene 6, 10 y 20 celdas: en nx = 128 es un 20 % más ancha.
- El intervalo óptimo no cambia al refinar. Los 24 G_k con nx = 512 y el mismo CFL
  (`giro_debil_512.json`): máximo en el intervalo 10, segundo el 9, G_10/G_9 = 1,0331
  (1,0352 con nx = 256). Los G_k cambian hasta un 1,9 % del mayor entre las dos mallas.
  El caso débil se mantiene en la malla de 256.
- Sin explicar: la ventaja del intervalo 10 sobre el 9 (3,3 %) casi no depende de la
  malla, aunque el desplazamiento del máximo de ρ_c sí. La estimación a mano más la
  amplitud finita dejan el instante óptimo en 0,1135–0,1137, a 1e-3 de la frontera entre
  los dos intervalos; no se ha medido qué más contribuye.

## 6. Criterio de admisibilidad del CFL distinto del encargo

El encargo pedía CFL ≤ 0,4 «también con toda la energía en un intervalo». Se exigió en
los 666 pulsos cuadrados, porque el caso peor no es un intervalo solo (0,227 con
E_tot = 0,8) sino el pulso que ocupa toda la ventana (0,375). Con el criterio original se
habría elegido una energía en la que la partida uniforme incumple el CFL.

Aun así, el criterio solo cubre pulsos cuadrados. La partida rampa no estaba entre ellos;
su CFL máximo medido es 0,366. Durante las optimizaciones el máximo fue 0,375 (en la
partida uniforme).

## 7. Rankine-Hugoniot es una cota superior, no una predicción

Mejor cuadrado: el choque llega al centro con Mach 1,545 en t = 0,4850. Un choque de ese
Mach y su reflexión comprimen 2,861; lo medido en T es 2,468. T llega 0,015 después del
choque y la ventana no está entera detrás del choque reflejado. El salto de densidad
medido detrás del choque incidente es 1,735 frente a 1,772 (−2,1 %).

En el mejor resultado de Adam la referencia no es aplicable: el frente de cabeza es débil
(Mach 1,113, que con reflexión daría 1,355) y la compresión medida, 2,592, la hace una
sucesión de ondas detrás de él. El seguimiento del frente es ahí menos fiable (residuo
del ajuste 2,1e-3 frente a 2,0e-4).

Los dos casos quedan muy lejos de los límites de Mach infinito (4 con un choque, 10 con
reflexión).

## 8. Gradiente del giro frente al de la base

Error relativo del gradiente completo frente a diferencias finitas centradas; ventana de
los h medidos en la que queda por debajo de 1e-6:

| Caso | Ventana de h con error < 1e-6 | h medidos |
|---|---|---|
| Base (estado suave, 16 × 16, split; `gradcheck.json`) | de 1e-8 a 1e-6 | de 3,2e-9 a 1e-5 |
| Giro débil, theta uniforme (`giro_grad.json`) | de 1e-5 a 1e-3 | de 1e-8 a 1e-1 |
| Giro débil, theta aleatorio | de 1e-5 a 3,2e-3 | de 1e-8 a 1e-1 |
| Giro fuerte, theta uniforme | 1e-5 y 1e-6 | de 1e-6 a 1e-2 |
| Giro fuerte, mejor cuadrado con un 1 % repartido | de 1e-6 a 1e-4 | de 1e-6 a 1e-2 |

- En el caso débil el gradiente **no** cumple 1e-6 en los tres h del requisito de la base
  (1e-6, 3,16e-7 y 1e-7): da 7,1e-6, 3,5e-5 y 8,1e-5.
- La causa de los h pequeños está medida: redondeo. El ruido de la pérdida es 8,1e-13
  (4,5 eps en ρ_c) y explica el error en todos los h ≤ 1e-4. La pérdida resta 1 a ρ_c y
  divide por 1,24e-3, lo que amplifica el redondeo unas 800 veces.
- En el caso débil, por encima de 1e-3 el error es h² limpio: no hay meseta de cambios de
  rama como en la base.
- Modo inverso frente a modo directo, sin h: 3,1e-15 y 4,9e-15 (débil); 6,5e-15 y 1,7e-14
  (fuerte). El gradiente de `jax.grad` es correcto a redondeo; lo que falla en los h
  pequeños es la diferencia finita.
- En el caso fuerte no se han medido h menores que 1e-6, así que el borde inferior de la
  ventana no se conoce.

## 9. La ventana del pulso cambia entre el caso débil y el fuerte

Caso débil: T_p = 0,3 con K = 24. Caso fuerte: T_p = 0,45 con K = 36 (misma duración de
intervalo, 0,0125). Motivo medido: con E_tot = 0,8 y la ventana corta, el choque del
último intervalo llega al centro antes de T (ρ_c − 1 = 0,45 con toda la energía en el
intervalo 24). Los dos casos no son el mismo problema con distinta energía: cambian la
ventana, el número de incógnitas (24 y 36) y el número de pasos (640 y 2480).

## 10. Error de proceso en G2.2

La tabla del gradiente del caso fuerte se midió sin escribir antes su predicción, contra
la regla de trabajo. No hay predicción previa de G2.2 y no se ha reconstruido después.

## 11. Otras

- **Malla y esquema únicos.** Todo está en 256 × 4 con van Albada y split, salvo la medida
  del punto 5. No hay estudio de convergencia en malla del caso fuerte, que tiene choques.
- **`jax.vmap` no acelera en esta malla.** Un lote de 48 simulaciones tarda unos 19 s
  frente a 10,5 s sueltas; los barridos se lanzan como simulaciones sueltas en 8 hilos
  (8 simulaciones en 1,6 s frente a 8,6 s en serie, resultados idénticos).
- **Sin checkpointing el gradiente del caso fuerte no cabe en memoria** (unos 12 GB
  estimados con 157 estados por paso; no medido).
- **El número de iteraciones de las ejecuciones guardadas de G2.3 dependió del reloj.** En
  la repetición completa Adam desde el mejor cuadrado hizo 210 iteraciones en vez de 211:
  ρ_c = 2,59181 frente a 2,59194. Todo lo demás coincide bit a bit, incluidas las 210
  iteraciones comunes (`report/reproducibilidad_giro.md`).
- **Tiempo con y sin checkpointing en el caso débil: no establecido.** Original 1,89 s
  (con) frente a 2,29 s (sin); repetición 2,29 s frente a 2,09 s. Una medida de cada.
- **Fuente de primer orden en el tiempo.** Se suma después de cada paso del solver; no se
  ha medido su efecto.
