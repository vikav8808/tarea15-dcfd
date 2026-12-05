"""Gradiente a traves del bucle temporal y su verificacion.

Funcional:  L(U0) = sum (U(T; U0) - U_obj)^2 * dx * dy
Gradiente:  jax.grad (modo inverso) atraviesa los nsteps pasos de lax.scan.

Verificacion: diferencias finitas centradas,
    DF:  (L(U0 + h v) - L(U0 - h v)) / (2 h),
componente a componente (gradiente completo) o a lo largo de una direccion v.

Que h se usa y por que (medido en el estado suave, 16 x 16, van Albada; tabla
entera en results/gradcheck.json):
- h > ~1e-6: el error lo dominan unas pocas incognitas cuya perturbacion cruza
  un cambio de rama del min/max de las velocidades de onda de Davis en HLLC
  (el esquema es derivable solo a trozos; ver dcfd.branches). Ahi el error NO
  baja como h^2: se queda en una meseta hasta que h es menor que la distancia
  al cambio de rama.
- h < ~1e-7: domina el redondeo (el error crece como 1 / h).
- El requisito de la tarea (error del gradiente completo < 1e-6) se comprueba
  en los tres h de H_REQUIREMENT = (1e-6, 3.16e-7, 1e-7), sin escoger el mejor.

Estos h se eligieron DESPUES de ver los datos. El primer criterio, fijado de
antemano, era H_CUBE = eps_maquina^(1/3) ~ 6.1e-6 (optimo de la diferencia
centrada si el error de truncamiento fuera O(h^2)): con el NO se cumple el
requisito (error 2.0e-6 con split, 1.9e-6 con unsplit), porque este esquema
no tiene error O(h^2). Se conserva en la tabla y en un test que lo documenta.
"""
import jax
import jax.numpy as jnp
import numpy as np

from .solver import simulate, simulate_checkpointed

HS = 10.0 ** np.arange(-2.0, -9.5, -0.5)          # barrido ancho, solo para dibujar
H_REQUIREMENT = (1e-6, float(10.0 ** -6.5), 1e-7)  # donde se exige el requisito
H_CUBE = float(np.finfo(float).eps ** (1.0 / 3.0))  # primer criterio: no se cumple
H_SQRT = float(np.sqrt(np.finfo(float).eps))       # solo como fila de la tabla
H_INTERVAL = tuple(float(h) for h in 10.0 ** np.arange(-5.0, -7.25, -0.5))  # 1e-5 ... 1e-7
H_TABLE = tuple(sorted(set(H_INTERVAL) | {H_CUBE, H_SQRT, float(10.0 ** -7.5), 1e-8,
                                           float(10.0 ** -8.5)}, reverse=True))


def make_loss(target, dt, nsteps, dx, dy, checkpoint=False, n_inner=None, **solver_kw):
    """Devuelve L(U0), compilada con jit. Con checkpoint=True el bucle
    temporal usa simulate_checkpointed (mismo valor, menos memoria al derivar);
    n_inner fija el tamano del tramo (por defecto sqrt(nsteps / 157),
    solver.split_steps)."""
    def loss(U0):
        if checkpoint:
            U = simulate_checkpointed(U0, dt, nsteps, dx, dy, n_inner=n_inner, **solver_kw)
        else:
            U = simulate(U0, dt, nsteps, dx, dy, **solver_kw)
        return jnp.sum((U - target) ** 2) * dx * dy

    return jax.jit(loss)


def random_direction(shape, seed):
    """Direccion aleatoria de norma 1, con semilla explicita de JAX."""
    v = jax.random.normal(jax.random.PRNGKey(seed), shape)
    return v / jnp.linalg.norm(v)


def fd_central(loss, U0, v, h):
    return float(loss(U0 + h * v) - loss(U0 - h * v)) / (2.0 * h)


def fd_one_sided(loss, U0, v, h):
    """(derivada hacia delante, derivada hacia atras). Si la funcion es
    derivable coinciden cuando h -> 0; si hay un pico, no."""
    L0 = float(loss(U0))
    return (float(loss(U0 + h * v)) - L0) / h, (L0 - float(loss(U0 - h * v))) / h


def kink_ratio(loss, U0, v, h):
    """|delante - atras| / |centrada|. Tiende a 0 como O(h) si L es derivable
    en U0 a lo largo de v; se queda en O(1) si U0 esta sobre un pico."""
    f, b = fd_one_sided(loss, U0, v, h)
    return abs(f - b) / abs(0.5 * (f + b))


def directional_ad(loss, U0, v):
    """<grad L, v> con modo inverso (jax.grad)."""
    return float(jnp.vdot(jax.grad(loss)(U0), v))


def directional_jvp(loss, U0, v):
    """La misma derivada con modo directo (jax.jvp): comprobacion
    independiente de la propia diferenciacion automatica."""
    return float(jax.jvp(loss, (U0,), (v,))[1])


def fd_gradient(loss, U0, h):
    """Gradiente COMPLETO por diferencias finitas centradas: 2 simulaciones por
    cada componente de U0. Es lo que el modo inverso evita (su coste no depende
    del numero de incognitas); aqui solo sirve como referencia en mallas pequenas."""
    x = np.asarray(U0, dtype=float)
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        e = np.zeros_like(x)
        e[i] = h
        g[i] = float(loss(jnp.asarray(x + e)) - loss(jnp.asarray(x - e))) / (2.0 * h)
    return g


def full_gradient_table(loss, U0, hs=H_TABLE):
    """Gradiente AD y, para cada h, un dict con
      error            ||g_AD - g_DF(h)|| / ||g_AD||   (la medida del requisito)
      median_component mediana de |d_i| / |g_i|, con d = g_DF - g_AD
      frac_components  fraccion de incognitas con |d_i| / |g_i| < 1e-6
      top20_fraction   parte de ||d||^2 que llevan las 20 peores incognitas
      max_component    max |d_i| / ||g_AD||
    Cada h cuesta 2 simulaciones por incognita."""
    g = np.asarray(jax.grad(loss)(U0))
    norm = np.linalg.norm(g)
    rows = []
    for h in hs:
        d = np.abs(fd_gradient(loss, U0, float(h)) - g).ravel()
        rel = d / np.abs(g).ravel()
        d2 = np.sort(d * d)[::-1]
        rows.append(dict(h=float(h), error=float(np.linalg.norm(d) / norm),
                         median_component=float(np.median(rel)),
                         frac_components=float(np.mean(rel < 1e-6)),
                         top20_fraction=float(d2[:20].sum() / d2.sum()),
                         max_component=float(d.max() / norm)))
    return g, rows


def full_gradient_error(loss, U0, h):
    """||g_AD - g_DF(h)|| / ||g_AD|| para UN h dado, y el gradiente AD."""
    g, rows = full_gradient_table(loss, U0, hs=(h,))
    return rows[0]["error"], g


def directional_errors(loss, U0, v, hs=H_INTERVAL):
    """Filas (h, error relativo de la derivada direccional) para cada h."""
    _, table = gradient_check(loss, U0, v, hs=hs)
    return table[:, [0, 2]]


def gradient_check(loss, U0, v, hs=HS):
    """Devuelve (ad, tabla) con filas (h, df_centrada, error_relativo)."""
    ad = directional_ad(loss, U0, v)
    rows = []
    for h in hs:
        fd = fd_central(loss, U0, v, float(h))
        rows.append((h, fd, abs(fd - ad) / abs(ad)))
    return ad, np.array(rows)


def build_problem(state, n, t_end, limiter, cfl=0.3, scheme="split",
                  checkpoint=False):
    """Problema de prueba: devuelve (loss, U0).

    state = "smooth": estado suave generico (cases.smooth_state).
    state = "rest":   gas en reposo con pulso de presion (cases.pressure_pulse).
    El objetivo es el estado final de una simulacion con otra condicion inicial.
    """
    from . import cases
    from .solver import time_grid

    U0, d = cases.smooth_state(n) if state == "smooth" else cases.pressure_pulse(n)
    dt, nsteps = time_grid(U0, t_end, d, d, cfl=cfl)
    U_other, _ = cases.smooth_state(n, amp=1.3)
    kw = dict(limiter=limiter, scheme=scheme)
    target = simulate(U_other, dt, nsteps, d, d, **kw)
    return make_loss(target, dt, nsteps, d, d, checkpoint=checkpoint, **kw), U0
