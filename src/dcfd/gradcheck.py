"""Gradiente a traves del bucle temporal y su verificacion.

Funcional:  L(U0) = sum (U(T; U0) - U_obj)^2 * dx * dy
Gradiente:  jax.grad (modo inverso) atraviesa los nsteps pasos de lax.scan.

Verificacion por derivada direccional: para una direccion v con |v| = 1,
    AD:  <grad L, v>
    DF:  (L(U0 + h v) - L(U0 - h v)) / (2 h)        (centrada, error O(h^2))
El error de DF tiene forma de V al variar h: truncamiento (h grande) frente
a redondeo ~ eps_maquina * |L| / h (h pequeno). Se compara en el minimo.
"""
import jax
import jax.numpy as jnp
import numpy as np

from .solver import simulate, simulate_checkpointed

HS = 10.0 ** np.arange(-2.0, -9.5, -0.5)


def make_loss(target, dt, nsteps, dx, dy, checkpoint=False, **solver_kw):
    """Devuelve L(U0), compilada con jit. Con checkpoint=True el bucle
    temporal usa simulate_checkpointed (mismo valor, menos memoria al derivar)."""
    sim = simulate_checkpointed if checkpoint else simulate

    def loss(U0):
        U = sim(U0, dt, nsteps, dx, dy, **solver_kw)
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


def full_gradient_error(loss, U0, hs=(1e-6, 1e-7)):
    """min_h ||g_AD - g_DF(h)|| / ||g_AD||  y el gradiente AD."""
    g = np.asarray(jax.grad(loss)(U0))
    errs = [np.linalg.norm(g - fd_gradient(loss, U0, h)) / np.linalg.norm(g) for h in hs]
    return min(errs), g


def gradient_check(loss, U0, v, hs=HS):
    """Devuelve (ad, tabla) con filas (h, df_centrada, error_relativo)."""
    ad = directional_ad(loss, U0, v)
    rows = []
    for h in hs:
        fd = fd_central(loss, U0, v, float(h))
        rows.append((h, fd, abs(fd - ad) / abs(ad)))
    return ad, np.array(rows)


def build_problem(state, n, t_end, limiter, cfl=0.3, scheme="unsplit",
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
