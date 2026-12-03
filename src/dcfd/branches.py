"""Donde deja de ser derivable el esquema con un limitador suave.

Con van Albada las unicas operaciones no suaves estan en el flujo HLLC:
    0  min de SL (Davis):  cambia de rama cuando (uL - cL) - (uR - cR) = 0
    1  max de SR (Davis):  cambia de rama cuando (uL + cL) - (uR + cR) = 0
    2  where SL >= 0       3  where S* >= 0 (contacto)       4  where SR > 0
Este modulo repite la simulacion guardando esos cinco "indicadores" en cada
cara, etapa de Runge-Kutta y paso de tiempo, y mide a que distancia de U0, a
lo largo de cada incognita, cambia de signo el mas cercano. Una diferencia
finita centrada con h mayor que esa distancia cruza el cambio de rama.

Solo es una herramienta de diagnostico (contorno periodico): el solver que se
deriva es dcfd.solver. `test_branches.py` comprueba que los dos dan el mismo
estado final.
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from .euler import GAMMA, LIMITERS, cons_to_prim, hllc_flux
from .solver import _swap_xy, _with_ghosts

KINDS = ("min de SL (Davis)", "max de SR (Davis)", "where SL >= 0",
         "where S* >= 0", "where SR > 0")
EVALS = {"split": ("X(dt/2), etapa 1", "X(dt/2), etapa 2", "Y(dt), etapa 1",
                   "Y(dt), etapa 2", "X(dt/2) final, etapa 1", "X(dt/2) final, etapa 2"),
         "unsplit": ("etapa 1, caras x", "etapa 1, caras y",
                     "etapa 2, caras x", "etapa 2, caras y")}


def _rhs_x_indicators(U, dx, limiter, gamma):
    """Como solver.rhs_x, y ademas los indicadores, forma (5, nx+1, ny)."""
    W = _with_ghosts(cons_to_prim(U, gamma), "periodic")
    dL = W[:, 1:-1] - W[:, :-2]
    dR = W[:, 2:] - W[:, 1:-1]
    slope = LIMITERS[limiter](dL, dR)
    Wc = W[:, 1:-1]
    WL = (Wc + 0.5 * slope)[:, :-1]
    WR = (Wc - 0.5 * slope)[:, 1:]
    rl, ul, _, pl = WL
    rr, ur, _, pr = WR
    cl = jnp.sqrt(gamma * pl / rl)
    cr = jnp.sqrt(gamma * pr / rr)
    SL = jnp.minimum(ul - cl, ur - cr)
    SR = jnp.maximum(ul + cl, ur + cr)
    ql = rl * (SL - ul)
    qr = rr * (SR - ur)
    Ss = (pr - pl + ul * ql - ur * qr) / (ql - qr)
    ind = jnp.stack([(ul - cl) - (ur - cr), (ul + cl) - (ur + cr), SL, Ss, SR])
    F = hllc_flux(WL, WR, gamma)
    return -(F[:, 1:] - F[:, :-1]) / dx, ind


def simulate_with_indicators(U0, dt, nsteps, dx, dy, limiter="vanalbada",
                             scheme="split", gamma=GAMMA):
    """Devuelve (U_final, indicadores) con indicadores de forma
    (nsteps, evaluaciones por paso, 5, caras, celdas transversales). En las
    evaluaciones en y los dos ultimos ejes son (cara en y, celda en x)."""
    def sweep(U, dt_, d, swap):
        if swap:
            U = _swap_xy(U)
        r1, i1 = _rhs_x_indicators(U, d, limiter, gamma)
        U1 = U + dt_ * r1
        r2, i2 = _rhs_x_indicators(U1, d, limiter, gamma)
        out = 0.5 * (U + U1 + dt_ * r2)
        return (_swap_xy(out) if swap else out), [i1, i2]

    def rhs(U):
        rx, ix = _rhs_x_indicators(U, dx, limiter, gamma)
        ry, iy = _rhs_x_indicators(_swap_xy(U), dy, limiter, gamma)
        return rx + _swap_xy(ry), [ix, iy]

    def step(U, _):
        if scheme == "split":
            inds = []
            for dt_, d, swap in ((0.5 * dt, dx, False), (dt, dy, True), (0.5 * dt, dx, False)):
                U, i = sweep(U, dt_, d, swap)
                inds += i
        else:
            r1, i1 = rhs(U)
            U1 = U + dt * r1
            r2, i2 = rhs(U1)
            U, inds = 0.5 * (U + U1 + dt * r2), i1 + i2
        return U, jnp.stack(inds)

    return lax.scan(step, U0, None, length=nsteps)


def branch_distances(U0, dt, nsteps, dx, dy, limiter="vanalbada", scheme="split",
                     batch=64):
    """Para cada incognita k de U0: distancia s (con signo) tal que el indicador
    mas cercano cambia de signo en U0 + s e_k, estimada linealmente,
    s = -I(U0) / (dI/dU0_k), con la derivada exacta (jax.jvp).

    Devuelve (dist, where): dist con la forma de U0; where, de forma
    U0.shape + (5,), con (paso, evaluacion, tipo, cara, celda) del indicador."""
    run = lambda U: simulate_with_indicators(U, dt, nsteps, dx, dy, limiter, scheme)[1]
    I0 = np.asarray(jax.jit(run)(U0))
    jvp_batch = jax.jit(jax.vmap(lambda v: jax.jvp(run, (U0,), (v,))[1]))
    size = int(np.prod(U0.shape))
    eye = np.eye(size).reshape((size,) + U0.shape)
    dist = np.empty(size)
    where = np.empty((size, 5), dtype=int)
    for a in range(0, size, batch):
        dI = np.asarray(jvp_batch(jnp.asarray(eye[a:a + batch])))
        with np.errstate(divide="ignore", invalid="ignore"):
            s = -I0[None] / dI
        s[~np.isfinite(s)] = np.inf
        flat = s.reshape(s.shape[0], -1)
        k = np.abs(flat).argmin(axis=1)
        dist[a:a + batch] = flat[np.arange(len(k)), k]
        where[a:a + batch] = np.stack(np.unravel_index(k, I0.shape), axis=1)
    return dist.reshape(U0.shape), where.reshape(U0.shape + (5,))


def branches_along(U0, v, dt, nsteps, dx, dy, limiter="vanalbada", scheme="split"):
    """Distancias |s| (ordenadas de menor a mayor) a las que cambia de signo
    cada indicador en U0 + s v, estimadas linealmente con jax.jvp. El numero de
    cambios de rama que cruza una diferencia centrada de paso h a lo largo de
    v es np.searchsorted(dist, h)."""
    run = lambda U: simulate_with_indicators(U, dt, nsteps, dx, dy, limiter, scheme)[1]
    I0, dI = jax.jit(lambda U, w: jax.jvp(run, (U,), (w,)))(U0, v)
    I0, dI = np.asarray(I0).ravel(), np.asarray(dI).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.abs(I0 / dI)
    return np.sort(s[np.isfinite(s)])
