"""Solver de volumenes finitos para Euler 2D, escrito para ser derivable.

Esquema: reconstruccion MUSCL en primitivas + flujo HLLC + SSP-RK2 (Heun),
sin separacion dimensional (metodo de lineas). Segundo orden en zonas suaves.

Decisiones pensadas para jax.grad:
  * paso de tiempo FIJO y numero de pasos FIJO (lax.scan). Un while_loop con
    dt adaptativo por CFL no se puede derivar en modo inverso.
  * nada de actualizaciones in-place ni `if` sobre valores de arrays.
  * condiciones de contorno con jnp.take sobre indices (periodic / outflow).
"""
import jax
import jax.numpy as jnp
from jax import lax

from .euler import GAMMA, LIMITERS, cons_to_prim, hllc_flux, sound_speed

NG = 2  # celdas fantasma por lado


def _with_ghosts(q, bc):
    """Anade NG celdas fantasma por lado a lo largo del eje 1 (x)."""
    n = q.shape[1]
    i = jnp.arange(-NG, n + NG)
    if bc == "periodic":
        idx = i % n
    elif bc == "outflow":
        idx = jnp.clip(i, 0, n - 1)
    else:
        raise ValueError(f"bc desconocida: {bc}")
    return jnp.take(q, idx, axis=1)


def rhs_x(U, dx, bc, gamma, limiter):
    """-dF/dx. U tiene forma (4, nx, ny); se opera a lo largo del eje 1."""
    W = _with_ghosts(cons_to_prim(U, gamma), bc)  # (4, nx+4, ny)
    dL = W[:, 1:-1] - W[:, :-2]
    dR = W[:, 2:] - W[:, 1:-1]
    slope = LIMITERS[limiter](dL, dR)  # (4, nx+2, ny)
    Wc = W[:, 1:-1]
    WL = (Wc + 0.5 * slope)[:, :-1]  # lado izquierdo de las nx+1 caras
    WR = (Wc - 0.5 * slope)[:, 1:]  # lado derecho
    F = hllc_flux(WL, WR, gamma)  # (4, nx+1, ny)
    return -(F[:, 1:] - F[:, :-1]) / dx


def _swap_xy(U):
    """Intercambia x<->y: ejes espaciales y componentes de momento."""
    return jnp.swapaxes(jnp.stack([U[0], U[2], U[1], U[3]]), 1, 2)


def rhs(U, dx, dy, bc_x, bc_y, gamma, limiter):
    Lx = rhs_x(U, dx, bc_x, gamma, limiter)
    # la direccion y reutiliza rhs_x sobre el estado con x e y intercambiados
    Ly = _swap_xy(rhs_x(_swap_xy(U), dy, bc_y, gamma, limiter))
    return Lx + Ly


def step(U, dt, dx, dy, bc_x, bc_y, gamma, limiter):
    """Un paso SSP-RK2 (Heun)."""
    U1 = U + dt * rhs(U, dx, dy, bc_x, bc_y, gamma, limiter)
    U2 = U1 + dt * rhs(U1, dx, dy, bc_x, bc_y, gamma, limiter)
    return 0.5 * (U + U2)


def simulate(U0, dt, nsteps, dx, dy, bc_x="periodic", bc_y="periodic",
             gamma=GAMMA, limiter="vanleer"):
    """Avanza nsteps pasos de tamano dt. Derivable respecto a U0 (y a dt)."""

    def body(U, _):
        return step(U, dt, dx, dy, bc_x, bc_y, gamma, limiter), None

    U, _ = lax.scan(body, U0, None, length=nsteps)
    return U


simulate_jit = jax.jit(
    simulate, static_argnames=("nsteps", "bc_x", "bc_y", "limiter")
)


# ------------------------------------------------------------- paso de tiempo
def cfl_number(U, dt, dx, dy, gamma=GAMMA):
    """dt * max(|u|+c)/dx + dt * max(|v|+c)/dy. Debe quedar por debajo de 1."""
    W = cons_to_prim(U, gamma)
    c = sound_speed(W, gamma)
    sx = jnp.max(jnp.abs(W[1]) + c)
    sy = jnp.max(jnp.abs(W[2]) + c)
    return dt * (sx / dx + sy / dy)


def time_grid(U0, t_end, dx, dy, cfl=0.4, gamma=GAMMA):
    """Devuelve (dt, nsteps) con dt fijo tal que nsteps*dt = t_end.

    OJO: usa las velocidades del estado INICIAL. Si durante la simulacion las
    ondas se aceleran (p. ej. Sod), hay que bajar `cfl` y comprobar despues
    con cfl_number(U_final, ...) que seguimos por debajo de 1.
    """
    dt_max = cfl / float(cfl_number(U0, 1.0, dx, dy, gamma))
    nsteps = int(-(-t_end // dt_max))  # ceil
    return t_end / nsteps, nsteps
