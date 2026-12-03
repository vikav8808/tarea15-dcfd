"""Solver de volumenes finitos para Euler 2D, escrito para ser derivable.

Reconstruccion MUSCL en primitivas + flujo HLLC + SSP-RK2 (Heun). Segundo
orden en zonas suaves. Dos formas de combinar las direcciones (`scheme`):
  * "split":   separacion dimensional de Strang, X(dt/2) Y(dt) X(dt/2).
               Es el esquema de las Tareas 7 y 9 del enunciado y el valor
               por defecto. No es exactamente simetrico en x <-> y.
  * "unsplit": metodo de lineas, las dos direcciones a la vez.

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


def step_unsplit(U, dt, dx, dy, bc_x, bc_y, gamma, limiter):
    """Un paso SSP-RK2 (Heun) con las dos direcciones a la vez."""
    U1 = U + dt * rhs(U, dx, dy, bc_x, bc_y, gamma, limiter)
    U2 = U1 + dt * rhs(U1, dx, dy, bc_x, bc_y, gamma, limiter)
    return 0.5 * (U + U2)


def sweep_x(U, dt, dx, bc, gamma, limiter):
    """Barrido 1D en x: un paso SSP-RK2 solo con los flujos en x."""
    U1 = U + dt * rhs_x(U, dx, bc, gamma, limiter)
    U2 = U1 + dt * rhs_x(U1, dx, bc, gamma, limiter)
    return 0.5 * (U + U2)


def sweep_y(U, dt, dy, bc, gamma, limiter):
    return _swap_xy(sweep_x(_swap_xy(U), dt, dy, bc, gamma, limiter))


def step_split(U, dt, dx, dy, bc_x, bc_y, gamma, limiter):
    """Separacion dimensional de Strang (segundo orden): X(dt/2) Y(dt) X(dt/2)."""
    U = sweep_x(U, 0.5 * dt, dx, bc_x, gamma, limiter)
    U = sweep_y(U, dt, dy, bc_y, gamma, limiter)
    return sweep_x(U, 0.5 * dt, dx, bc_x, gamma, limiter)


STEPS = {"unsplit": step_unsplit, "split": step_split}


def simulate(U0, dt, nsteps, dx, dy, bc_x="periodic", bc_y="periodic",
             gamma=GAMMA, limiter="vanleer", scheme="split"):
    """Avanza nsteps pasos de tamano dt. Derivable respecto a U0 (y a dt)."""
    step = STEPS[scheme]

    def body(U, _):
        return step(U, dt, dx, dy, bc_x, bc_y, gamma, limiter), None

    U, _ = lax.scan(body, U0, None, length=nsteps)
    return U


simulate_jit = jax.jit(
    simulate, static_argnames=("nsteps", "bc_x", "bc_y", "limiter", "scheme")
)


# Memoria que guarda el modo inverso por cada paso de tiempo, medida en
# "estados" (un estado = 4 nx ny numeros), contada con jax.vjp de un paso en
# 64 x 64 con van Albada:
#   split:   585 arrays, 156.6 estados (19.6 MB; la medida de memoria da lo
#            mismo, ~20 MB por paso frente a 0.125 MB por estado)
#   unsplit: 387 arrays, 104.4 estados (13.1 MB)
# El valor de abajo es el de split + van Albada, que es la configuracion con la
# que se deriva en este trabajo. Con unsplit el tramo optimo seria algo mayor
# (sqrt(nsteps / 104)); el valor por defecto NO se adapta al esquema.
STEP_STORAGE_IN_STATES = 157.0


def split_steps(nsteps, n_inner=None):
    """Reparte nsteps en n_outer tramos de n_inner pasos mas un resto:
    nsteps = n_outer * n_inner + rest.

    Memoria del gradiente con checkpointing ~ n_outer estados (uno por tramo)
    + los intermedios de UN tramo, n_inner * R estados, con
    R = STEP_STORAGE_IN_STATES. El minimo de nsteps / n_inner + R * n_inner
    esta en n_inner = sqrt(nsteps / R), que es el valor por defecto. (La
    primera version usaba sqrt(nsteps), que supone R = 1: guardaba 5 veces mas
    memoria de la necesaria con 2048 pasos.) Se puede fijar otro n_inner; se
    recorta a [1, nsteps]."""
    if n_inner is None:
        n_inner = int(round((nsteps / STEP_STORAGE_IN_STATES) ** 0.5))
    n_inner = max(1, min(int(n_inner), nsteps))
    n_outer = nsteps // n_inner
    return n_outer, n_inner, nsteps - n_outer * n_inner


def simulate_checkpointed(U0, dt, nsteps, dx, dy, bc_x="periodic",
                          bc_y="periodic", gamma=GAMMA, limiter="vanleer",
                          scheme="split", n_inner=None):
    """Igual que `simulate` (mismo resultado), pero con checkpointing.

    Problema: para derivar en modo inverso, lax.scan guarda los intermedios de
    TODOS los pasos -> memoria O(nsteps).
    Solucion: scan de dos niveles. El tramo interior va envuelto en
    jax.checkpoint, que NO guarda sus intermedios: solo se guarda el estado a
    la entrada de cada tramo y, en la pasada hacia atras, el tramo se vuelve a
    simular para reconstruirlos. Memoria ~ n_outer estados + los intermedios
    de un tramo; con el tramo por defecto (ver split_steps) crece como
    sqrt(nsteps). `n_inner` fija otro tamano de tramo.
    Medido (results/cost_segment.json, 64 x 64): la memoria anadida sigue
    0.125 MB * n_outer + 19.6 MB * n_inner con un resto de 2 a 24 MB, y el
    tiempo no empeora al acortar el tramo.
    """
    step = STEPS[scheme]
    n_outer, n_inner, rest = split_steps(nsteps, n_inner)

    def body(U, _):
        return step(U, dt, dx, dy, bc_x, bc_y, gamma, limiter), None

    @jax.checkpoint
    def segment(U):
        U, _ = lax.scan(body, U, None, length=n_inner)
        return U

    def outer(U, _):
        return segment(U), None

    U, _ = lax.scan(outer, U0, None, length=n_outer)
    if rest:
        U, _ = lax.scan(body, U, None, length=rest)
    return U


def simulate_batch(U0_batch, dt, nsteps, dx, dy, **kw):
    """Simula a la vez un lote de condiciones iniciales, forma (B, 4, nx, ny),
    con jax.vmap: una sola compilacion y sin bucle de Python sobre el lote."""
    return jax.vmap(lambda U0: simulate(U0, dt, nsteps, dx, dy, **kw))(U0_batch)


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
