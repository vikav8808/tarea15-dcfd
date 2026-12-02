"""Casos de prueba: condiciones iniciales y soluciones de referencia."""
import jax.numpy as jnp
import numpy as np

from . import exact_riemann
from .euler import GAMMA, prim_to_cons
from .solver import cfl_number, simulate_jit, time_grid

SOD_LEFT = (1.0, 0.0, 1.0)  # (rho, u, p)
SOD_RIGHT = (0.125, 0.0, 0.1)


def centers(n, length=1.0):
    d = length / n
    return (np.arange(n) + 0.5) * d, d


def run_sod(n, t_end=0.2, limiter="vanleer", cfl=0.2, axis="x", scheme="split"):
    """Tubo de Sod sobre el solver 2D (2 celdas en la direccion transversal).

    Devuelve (x, W_num[rho,u,p], W_exacta, cfl_final).
    """
    x, d = centers(n)
    left = x < 0.5
    rho = np.where(left, SOD_LEFT[0], SOD_RIGHT[0])
    p = np.where(left, SOD_LEFT[2], SOD_RIGHT[2])
    zero = np.zeros(n)
    W1d = np.stack([rho, zero, zero, p])  # (4, n)
    if axis == "x":
        W0 = np.repeat(W1d[:, :, None], 2, axis=2)  # (4, n, 2)
        dx, dy, bcs = d, 1.0, ("outflow", "periodic")
    else:
        W0 = np.repeat(W1d[:, None, :], 2, axis=1)  # (4, 2, n)
        dx, dy, bcs = 1.0, d, ("periodic", "outflow")
    U0 = prim_to_cons(jnp.asarray(W0))
    dt, nsteps = time_grid(U0, t_end, dx, dy, cfl=cfl)
    U = simulate_jit(U0, dt, nsteps, dx, dy, bc_x=bcs[0], bc_y=bcs[1],
                     limiter=limiter, scheme=scheme)
    cfl_end = float(cfl_number(U, dt, dx, dy))
    U = np.asarray(U)
    if axis == "x":
        rho_n, m_n, E_n = U[0, :, 0], U[1, :, 0], U[3, :, 0]
    else:
        rho_n, m_n, E_n = U[0, 0, :], U[2, 0, :], U[3, 0, :]
    u_n = m_n / rho_n
    p_n = (GAMMA - 1.0) * (E_n - 0.5 * rho_n * u_n**2)
    exact = exact_riemann.sample((x - 0.5) / t_end, SOD_LEFT, SOD_RIGHT, GAMMA)
    return x, np.stack([rho_n, u_n, p_n]), exact, cfl_end


def density_wave(n, u0=1.0, v0=1.0, amp=0.2):
    """Onda de densidad suave adveccionada (u, v, p constantes): solucion
    exacta rho(x - u0 t, y - v0 t). Dominio [0,1]^2 periodico."""
    x, d = centers(n)
    X, Y = np.meshgrid(x, x, indexing="ij")
    rho = 1.0 + amp * np.sin(2 * np.pi * (X + Y))
    one = np.ones_like(rho)
    W0 = np.stack([rho, u0 * one, v0 * one, one])
    return prim_to_cons(jnp.asarray(W0)), d


def run_density_wave(n, t_end=1.0, limiter="vanleer", cfl=0.4, scheme="split"):
    """Tras t_end=1 con u0=v0=1 la onda vuelve a su posicion inicial.
    Devuelve el error L1 en densidad."""
    U0, d = density_wave(n)
    dt, nsteps = time_grid(U0, t_end, d, d, cfl=cfl)
    U = simulate_jit(U0, dt, nsteps, d, d, limiter=limiter, scheme=scheme)
    return float(np.mean(np.abs(np.asarray(U[0]) - np.asarray(U0[0]))))


def pressure_pulse(n, amp=0.5, width=0.1, x0=0.5, y0=0.5):
    """Gas en reposo con un pulso gaussiano de presion. Dominio periodico."""
    x, d = centers(n)
    X, Y = jnp.meshgrid(jnp.asarray(x), jnp.asarray(x), indexing="ij")
    p = 1.0 + amp * jnp.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / (2 * width**2))
    one = jnp.ones_like(p)
    return prim_to_cons(jnp.stack([one, 0 * one, 0 * one, p])), d


def smooth_state(n, amp=1.0):
    """Estado suave y generico (ninguna variable uniforme, sin simetrias):
    es donde tiene sentido comparar jax.grad con diferencias finitas.
    Dominio [0,1]^2 periodico. `amp` escala las perturbaciones."""
    x, d = centers(n)
    X, Y = jnp.meshgrid(jnp.asarray(x), jnp.asarray(x), indexing="ij")
    k = 2.0 * jnp.pi
    rho = 1.0 + amp * 0.20 * jnp.sin(k * (X + 0.1)) * jnp.cos(k * (Y + 0.3))
    u = 0.30 + amp * 0.20 * jnp.sin(k * (X + 2.0 * Y) + 0.7)
    v = -0.20 + amp * 0.15 * jnp.cos(k * (2.0 * X - Y) + 1.3)
    p = 1.0 + amp * 0.10 * jnp.sin(k * (X - Y) + 2.1)
    return prim_to_cons(jnp.stack([rho, u, v, p])), d


def periodic_pulse_pressure(X, Y, amp, width, x0, y0):
    """p = 1 + amp * exp((cos(2 pi (X-x0)) + cos(2 pi (Y-y0)) - 2) / (2 pi w)^2).

    Periodico de periodo 1 en X e Y e infinitamente derivable (tambien a
    traves del borde del dominio). Para w << 1 tiende a la gaussiana
    exp(-r^2 / (2 w^2)), porque cos(z) - 1 ~ -z^2/2. Depende de w solo a
    traves de w^2: w y -w dan el mismo pulso.
    """
    k = 2.0 * jnp.pi
    arg = (jnp.cos(k * (X - x0)) + jnp.cos(k * (Y - y0)) - 2.0) / (k * width) ** 2
    return 1.0 + amp * jnp.exp(arg)


def periodic_pulse(n, amp=0.5, width=0.1, x0=0.5, y0=0.5):
    """Gas en reposo con un pulso de presion PERIODICO (ver
    periodic_pulse_pressure). A diferencia de pressure_pulse, no deja un salto
    en el borde cuando el pulso es ancho o esta descentrado. Derivable
    respecto a (amp, width, x0, y0)."""
    x, d = centers(n)
    X, Y = jnp.meshgrid(jnp.asarray(x), jnp.asarray(x), indexing="ij")
    p = periodic_pulse_pressure(X, Y, amp, width, x0, y0)
    one = jnp.ones_like(p)
    return prim_to_cons(jnp.stack([one, 0 * one, 0 * one, p])), d
