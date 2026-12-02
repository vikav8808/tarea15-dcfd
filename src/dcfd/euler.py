"""Fisica de las ecuaciones de Euler 2D (gas ideal) y flujo numerico HLLC.

Convenio de estados (primer eje = variable):
    primitivas   W = [rho, u, v, p]
    conservadas  U = [rho, rho*u, rho*v, E],  E = p/(gamma-1) + rho*(u^2+v^2)/2
Los ejes siguientes son espaciales: (4, nx, ny).
"""
import jax.numpy as jnp

GAMMA = 1.4


def prim_to_cons(W, gamma=GAMMA):
    rho, u, v, p = W
    E = p / (gamma - 1.0) + 0.5 * rho * (u * u + v * v)
    return jnp.stack([rho, rho * u, rho * v, E])


def cons_to_prim(U, gamma=GAMMA):
    rho, mx, my, E = U
    u = mx / rho
    v = my / rho
    p = (gamma - 1.0) * (E - 0.5 * rho * (u * u + v * v))
    return jnp.stack([rho, u, v, p])


def flux_x(W, gamma=GAMMA):
    """Flujo fisico en direccion x a partir de primitivas."""
    rho, u, v, p = W
    E = p / (gamma - 1.0) + 0.5 * rho * (u * u + v * v)
    return jnp.stack([rho * u, rho * u * u + p, rho * u * v, u * (E + p)])


def sound_speed(W, gamma=GAMMA):
    return jnp.sqrt(gamma * W[3] / W[0])


# ---------------------------------------------------------------- limitadores
def minmod(a, b):
    return 0.5 * (jnp.sign(a) + jnp.sign(b)) * jnp.minimum(jnp.abs(a), jnp.abs(b))


def vanleer(a, b):
    """Media armonica de las dos pendientes si tienen el mismo signo; 0 si no.

    El doble `where` evita dividir por cero (y evita NaN en el gradiente:
    con un solo `where`, JAX propaga NaN desde la rama no seleccionada).
    """
    ab = a * b
    same_sign = ab > 0.0
    denom = jnp.where(same_sign, a + b, 1.0)
    return jnp.where(same_sign, 2.0 * ab / denom, 0.0)


def vanalbada(a, b, eps=1e-8):
    """Limitador de van Albada: version SUAVE (infinitamente derivable).

    minmod y van Leer cumplen lim(h*a, h*b) = h*lim(a, b) con un pico en
    a = b = 0, asi que NO son derivables en estados uniformes (gas en reposo).
    Aqui eps > 0 redondea ese pico: para |a|,|b| << sqrt(eps) la pendiente
    tiende a la centrada (a+b)/2, que es lineal.
    """
    return ((b * b + eps) * a + (a * a + eps) * b) / (a * a + b * b + 2.0 * eps)


LIMITERS = {"minmod": minmod, "vanleer": vanleer, "vanalbada": vanalbada}


# ----------------------------------------------------------------------- HLLC
def hllc_flux(WL, WR, gamma=GAMMA):
    """Flujo HLLC (Toro, cap. 10) en direccion x entre los estados WL y WR.

    Velocidades de onda: estimacion simple de Davis,
        SL = min(uL - cL, uR - cR),  SR = max(uL + cL, uR + cR).
    """
    rl, ul, vl, pl = WL
    rr, ur, vr, pr = WR
    cl = jnp.sqrt(gamma * pl / rl)
    cr = jnp.sqrt(gamma * pr / rr)

    SL = jnp.minimum(ul - cl, ur - cr)
    SR = jnp.maximum(ul + cl, ur + cr)

    ql = rl * (SL - ul)  # < 0 siempre
    qr = rr * (SR - ur)  # > 0 siempre
    Ss = (pr - pl + ul * ql - ur * qr) / (ql - qr)  # velocidad del contacto

    UL = prim_to_cons(WL, gamma)
    UR = prim_to_cons(WR, gamma)
    FL = flux_x(WL, gamma)
    FR = flux_x(WR, gamma)

    def star_state(W, U, S, q):
        r, u, v, p = W
        f = q / (S - Ss)
        return jnp.stack(
            [f, f * Ss, f * v, f * (U[3] / r + (Ss - u) * (Ss + p / q))]
        )

    FsL = FL + SL * (star_state(WL, UL, SL, ql) - UL)
    FsR = FR + SR * (star_state(WR, UR, SR, qr) - UR)

    return jnp.where(
        SL >= 0.0, FL, jnp.where(Ss >= 0.0, FsL, jnp.where(SR > 0.0, FsR, FR))
    )
