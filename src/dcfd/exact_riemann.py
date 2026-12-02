"""Solucion exacta del problema de Riemann para Euler 1D (Toro, cap. 4).

Solo NumPy/SciPy: es la REFERENCIA para validar el solver, no forma parte
del codigo derivable. No trata la generacion de vacio.
"""
import numpy as np
from scipy.optimize import brentq


def _f(p, rk, pk, ck, g):
    """Funcion f_K(p) de Toro: salto de velocidad a traves de la onda K."""
    if p > pk:  # choque
        A = 2.0 / ((g + 1.0) * rk)
        B = (g - 1.0) / (g + 1.0) * pk
        return (p - pk) * np.sqrt(A / (p + B))
    # rarefaccion
    return 2.0 * ck / (g - 1.0) * ((p / pk) ** ((g - 1.0) / (2.0 * g)) - 1.0)


def star_state(left, right, g=1.4):
    """Devuelve (p*, u*) para left=(rho,u,p), right=(rho,u,p)."""
    rl, ul, pl = left
    rr, ur, pr = right
    cl, cr = np.sqrt(g * pl / rl), np.sqrt(g * pr / rr)

    def func(p):
        return _f(p, rl, pl, cl, g) + _f(p, rr, pr, cr, g) + ur - ul

    ps = brentq(func, 1e-12, 1e3 * max(pl, pr), xtol=1e-14, rtol=1e-14)
    us = 0.5 * (ul + ur) + 0.5 * (_f(ps, rr, pr, cr, g) - _f(ps, rl, pl, cl, g))
    return ps, us


def sample(xi, left, right, g=1.4):
    """Solucion (rho, u, p) en los puntos xi = (x - x0)/t."""
    rl, ul, pl = left
    rr, ur, pr = right
    cl, cr = np.sqrt(g * pl / rl), np.sqrt(g * pr / rr)
    ps, us = star_state(left, right, g)
    gm = (g - 1.0) / (g + 1.0)
    out = np.empty((3, len(xi)))

    for k, s in enumerate(xi):
        if s <= us:  # a la izquierda del contacto
            if ps > pl:  # choque izquierdo
                SL = ul - cl * np.sqrt((g + 1) / (2 * g) * ps / pl + (g - 1) / (2 * g))
                if s < SL:
                    w = (rl, ul, pl)
                else:
                    w = (rl * (ps / pl + gm) / (gm * ps / pl + 1.0), us, ps)
            else:  # rarefaccion izquierda
                cs = cl * (ps / pl) ** ((g - 1) / (2 * g))
                if s < ul - cl:
                    w = (rl, ul, pl)
                elif s > us - cs:
                    w = (rl * (ps / pl) ** (1.0 / g), us, ps)
                else:
                    c = 2.0 / (g + 1) * (cl + 0.5 * (g - 1) * (ul - s))
                    u = 2.0 / (g + 1) * (cl + 0.5 * (g - 1) * ul + s)
                    w = (rl * (c / cl) ** (2 / (g - 1)), u, pl * (c / cl) ** (2 * g / (g - 1)))
        else:  # a la derecha del contacto
            if ps > pr:  # choque derecho
                SR = ur + cr * np.sqrt((g + 1) / (2 * g) * ps / pr + (g - 1) / (2 * g))
                if s > SR:
                    w = (rr, ur, pr)
                else:
                    w = (rr * (ps / pr + gm) / (gm * ps / pr + 1.0), us, ps)
            else:  # rarefaccion derecha
                cs = cr * (ps / pr) ** ((g - 1) / (2 * g))
                if s > ur + cr:
                    w = (rr, ur, pr)
                elif s < us + cs:
                    w = (rr * (ps / pr) ** (1.0 / g), us, ps)
                else:
                    c = 2.0 / (g + 1) * (cr - 0.5 * (g - 1) * (ur - s))
                    u = 2.0 / (g + 1) * (-cr + 0.5 * (g - 1) * ur + s)
                    w = (rr * (c / cr) ** (2 / (g - 1)), u, pr * (c / cr) ** (2 * g / (g - 1)))
        out[:, k] = w
    return out
