"""Ampliacion: relaciones de Rankine-Hugoniot y seguimiento del choque de cabeza.

Solo NumPy (analisis de resultados; nada de esto se deriva). El choque avanza
hacia +x sobre gas en reposo (rho1, p1) y se refleja en x = 0.5, que por
simetria actua como pared.
"""
import numpy as np


def density_ratio(mach, gamma):
    """rho2 / rho1 detras de un choque de numero de Mach `mach`."""
    m2 = np.asarray(mach, dtype=float) ** 2
    return (gamma + 1.0) * m2 / ((gamma - 1.0) * m2 + 2.0)


def pressure_ratio(mach, gamma):
    """p2 / p1 detras de un choque de numero de Mach `mach`."""
    return 1.0 + 2.0 * gamma / (gamma + 1.0) * (np.asarray(mach, dtype=float) ** 2 - 1.0)


def mach_from_pressure_ratio(ratio, gamma):
    return np.sqrt(1.0 + (gamma + 1.0) / (2.0 * gamma) * (np.asarray(ratio, dtype=float) - 1.0))


def reflected_ratios(mach, gamma):
    """Choque de Mach `mach` que se refleja en una pared: devuelve
    (rho3 / rho1, p3 / p1, s3 / s1), con 3 el gas en reposo detras del choque
    reflejado y s = p / rho^gamma. Limite de Mach infinito con gamma = 5/3:
    rho3 / rho1 = 4 * 2.5 = 10."""
    r21, p21 = density_ratio(mach, gamma), pressure_ratio(mach, gamma)
    p32 = ((3.0 * gamma - 1.0) * p21 - (gamma - 1.0)) / ((gamma - 1.0) * p21 + (gamma + 1.0))
    r32 = ((gamma + 1.0) * p32 + (gamma - 1.0)) / ((gamma - 1.0) * p32 + (gamma + 1.0))
    r31, p31 = r21 * r32, p21 * p32
    return r31, p31, p31 / r31 ** gamma


def entropy_ratio(mach, gamma):
    """s2 / s1 detras de un choque, s = p / rho^gamma."""
    return pressure_ratio(mach, gamma) / density_ratio(mach, gamma) ** gamma


def track_front(x, t, p_rows, rho_rows, p1=1.0, x_max=0.5, tol=0.02, behind=6):
    """Sigue el frente de cabeza que avanza hacia +x en 0 < x < x_max.

    En cada instante: la punta es la celda mas avanzada con p - p1 > tol veces
    la sobrepresion maxima de ese instante en 0 < x < x_max; el estado de
    detras (p2, rho2) se toma `behind` celdas por detras de la punta; la
    posicion del frente es donde p cruza p1 + (p2 - p1) / 2, interpolada.
    Devuelve un diccionario de arrays (uno por instante): x_front, p2, rho2;
    NaN donde todavia no hay frente o ya ha llegado a x_max."""
    x, p_rows, rho_rows = np.asarray(x), np.asarray(p_rows), np.asarray(rho_rows)
    n_half = int(np.searchsorted(x, x_max))
    out = {k: np.full(len(t), np.nan) for k in ("x_front", "p2", "rho2")}
    for n in range(len(t)):
        over = p_rows[n, :n_half] - p1
        peak = over.max()
        if peak <= 0.0:
            continue
        above = np.nonzero(over > tol * peak)[0]
        if len(above) == 0:
            continue
        tip = above[-1]
        if tip >= n_half - 1 or tip < behind:
            continue
        post = tip - behind
        p2 = p_rows[n, post]
        level = 0.5 * (p2 - p1)
        seg = over[post:tip + 2]                       # decrece de p2 - p1 a ~0
        j = np.nonzero(seg >= level)[0]
        if len(j) == 0 or j[-1] + 1 >= len(seg):
            continue
        j = j[-1]
        frac = (seg[j] - level) / (seg[j] - seg[j + 1])
        out["x_front"][n] = x[post + j] + frac * (x[1] - x[0])
        out["p2"][n], out["rho2"][n] = p2, rho_rows[n, post]
    return out


def front_speed(t, front, x_from, x_to):
    """Velocidad del frente (ajuste lineal de x_front(t)) mientras esta entre
    x_from y x_to, instante en que la recta llega a x = 0.5 y medias de p2 y
    rho2 en ese tramo."""
    t = np.asarray(t)
    sel = (front["x_front"] >= x_from) & (front["x_front"] <= x_to)
    if sel.sum() < 3:
        return None
    speed, x0 = np.polyfit(t[sel], front["x_front"][sel], 1)
    return dict(speed=float(speed), t_arrival=float((0.5 - x0) / speed), n_points=int(sel.sum()),
                p2=float(np.mean(front["p2"][sel])), rho2=float(np.mean(front["rho2"][sel])),
                residual=float(np.abs(front["x_front"][sel] - (speed * t[sel] + x0)).max()))
