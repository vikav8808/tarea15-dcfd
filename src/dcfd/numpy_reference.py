"""Version gemela del solver en NumPy puro (sin JAX).

Sirve para la validacion de la Tarea 9: "JAX and NumPy results identical to
round-off". Esta escrita aparte, con bucle de Python en el tiempo y np.roll /
np.pad para los contornos, para que sea una comprobacion independiente.
"""
import numpy as np

GAMMA = 1.4


def _prim(U, g):
    rho = U[0]
    u, v = U[1] / rho, U[2] / rho
    return rho, u, v, (g - 1.0) * (U[3] - 0.5 * rho * (u * u + v * v))


def _cons(rho, u, v, p, g):
    return np.array([rho, rho * u, rho * v, p / (g - 1.0) + 0.5 * rho * (u * u + v * v)])


def _flux(rho, u, v, p, g):
    E = p / (g - 1.0) + 0.5 * rho * (u * u + v * v)
    return np.array([rho * u, rho * u * u + p, rho * u * v, u * (E + p)])


def _limiter(name, a, b):
    if name == "minmod":
        return 0.5 * (np.sign(a) + np.sign(b)) * np.minimum(np.abs(a), np.abs(b))
    if name == "vanleer":
        out = np.zeros_like(a)
        m = a * b > 0.0
        out[m] = 2.0 * a[m] * b[m] / (a[m] + b[m])
        return out
    if name == "vanalbada":
        eps = 1e-8
        return ((b * b + eps) * a + (a * a + eps) * b) / (a * a + b * b + 2.0 * eps)
    raise ValueError(name)


def _hllc(WL, WR, g):
    rl, ul, vl, pl = WL
    rr, ur, vr, pr = WR
    cl, cr = np.sqrt(g * pl / rl), np.sqrt(g * pr / rr)
    SL, SR = np.minimum(ul - cl, ur - cr), np.maximum(ul + cl, ur + cr)
    ql, qr = rl * (SL - ul), rr * (SR - ur)
    Ss = (pr - pl + ul * ql - ur * qr) / (ql - qr)
    F = np.empty((4,) + rl.shape)
    for (r, u, v, p), S, q, mask in (
        (WL, SL, ql, Ss >= 0.0),
        (WR, SR, qr, Ss < 0.0),
    ):
        U = _cons(r, u, v, p, g)
        Fk = _flux(r, u, v, p, g)
        f = q / (S - Ss)
        Us = np.array([f, f * Ss, f * v, f * (U[3] / r + (Ss - u) * (Ss + p / q))])
        Fs = Fk + S * (Us - U)
        F[:, mask] = Fs[:, mask]
    FL, FR = _flux(*WL, g), _flux(*WR, g)
    F[:, SL >= 0.0] = FL[:, SL >= 0.0]
    F[:, SR <= 0.0] = FR[:, SR <= 0.0]
    return F


def _rhs_x(U, dx, bc, g, limiter):
    W = np.array(_prim(U, g))
    mode = "wrap" if bc == "periodic" else "edge"
    W = np.pad(W, ((0, 0), (2, 2), (0, 0)), mode=mode)  # 2 celdas fantasma en x
    s = _limiter(limiter, W[:, 1:-1] - W[:, :-2], W[:, 2:] - W[:, 1:-1])
    Wc = W[:, 1:-1]
    F = _hllc((Wc + 0.5 * s)[:, :-1], (Wc - 0.5 * s)[:, 1:], g)
    return -(F[:, 1:] - F[:, :-1]) / dx


def _swap(U):
    return np.swapaxes(U[[0, 2, 1, 3]], 1, 2)


def _rhs_y(U, dy, bc, g, limiter):
    return _swap(_rhs_x(_swap(U), dy, bc, g, limiter))


def _rk2(U, dt, L):
    U1 = U + dt * L(U)
    return 0.5 * (U + U1 + dt * L(U1))


def simulate(U0, dt, nsteps, dx, dy, bc_x="periodic", bc_y="periodic",
             gamma=GAMMA, limiter="vanleer", scheme="unsplit"):
    U = np.array(U0, dtype=np.float64)
    Lx = lambda V: _rhs_x(V, dx, bc_x, gamma, limiter)
    Ly = lambda V: _rhs_y(V, dy, bc_y, gamma, limiter)
    for _ in range(nsteps):
        if scheme == "unsplit":
            U = _rk2(U, dt, lambda V: Lx(V) + Ly(V))
        else:  # Strang
            U = _rk2(U, 0.5 * dt, Lx)
            U = _rk2(U, dt, Ly)
            U = _rk2(U, 0.5 * dt, Lx)
    return U
