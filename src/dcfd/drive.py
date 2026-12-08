"""Ampliacion: pulso de calentamiento que comprime el centro del dominio.

Problema cuasi-1D sobre el solver 2D (nx x ny celdas, uniforme en y, contornos
periodicos, gamma = 5/3, gas inicial en reposo con rho = 1 y p = 1).

Fuente de calentamiento volumetrico (hace el papel del laser; NO es un modelo
de absorcion ni de ablacion):

    dE/dt = P(t) g(x)

- g(x): una gaussiana periodica centrada en x = 0 (equivalente a x = 1), de
  anchura `width`, normalizada EN LA MALLA: sum(g_i) * dx = 1. Por simetria,
  x = 0.5 actua como una pared.
- P(t): constante a trozos en K intervalos de duracion Dt_k = T_p / K entre
  t = 0 y T_p, y nula despues:  P_k = E_tot * softmax(theta)_k / Dt_k.
  Las incognitas son theta (K numeros). (Dt_k es la duracion del intervalo;
  dt es el paso del solver.)
- La fuente se suma despues de cada paso del solver, de forma conservativa:
  E_i += dt * P(t) * g_i.

Energia por unidad de longitud en y. La energia total del dominio es
sum(E) dx dy, y el dominio mide Ly = ny * dy en y. Todas las energias de este
modulo (E_tot y `energy_per_length`) van divididas por Ly:

    energia por unidad de longitud en y = sum(E) dx dy / Ly = sum(E) dx / ny.

Con sum(g) dx = 1, cada paso anade dt * P por unidad de longitud en y, y el
pulso completo anade E_tot. Ly no aparece en el resultado: el problema es
uniforme en y.

Objetivo: maximizar la densidad media en la ventana |x - 0.5| < `window` en el
tiempo final T. El paso de tiempo y el numero de pasos son fijos.
"""
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from .euler import cons_to_prim, prim_to_cons, sound_speed
from .solver import STEPS, cfl_number, split_steps

GAMMA_DRIVE = 5.0 / 3.0
STEP_MULTIPLE = 40   # N multiplo de 40: T_p y T caen en un numero entero de pasos
CFL_WARNING = 0.4


# ------------------------------------------------------------------- montaje
def heating_profile(nx, width=0.03):
    """g(x): gaussiana periodica centrada en x = 0, con sum(g) * dx = 1 en la
    malla de nx celdas de [0, 1]. Forma (nx,)."""
    dx = 1.0 / nx
    x = (np.arange(nx) + 0.5) * dx
    g = sum(np.exp(-0.5 * ((x - m) / width) ** 2) for m in range(-2, 4))
    g = 0.5 * (g + g[::-1])   # simetria especular exacta respecto a x = 0.5 (y a x = 0)
    return jnp.asarray(g / (g.sum() * dx))


def rest_state(nx, ny, gamma=GAMMA_DRIVE):
    """Gas en reposo, rho = 1 y p = 1. Forma (4, nx, ny)."""
    one, zero = jnp.ones((nx, ny)), jnp.zeros((nx, ny))
    return prim_to_cons(jnp.stack([one, zero, zero, one]), gamma)


def steps_for_cfl(nx, t_end=0.5, cfl=0.3, dy_factor=8.0, gamma=GAMMA_DRIVE):
    """Menor numero de pasos, multiplo de STEP_MULTIPLE, con el que el gas en
    reposo (rho = 1, p = 1) tiene numero CFL <= cfl. En reposo
    CFL = c0 dt (1 / dx + 1 / dy), con la definicion de solver.cfl_number."""
    dx = 1.0 / nx
    c0 = float(np.sqrt(gamma))
    dt_max = cfl / (c0 * (1.0 / dx + 1.0 / (dy_factor * dx)))
    return int(STEP_MULTIPLE * np.ceil(t_end / dt_max / STEP_MULTIPLE - 1e-12))


def make_problem(e_tot, nx=256, ny=4, nsteps=640, t_end=0.5, t_pulse=0.3, n_intervals=24,
                 dy_factor=8.0, width=0.03, window=0.02, gamma=GAMMA_DRIVE,
                 limiter="vanalbada", scheme="split"):
    """Diccionario con todo lo que define un caso. `nsteps` es el numero total
    de pasos; los pasos en [0, t_pulse] tienen que ser un numero entero y
    multiplo de `n_intervals`. dy = dy_factor * dx (el problema es uniforme en
    y: el termino de y del numero CFL solo resta margen)."""
    dx = 1.0 / nx
    dt = t_end / nsteps
    pulse_steps = nsteps * t_pulse / t_end
    if abs(pulse_steps - round(pulse_steps)) > 1e-9 or round(pulse_steps) % n_intervals:
        raise ValueError(f"los pasos en [0, T_p] ({pulse_steps}) no son un multiplo entero de "
                         f"{n_intervals}")
    pulse_steps = int(round(pulse_steps))
    x = (np.arange(nx) + 0.5) * dx
    mask = np.abs(x - 0.5) < window
    return dict(e_tot=float(e_tot), nx=nx, ny=ny, nsteps=nsteps, dt=dt, dx=dx, dy=dy_factor * dx,
                t_end=t_end, t_pulse=t_pulse, n_intervals=n_intervals,
                steps_per_interval=pulse_steps // n_intervals, pulse_steps=pulse_steps,
                x=x, g=heating_profile(nx, width), width=width, window=window,
                mask=jnp.asarray(mask / mask.sum()),   # pesos de la media en la ventana
                gamma=gamma, limiter=limiter, scheme=scheme, U0=rest_state(nx, ny, gamma))


def energy_fractions(theta):
    """Fraccion de E_tot que recibe cada intervalo: softmax(theta)."""
    return jax.nn.softmax(theta)


def power_steps_from_interval_power(problem, p_k):
    """P en cada paso del solver, forma (nsteps,), a partir de la potencia P_k
    de cada intervalo (K numeros): repetida en sus pasos, y 0 despues de T_p."""
    return jnp.concatenate([jnp.repeat(p_k, problem["steps_per_interval"]),
                            jnp.zeros(problem["nsteps"] - problem["pulse_steps"])])


def power_per_step(problem, theta, e_tot=None):
    """P en cada paso del solver, forma (nsteps,): P_k = E_tot softmax(theta)_k / Dt_k
    repetido en los pasos de su intervalo, y 0 despues de T_p."""
    e_tot = problem["e_tot"] if e_tot is None else e_tot
    p_k = e_tot * energy_fractions(theta) / (problem["steps_per_interval"] * problem["dt"])
    return power_steps_from_interval_power(problem, p_k)


def central_density_of_power(problem, p_k, checkpoint=True, n_inner=None):
    """rho_c(T) en funcion de la potencia P_k de cada intervalo, sin softmax ni
    restriccion de energia: sirve para las condiciones de optimo en el simplex
    (d rho_c / d P_k)."""
    pr = problem
    U = simulate_driven(pr["U0"], power_steps_from_interval_power(pr, p_k), pr["g"], pr["dt"],
                        pr["dx"], pr["dy"], pr["gamma"], pr["limiter"], pr["scheme"],
                        checkpoint=checkpoint, n_inner=n_inner)
    return window_density(U, pr["mask"])


def energy_per_length(U, dx):
    """Energia total por unidad de longitud en y: sum(E) dx dy / Ly."""
    return jnp.sum(U[3]) * dx / U.shape[2]


# ---------------------------------------------------------------- simulacion
def _source(g):
    """Fuente por unidad de potencia, forma (4, nx, 1): solo la energia."""
    zero = jnp.zeros_like(g)
    return jnp.stack([zero, zero, zero, g])[:, :, None]


def simulate_driven(U0, power, g, dt, dx, dy, gamma=GAMMA_DRIVE, limiter="vanalbada",
                    scheme="split", checkpoint=False, n_inner=None):
    """Avanza len(power) pasos de tamano dt; despues de cada paso suma la fuente
    E_i += dt * power[n] * g_i. Derivable respecto a `power` y a U0.

    Con checkpoint=True el bucle es un scan de dos niveles con el tramo
    interior en jax.checkpoint, como solver.simulate_checkpointed (mismo
    resultado, memoria del gradiente mucho menor); `n_inner` es el tamano del
    tramo (por defecto, el de solver.split_steps)."""
    step = STEPS[scheme]
    src = dt * _source(g)

    def body(U, p):
        U = step(U, dt, dx, dy, "periodic", "periodic", gamma, limiter)
        return U + p * src, None

    nsteps = power.shape[0]
    if not checkpoint:
        U, _ = lax.scan(body, U0, power)
        return U

    n_outer, n_inner, rest = split_steps(nsteps, n_inner)

    @jax.checkpoint
    def segment(U, p_segment):
        U, _ = lax.scan(body, U, p_segment)
        return U

    def outer(U, p_segment):
        return segment(U, p_segment), None

    U, _ = lax.scan(outer, U0, power[:n_outer * n_inner].reshape(n_outer, n_inner))
    if rest:
        U, _ = lax.scan(body, U, power[n_outer * n_inner:])
    return U


def window_density(U, mask):
    """Densidad media en la ventana central (media en y y media pesada en x)."""
    return jnp.sum(jnp.mean(U[0], axis=1) * mask)


def window_entropy(U, mask, gamma=GAMMA_DRIVE):
    """Media en la ventana central de p / rho^gamma."""
    W = cons_to_prim(U, gamma)
    return jnp.sum(jnp.mean(W[3] / W[0] ** gamma, axis=1) * mask)


def simulate_history(problem, theta, e_tot=None, rows=False):
    """Simulacion con diagnosticos en cada paso (despues de sumar la fuente).

    Devuelve (U_final, h) con h un diccionario de arrays de longitud nsteps:
    `rho_c` y `s_c` (densidad y p / rho^gamma medias en la ventana central),
    `cfl`, `rho_min`, `p_min` (en TODO el dominio), `p_max`, `u_plus_c`
    (maximo de |u| + c) y `energy`, `mass`, `momentum` (totales por unidad de
    longitud en y). Con rows=True, ademas `p_row`, `rho_row` y `u_row`, forma
    (nsteps, nx): los perfiles en x (fila j = 0) para los diagramas x-t."""
    pr = problem
    dt, dx, dy, gamma = pr["dt"], pr["dx"], pr["dy"], pr["gamma"]
    step = STEPS[pr["scheme"]]
    src = dt * _source(pr["g"])
    power = power_per_step(pr, theta, e_tot)

    def body(U, p):
        U = step(U, dt, dx, dy, "periodic", "periodic", gamma, pr["limiter"]) + p * src
        W = cons_to_prim(U, gamma)
        out = dict(rho_c=window_density(U, pr["mask"]), s_c=window_entropy(U, pr["mask"], gamma),
                   cfl=cfl_number(U, dt, dx, dy, gamma), rho_min=jnp.min(W[0]),
                   p_min=jnp.min(W[3]), p_max=jnp.max(W[3]),
                   u_plus_c=jnp.max(jnp.abs(W[1]) + sound_speed(W, gamma)),
                   energy=energy_per_length(U, dx), mass=jnp.sum(U[0]) * dx / U.shape[2],
                   momentum=jnp.sum(U[1]) * dx / U.shape[2])
        if rows:
            out.update(p_row=W[3][:, 0], rho_row=W[0][:, 0], u_row=W[1][:, 0])
        return U, out

    return lax.scan(body, pr["U0"], power)


def summary(h):
    """Resumen de los diagnosticos de una simulacion (o de un lote, con el eje
    de pasos al final de cada lote): valores finales de la ventana, CFL maximo
    y minimos de rho y p en todo el dominio y en todo el tiempo."""
    return dict(rho_c=h["rho_c"][..., -1], s_c=h["s_c"][..., -1],
                cfl_max=jnp.max(h["cfl"], axis=-1), rho_min=jnp.min(h["rho_min"], axis=-1),
                p_min=jnp.min(h["p_min"], axis=-1), p_max=jnp.max(h["p_max"], axis=-1),
                u_plus_c_max=jnp.max(h["u_plus_c"], axis=-1))


def check_physical(s, name=""):
    """Avisa (warnings.warn) si en algun caso del resumen `s` el CFL maximo pasa
    de CFL_WARNING, si rho o p dejan de ser positivas o si aparece un NaN.
    Devuelve True si todo esta bien."""
    cfl, rho, p = (np.atleast_1d(np.asarray(s[k])) for k in ("cfl_max", "rho_min", "p_min"))
    bad = []
    if not np.all(np.isfinite(cfl) & np.isfinite(rho) & np.isfinite(p)):
        bad.append("hay valores no finitos")
    if np.any(cfl > CFL_WARNING):
        bad.append(f"CFL maximo {np.nanmax(cfl):.3f} > {CFL_WARNING}")
    if np.any(rho <= 0.0) or np.any(p <= 0.0):
        bad.append(f"valores no fisicos: rho minima {np.nanmin(rho):.3e}, p minima {np.nanmin(p):.3e}")
    if bad:
        warnings.warn(f"AVISO {name}: " + "; ".join(bad))
    return not bad


# -------------------------------------------------------------------- perdida
def central_density(problem, theta, e_tot=None, checkpoint=True, n_inner=None):
    """Densidad media en la ventana central en el tiempo final."""
    pr = problem
    U = simulate_driven(pr["U0"], power_per_step(pr, theta, e_tot), pr["g"], pr["dt"], pr["dx"],
                        pr["dy"], pr["gamma"], pr["limiter"], pr["scheme"],
                        checkpoint=checkpoint, n_inner=n_inner)
    return window_density(U, pr["mask"])


def uniform_scale(problem, e_tot=None):
    """rho_c(T) - 1 del reparto uniforme (theta = 0): el denominador de la
    perdida. Se calcula UNA vez y se devuelve como numero de Python."""
    theta = jnp.zeros(problem["n_intervals"])
    return float(jax.jit(lambda t: central_density(problem, t, e_tot, checkpoint=False))(theta)) - 1.0


def make_loss(problem, scale, e_tot=None, checkpoint=True, n_inner=None):
    """Devuelve L(theta) = -(rho_c(T) - 1) / scale, sin compilar.

    `scale` es rho_c,uniforme(T) - 1 (`uniform_scale`): una CONSTANTE congelada,
    calculada una vez con el reparto uniforme y fuera del grafo del gradiente
    (un numero de Python, no depende de theta). Con ella L = -1 en el reparto
    uniforme. Con otro E_tot hay que calcular otra constante."""
    scale = float(scale)

    def loss(theta):
        return -(central_density(problem, theta, e_tot, checkpoint, n_inner) - 1.0) / scale

    return loss


# ------------------------------------------------------------ pulsos cuadrados
def square_pulses(n_intervals):
    """Todos los pares (inicio, duracion) de intervalos contiguos:
    K (K + 1) / 2 casos. Devuelve (starts, lengths, fractions), con
    fractions de forma (casos, K): energia repartida por igual en los
    intervalos [inicio, inicio + duracion)."""
    pairs = [(s, n) for s in range(n_intervals) for n in range(1, n_intervals - s + 1)]
    starts, lengths = np.array(pairs).T
    k = np.arange(n_intervals)
    inside = (k >= starts[:, None]) & (k < (starts + lengths)[:, None])
    return starts, lengths, inside / lengths[:, None]


def theta_from_fractions(fractions, floor=1e-300):
    """theta tal que softmax(theta) = fractions (las fracciones nulas quedan
    en log(floor), es decir, 0 a precision de maquina)."""
    return jnp.log(jnp.maximum(jnp.asarray(fractions), floor))


# ------------------------------------------------- cierre de la ampliacion (anadidos)
def interval_power(problem, fractions, e_tot=None):
    """Potencia de cada intervalo a partir de las fracciones de energia, sin
    softmax: P_k = E_tot f_k / Dt_k, con Dt_k = steps_per_interval * dt."""
    e_tot = problem["e_tot"] if e_tot is None else e_tot
    return e_tot * jnp.asarray(fractions) / (problem["steps_per_interval"] * problem["dt"])


def simulate_history_of_power(problem, power):
    """Como `simulate_history`, pero con la potencia de cada paso dada
    directamente (`power`, de cualquier longitud): sirve para pulsos dados por
    sus fracciones (sin softmax) y para seguir la simulacion sin fuente mas
    alla de T, alargando `power` con ceros. Mismos diagnosticos, sin perfiles."""
    pr = problem
    dt, dx, dy, gamma = pr["dt"], pr["dx"], pr["dy"], pr["gamma"]
    step = STEPS[pr["scheme"]]
    src = dt * _source(pr["g"])

    def body(U, p):
        U = step(U, dt, dx, dy, "periodic", "periodic", gamma, pr["limiter"]) + p * src
        W = cons_to_prim(U, gamma)
        out = dict(rho_c=window_density(U, pr["mask"]), s_c=window_entropy(U, pr["mask"], gamma),
                   cfl=cfl_number(U, dt, dx, dy, gamma), rho_min=jnp.min(W[0]),
                   p_min=jnp.min(W[3]), p_max=jnp.max(W[3]),
                   u_plus_c=jnp.max(jnp.abs(W[1]) + sound_speed(W, gamma)),
                   energy=energy_per_length(U, dx), mass=jnp.sum(U[0]) * dx / U.shape[2],
                   momentum=jnp.sum(U[1]) * dx / U.shape[2])
        return U, out

    return lax.scan(body, pr["U0"], power)


def ramp_fractions(problem, t0, t1, p):
    """Rampa lisa de 3 parametros: potencia proporcional a (t - t0)^p entre t0 y
    t1 y nula fuera. Devuelve las fracciones de energia de los K intervalos
    (NumPy): f_k proporcional a la integral de (t - t0)^p sobre la parte del
    intervalo k que cae en [t0, t1], normalizada a suma 1. Con p = 0 es un pulso
    cuadrado entre t0 y t1. Hace falta 0 <= t0 < t1 <= T_p y p > -1."""
    t0, t1, p = float(t0), float(t1), float(p)
    if not (0.0 <= t0 < t1 <= problem["t_pulse"] * (1.0 + 1e-12) and p > -1.0):
        raise ValueError(f"rampa no valida: t0 = {t0}, t1 = {t1}, p = {p}")
    edges = np.arange(problem["n_intervals"] + 1) * problem["steps_per_interval"] * problem["dt"]
    lo, hi = np.clip(edges[:-1], t0, t1), np.clip(edges[1:], t0, t1)
    w = ((hi - t0) ** (p + 1.0) - (lo - t0) ** (p + 1.0)) / (p + 1.0)
    return w / w.sum()


class _TimeLimit(Exception):
    """Corte por tiempo de `maximize_on_simplex`."""


def maximize_on_simplex(problem, fractions0, scale, maxiter=200, ftol=1e-10, time_limit=None,
                        value_and_grad_power=None, diagnostics=None):
    """Maximiza rho_c(T) sobre las fracciones f_k >= 0, sum(f_k) = 1, sin
    softmax, con SLSQP (scipy). Minimiza -(rho_c - 1) / scale (la perdida de
    `make_loss`), con el gradiente de jax (siempre con checkpointing).

    `value_and_grad_power`: funcion ya compilada P_k -> (rho_c, d rho_c / d P_k);
    si es None se compila aqui. `diagnostics`: funcion opcional f -> dict que se
    llama en cada evaluacion y se guarda con ella. `time_limit` (s): antes de
    cada evaluacion se mira el reloj y, si se ha pasado, se corta; es lo unico
    que depende del reloj.

    Devuelve un diccionario: `evaluations` (una fila por evaluacion: rho_c,
    loss, fractions, seconds y los diagnosticos), `iterations` (indice de la
    evaluacion hecha en el punto que scipy pasa al callback en cada iteracion;
    OJO: con scipy 1.18 ese punto es el de prueba con el que empieza la busqueda
    lineal, no el aceptado, asi que la historia fiable es la de evaluaciones),
    `fractions` (punto final: el de SLSQP o, si se corto, la mejor evaluacion
    admisible), `cut`, `status` y `message` de SLSQP."""
    import time

    from scipy.optimize import minimize

    pr, scale = problem, float(scale)
    K = pr["n_intervals"]
    to_power = pr["e_tot"] / (pr["steps_per_interval"] * pr["dt"])
    if value_and_grad_power is None:
        value_and_grad_power = jax.jit(jax.value_and_grad(lambda p_k: central_density_of_power(pr, p_k)))
    t_start = time.perf_counter()
    evals, iters = [], []

    def fun(f):
        if time_limit is not None and time.perf_counter() - t_start > time_limit:
            raise _TimeLimit
        rho_c, d = value_and_grad_power(jnp.asarray(to_power * f))
        rho_c, d = float(rho_c), np.asarray(d, dtype=np.float64)
        row = dict(rho_c=rho_c, loss=-(rho_c - 1.0) / scale, fractions=np.array(f, dtype=np.float64).tolist())
        if diagnostics is not None:
            row.update(diagnostics(np.array(f, dtype=np.float64)))
        row["seconds"] = time.perf_counter() - t_start
        evals.append(row)
        return row["loss"], -(to_power / scale) * d

    def callback(xk):   # la iteracion queda en la ultima evaluacion hecha en ese punto
        x = np.asarray(xk).tolist()
        iters.append(next((i for i in range(len(evals) - 1, -1, -1) if evals[i]["fractions"] == x), None))

    f0 = np.asarray(fractions0, dtype=np.float64)
    cut, res = False, None
    try:
        res = minimize(fun, f0, jac=True, method="SLSQP", bounds=[(0.0, 1.0)] * K,
                       constraints=[dict(type="eq", fun=lambda f: np.sum(f) - 1.0,
                                         jac=lambda f: np.ones(K))],
                       callback=callback, options=dict(maxiter=maxiter, ftol=ftol))
        x = np.asarray(res.x, dtype=np.float64)
    except _TimeLimit:
        cut = True
        ok = [e for e in evals if abs(sum(e["fractions"]) - 1.0) < 1e-9 and min(e["fractions"]) >= 0.0
              and np.isfinite(e["rho_c"])]
        x = np.asarray(max(ok, key=lambda e: e["rho_c"])["fractions"]) if ok else f0
    return dict(evaluations=evals, iterations=iters, fractions=x.tolist(), cut=cut,
                n_evaluations=len(evals), n_iterations=len(iters),
                status=None if res is None else int(res.status),
                message="cortado por tiempo" if res is None else str(res.message),
                seconds=time.perf_counter() - t_start, maxiter=maxiter, ftol=ftol, time_limit=time_limit)
