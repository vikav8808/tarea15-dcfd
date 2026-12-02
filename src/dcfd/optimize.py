"""Paso 4: optimizacion con Optax a traves del solver.

Siempre scheme="split" (Strang). El limitador por defecto es "vanalbada"
(suave); "vanleer" solo se usa en la comparacion del problema A.

Problema A (4 incognitas): recuperar (amplitud, x0, y0, anchura) de un pulso
periodico de presion a partir del estado final U(T).
    theta = (amp / 0.5, x0 / 0.5, y0 / 0.5, log(anchura / 0.1))
Todas las componentes son de orden 1. Se optimiza log(anchura) porque el pulso
depende de anchura^2: asi la anchura es siempre positiva y no hay dos valores
de la incognita que den el mismo pulso.

Perdida normalizada (vale 1 en el punto de referencia `theta_ref`):
    L(theta) = ||U(T; theta) - U_obj||^2 / ||U(T; theta_ref) - U_obj||^2

El paso de tiempo y el numero de pasos se fijan UNA vez a partir del estado
objetivo (no de las incognitas): time_grid no es derivable ni vectorizable.
"""
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import lax

from . import cases
from .solver import cfl_number, simulate, simulate_checkpointed, time_grid

SCHEME = "split"
AMP_SCALE, POS_SCALE, WIDTH_SCALE = 0.5, 0.5, 0.1

# enunciado: verdadero (0.5, 0.55, 0.45, 0.10), partida (0.3, 0.45, 0.55, 0.14)
PHYS_TRUE = (0.5, 0.55, 0.45, 0.10)
PHYS_START = (0.3, 0.45, 0.55, 0.14)
# caja de muestreo de las partidas multiples: (minimo, maximo) fisicos
BOX = ((0.2, 0.8), (0.3, 0.7), (0.3, 0.7), (0.06, 0.16))
TOL_CONVERGED = 0.01  # criterio: |theta - theta_verdadero| < 1 % en cada componente


def to_theta(phys):
    """(amp, x0, y0, anchura) -> incognitas escaladas."""
    amp, x0, y0, w = phys
    return jnp.stack([jnp.asarray(amp) / AMP_SCALE, jnp.asarray(x0) / POS_SCALE,
                      jnp.asarray(y0) / POS_SCALE, jnp.log(jnp.asarray(w) / WIDTH_SCALE)])


def to_phys(theta):
    """Incognitas escaladas -> (amp, x0, y0, anchura)."""
    return jnp.stack([AMP_SCALE * theta[..., 0], POS_SCALE * theta[..., 1],
                      POS_SCALE * theta[..., 2], WIDTH_SCALE * jnp.exp(theta[..., 3])], axis=-1)


def pulse_state(theta, n):
    amp, x0, y0, w = to_phys(theta)
    return cases.periodic_pulse(n, amp=amp, width=w, x0=x0, y0=y0)[0]


def make_problem_a(n=32, t_end=0.2, phys_true=PHYS_TRUE, phys_ref=PHYS_START,
                   limiter="vanalbada", cfl=0.3, checkpoint=False, grid=None):
    """Devuelve un dict con la perdida L(theta) (sin compilar) y sus datos.

    grid = (dt, nsteps) fuerza la malla temporal (para la medida de coste).
    La perdida se normaliza con el desajuste en `phys_ref`.
    """
    d = 1.0 / n
    theta_true, theta_ref = to_theta(phys_true), to_theta(phys_ref)
    U_true0 = pulse_state(theta_true, n)
    dt, nsteps = time_grid(U_true0, t_end, d, d, cfl=cfl) if grid is None else grid
    kw = dict(limiter=limiter, scheme=SCHEME)
    sim = simulate_checkpointed if checkpoint else simulate
    target = simulate(U_true0, dt, nsteps, d, d, **kw)

    def final_state(theta):
        return sim(pulse_state(theta, n), dt, nsteps, d, d, **kw)

    def misfit(theta):
        return jnp.sum((final_state(theta) - target) ** 2)

    norm = float(misfit(theta_ref))

    def loss(theta):
        return misfit(theta) / norm

    return dict(loss=loss, final_state=final_state, theta_true=theta_true,
                theta_ref=theta_ref, n=n, d=d, dt=dt, nsteps=nsteps, norm=norm,
                limiter=limiter)


# ------------------------------------------------------------------ optimizar
def run_adam(loss, x0, lr, iters, record=lambda x: x):
    """Adam (Optax) dentro de lax.scan: funcion pura, compilable y apta para vmap.

    Devuelve (x_final, perdidas, registro). perdidas[k] y registro[k] son los
    valores ANTES de la iteracion k (k = 0 es la partida); el ultimo elemento,
    de indice `iters`, es el punto final.
    """
    opt = optax.adam(lr)
    value_and_grad = jax.value_and_grad(loss)

    def body(carry, _):
        x, state = carry
        value, g = value_and_grad(x)
        updates, state = opt.update(g, state, x)
        return (optax.apply_updates(x, updates), state), (value, record(x))

    (x, _), (values, rec) = lax.scan(body, (x0, opt.init(x0)), None, length=iters)
    values = jnp.concatenate([values, loss(x)[None]])
    rec = jax.tree.map(lambda a, b: jnp.concatenate([a, b[None]]), rec, record(x))
    return x, values, rec


def gradient_table(loss, x, hs=10.0 ** np.arange(-2.0, -8.5, -1.0)):
    """Gradiente completo AD frente a diferencias finitas centradas.
    Devuelve (g_ad, filas (h, ||g_ad - g_df|| / ||g_ad||))."""
    from .gradcheck import fd_gradient

    f = jax.jit(loss)
    g = np.asarray(jax.jit(jax.grad(loss))(x))
    rows = [(float(h), float(np.linalg.norm(g - fd_gradient(f, x, float(h))) / np.linalg.norm(g)))
            for h in hs]
    return g, np.array(rows)


def sample_starts(seeds, box=BOX):
    """Una partida por semilla, uniforme en la caja fisica `box`."""
    lo = jnp.asarray([b[0] for b in box])
    hi = jnp.asarray([b[1] for b in box])
    phys = jnp.stack([lo + (hi - lo) * jax.random.uniform(jax.random.PRNGKey(int(s)), (4,))
                      for s in seeds])
    return jax.vmap(to_theta)(phys)


def solve_a(problem, theta0, lr=0.02, iters=400):
    """Una optimizacion del problema A. Historial como arrays de NumPy."""
    run = jax.jit(lambda t: run_adam(problem["loss"], t, lr, iters))
    theta, losses, thetas = run(theta0)
    return dict(theta=np.asarray(theta), loss=np.asarray(losses), theta_hist=np.asarray(thetas))


def solve_a_multistart(problem, theta0_batch, lr=0.02, iters=400):
    """Las mismas optimizaciones en paralelo con jax.vmap sobre la partida."""
    run = jax.jit(jax.vmap(lambda t: run_adam(problem["loss"], t, lr, iters)))
    theta, losses, thetas = run(theta0_batch)
    return dict(theta=np.asarray(theta), loss=np.asarray(losses), theta_hist=np.asarray(thetas))


def converged(theta, theta_true, tol=TOL_CONVERGED):
    """True si TODAS las componentes escaladas estan a menos de `tol`."""
    return np.all(np.abs(np.asarray(theta) - np.asarray(theta_true)) < tol, axis=-1)


def final_cfl(problem, theta):
    U = problem["final_state"](theta)
    return float(cfl_number(U, problem["dt"], problem["d"], problem["d"]))
