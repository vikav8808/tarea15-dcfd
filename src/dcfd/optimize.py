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

# partida nominal (valores elegidos por nosotros): verdadero (0.5, 0.55, 0.45, 0.10), partida (0.3, 0.45, 0.55, 0.14)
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

    return dict(loss=loss, final_state=final_state,
                initial_state=lambda theta: pulse_state(theta, n), theta_true=theta_true,
                theta_ref=theta_ref, n=n, d=d, dt=dt, nsteps=nsteps, norm=norm,
                limiter=limiter)


# ------------------------------------------------------------------ optimizar
def run_adam(loss, x0, lr, iters, record=lambda x: x):
    """Adam (Optax) dentro de lax.scan: funcion pura, compilable y apta para vmap.
    `lr` puede ser un numero (paso constante) o un schedule de Optax.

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


def gradient_table(loss, x, hs=10.0 ** np.arange(-2.0, -8.25, -0.5)):
    """Gradiente completo AD frente a diferencias finitas centradas.
    Devuelve (g_ad, filas (h, ||g_ad - g_df|| / ||g_ad||)). El requisito
    (< 1e-6) se mira en los h de gradcheck.H_REQUIREMENT, no en el mejor."""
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


def trajectory_max_cfl(problem, x):
    """Mayor numero CFL a lo largo de TODA la simulacion que parte de las
    incognitas x (estado inicial y los nsteps estados siguientes). El paso de
    tiempo es fijo y se calculo con el estado objetivo, asi que hay que
    comprobar que los estados que visita el optimizador no lo desbordan."""
    from .solver import STEPS

    dt, d = problem["dt"], problem["d"]
    U0 = problem["initial_state"](x)

    def body(U, _):
        U = STEPS[SCHEME](U, dt, d, d, "periodic", "periodic", 1.4, problem["limiter"])
        return U, cfl_number(U, dt, d, d)

    _, c = lax.scan(body, U0, None, length=problem["nsteps"])
    return jnp.maximum(cfl_number(U0, dt, d, d), jnp.max(c))


# ------------------------------------------------------------------ problema B
def smoothness_penalty(q):
    """Media de los cuadrados de las diferencias entre celdas vecinas
    (periodicas) de q. Vale 0 si q es uniforme."""
    dx = q - jnp.roll(q, 1, axis=0)
    dy = q - jnp.roll(q, 1, axis=1)
    return jnp.mean(dx * dx + dy * dy)


def make_problem_b(n=32, t_end=0.1, limiter="vanalbada", cfl=0.3,
                   checkpoint=False, smooth_weight=0.0):
    """Problema B (n*n incognitas): recuperar la densidad inicial completa a
    partir del estado final, con u, v y p iniciales conocidos.

    Incognita q con rho0 = exp(q) (positiva por construccion). Partida q = 0.
        L(q) = ||U(T; q) - U_obj||^2 / ||U(T; 0) - U_obj||^2
               + smooth_weight * smoothness_penalty(q)
    `misfit_loss` es solo el primer termino (lo que se informa como perdida).
    """
    from .euler import cons_to_prim, prim_to_cons

    U_true0, d = cases.smooth_state(n)
    rho_true, u, v, p = cons_to_prim(U_true0)
    dt, nsteps = time_grid(U_true0, t_end, d, d, cfl=cfl)
    kw = dict(limiter=limiter, scheme=SCHEME)
    sim = simulate_checkpointed if checkpoint else simulate
    target = simulate(U_true0, dt, nsteps, d, d, **kw)

    def initial_state(q):
        return prim_to_cons(jnp.stack([jnp.exp(q), u, v, p]))

    def final_state(q):
        return sim(initial_state(q), dt, nsteps, d, d, **kw)

    def misfit(q):
        return jnp.sum((final_state(q) - target) ** 2)

    q_start = jnp.zeros((n, n))
    norm = float(misfit(q_start))

    def misfit_loss(q):
        return misfit(q) / norm

    def loss(q):
        return misfit_loss(q) + smooth_weight * smoothness_penalty(q)

    def density_error(q):
        """(error L2 relativo, error maximo) de la densidad inicial."""
        e = jnp.exp(q) - rho_true
        return jnp.sqrt(jnp.sum(e * e) / jnp.sum(rho_true * rho_true)), jnp.max(jnp.abs(e))

    return dict(loss=loss, misfit_loss=misfit_loss, final_state=final_state,
                initial_state=initial_state, density_error=density_error, rho_true=rho_true, q_start=q_start,
                n=n, d=d, dt=dt, nsteps=nsteps, norm=norm, limiter=limiter,
                smooth_weight=smooth_weight)


def solve_b(problem, lr=0.01, iters=1000, schedule="cosine"):
    """Adam sobre el campo q. Registra en cada iteracion el desajuste del
    estado final y el error de la densidad inicial (dos cosas distintas).

    schedule = "cosine": el paso decrece de `lr` a 0 a lo largo de `iters`
    iteraciones (optax.cosine_decay_schedule). Con paso constante
    (schedule = "constant") la perdida da saltos cerca del minimo.
    """
    if schedule == "cosine":
        step = optax.cosine_decay_schedule(lr, iters)
    elif schedule == "constant":
        step = lr
    else:
        raise ValueError(f"schedule desconocido: {schedule}")
    record = lambda q: (problem["misfit_loss"](q),) + problem["density_error"](q)
    run = jax.jit(lambda q: run_adam(problem["loss"], q, step, iters, record=record))
    q, losses, (misfit, err_l2, err_max) = run(problem["q_start"])
    return dict(q=np.asarray(q), rho=np.exp(np.asarray(q)), loss=np.asarray(losses),
                misfit=np.asarray(misfit), err_l2=np.asarray(err_l2),
                err_max=np.asarray(err_max))


def solve_b_lbfgs(problem, iters=1000, memory=10):
    """Problema B con L-BFGS (optax.lbfgs, busqueda lineal de zoom) en vez de
    Adam, desde la misma partida. Mismo registro que solve_b, mas
    `linesearch_steps`: evaluaciones de perdida + gradiente de cada iteracion
    (cada paso de la busqueda lineal es una; Adam hace exactamente una por
    iteracion). Sirve para separar que parte del error que deja Adam es del
    optimizador y que parte del mal condicionamiento."""
    import optax.tree_utils as otu

    loss = problem["loss"]
    opt = optax.lbfgs(memory_size=memory)
    value_and_grad = optax.value_and_grad_from_state(loss)
    record = lambda q: (problem["misfit_loss"](q),) + problem["density_error"](q)

    def body(carry, _):
        q, state = carry
        value, grad = value_and_grad(q, state=state)
        updates, state = opt.update(grad, state, q, value=value, grad=grad, value_fn=loss)
        return (optax.apply_updates(q, updates), state), (record(q), otu.tree_get(
            state, "num_linesearch_steps"))

    def run(q0):
        (q, _), (rec, ls) = lax.scan(body, (q0, opt.init(q0)), None, length=iters)
        rec = jax.tree.map(lambda a, b: jnp.concatenate([a, b[None]]), rec, record(q))
        return q, rec, ls

    q, (misfit, err_l2, err_max), ls = jax.jit(run)(problem["q_start"])
    return dict(q=np.asarray(q), rho=np.exp(np.asarray(q)), misfit=np.asarray(misfit),
                err_l2=np.asarray(err_l2), err_max=np.asarray(err_max),
                linesearch_steps=np.asarray(ls))


def error_spectrum(err):
    """Reparte la energia de un campo de error (n x n) por numero de onda
    radial |k| (en ciclos por dominio). Devuelve (k, energia[k]), con
    sum(energia) = sum(err^2) (Parseval)."""
    n = err.shape[0]
    E = np.abs(np.fft.fft2(err)) ** 2 / (n * n)
    f = np.fft.fftfreq(n, d=1.0 / n)
    k = np.rint(np.hypot(*np.meshgrid(f, f, indexing="ij"))).astype(int)
    return np.arange(k.max() + 1), np.bincount(k.ravel(), weights=E.ravel())



def mode_field(n, kx, ky):
    """Modo de Fourier real (n x n) de amplitud 1 con kx, ky ciclos por dominio,
    evaluado en los INDICES de celda. kx = n/2 es el diente de sierra (-1)^i y
    kx = ky = n/2 el tablero de ajedrez (-1)^(i+j)."""
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    return np.cos(2.0 * np.pi * (kx * i + ky * j) / n)


def mode_sensitivity(problem, modes, amp=1e-3):
    """Cuanto "ve" la perdida un error de la densidad inicial en cada modo:
    desajuste normalizado del estado final dividido por la energia del error,
        L(q_verdadero + dq) / sum((rho - rho_verdadera)^2).
    Cuanto menor, peor determinado queda ese modo por el estado final."""
    f = jax.jit(problem["misfit_loss"])
    rho_true = np.asarray(problem["rho_true"])
    out = []
    for kx, ky in modes:
        rho = rho_true + amp * mode_field(problem["n"], kx, ky)
        out.append(float(f(jnp.log(jnp.asarray(rho)))) / float(np.sum((rho - rho_true) ** 2)))
    return out



# Umbral de "direccion poco visible", relativo al autovalor maximo del hessiano
# (asi no depende de la normalizacion de la perdida ni de la malla). El
# principal, 1e-3, se fijo antes de ver el resultado; se informa siempre de los
# tres valores de LOW_EIG_REL_TABLE.
LOW_EIG_REL = 1e-3
LOW_EIG_REL_TABLE = (1e-2, 1e-3, 1e-4)


def hessian_spectrum(problem):
    """Autovalores y autovectores (eigh: de menor a mayor) del hessiano de la
    perdida sin regularizar en la solucion verdadera q_v.

    Con r(q) = U(T; q) - U_obj y L = r.r / norma:
        grad L = 2 J^T r / norma
        hess L = 2 J^T J / norma + (2 / norma) sum_i r_i hess(r_i)
    con J = d U(T) / d q (jacobiano completo, modo directo). En q_v el residuo
    es 0 y el segundo termino desaparece, asi que H = 2 J^T J / norma es el
    hessiano exacto (no solo la aproximacion de Gauss-Newton). Cerca de q_v
        L(q) ~ (1/2) (q - q_v)^T H (q - q_v):
    un autovalor pequeno es una direccion de la densidad inicial que el estado
    final casi no distingue. Lejos de q_v, r != 0 y 2 J^T J / norma ya no es
    el hessiano. Solo para mallas pequenas (J tiene 4 n^2 x n^2 elementos)."""
    n = problem["n"]
    q_true = jnp.log(problem["rho_true"])
    J = np.asarray(jax.jit(jax.jacfwd(problem["final_state"]))(q_true)).reshape(4 * n * n, n * n)
    return np.linalg.eigh(2.0 * (J.T @ J) / problem["norm"])


def low_eigenvalue_table(w, V, dq, rels=LOW_EIG_REL_TABLE):
    """Para cada umbral relativo: cuantos autovalores quedan por debajo de
    rel * lambda_max y que fraccion de |dq|^2 esta en sus autovectores."""
    c2 = (V.T @ np.asarray(dq).ravel()) ** 2
    return [dict(rel=float(rel), n_below=int((w < rel * w[-1]).sum()),
                 error_fraction=float(c2[w < rel * w[-1]].sum() / c2.sum()))
            for rel in rels]


def quadratic_model(w, V, dq):
    """Prediccion del modelo cuadratico, (1/2) dq^T H dq, con H = V diag(w) V^T."""
    c = V.T @ np.asarray(dq).ravel()
    return 0.5 * float(np.sum(w * c * c))


# ----------------------------------------------------------------------- coste
def time_gradient(loss, x, repeats=5):
    """Tiempo de UNA evaluacion de jax.grad ya compilada (mediana de
    `repeats`, tras una llamada de calentamiento que no se cuenta)."""
    import time

    g = jax.jit(jax.grad(loss))
    jax.block_until_ready(g(x))
    runs = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        jax.block_until_ready(g(x))
        runs.append(time.perf_counter() - t0)
    return float(np.median(runs)), runs
