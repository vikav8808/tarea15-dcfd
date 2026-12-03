"""Paso 4: optimizacion a traves del solver. Tests rapidos en malla 16 x 16."""
import jax.numpy as jnp
import numpy as np

import dcfd  # noqa: F401
from dcfd import cases
from dcfd import optimize as opt

N = 16
# En 16 x 16 la celda mide 0.0625: una anchura de 0.20 son 3.2 celdas (resuelta).
PHYS_TRUE_16 = (0.5, 0.55, 0.45, 0.20)
PHYS_START_16 = (0.3, 0.45, 0.55, 0.28)


# ------------------------------------------------------------ pulso periodico
def test_periodic_pulse_is_periodic():
    """Desplazar el centro un periodo no cambia nada, y desplazarlo k celdas
    equivale a rotar el campo k celdas (invariancia por traslacion en el toro,
    que solo se cumple si no hay salto en el borde)."""
    n, kw = 32, dict(amp=0.5, width=0.16)
    d = 1.0 / n
    a = np.asarray(cases.periodic_pulse(n, x0=0.3, y0=0.7, **kw)[0])
    b = np.asarray(cases.periodic_pulse(n, x0=1.3, y0=-0.3, **kw)[0])
    np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-13)
    c = np.asarray(cases.periodic_pulse(n, x0=0.3 + 20 * d, y0=0.7 + 13 * d, **kw)[0])
    np.testing.assert_allclose(c, np.roll(a, (20, 13), axis=(1, 2)), rtol=1e-12, atol=1e-12)


def test_periodic_pulse_has_no_jump_at_the_boundary():
    """Caso que motivo el cambio: centro 0.3 y anchura 0.16. El salto de
    presion a traves del borde periodico no supera al mayor salto entre celdas
    vecinas del interior; con pressure_pulse (gaussiana truncada) si lo supera."""
    n, kw = 32, dict(amp=0.5, width=0.16, x0=0.3, y0=0.3)

    def jumps(U):
        E = np.asarray(U[3])  # gas en reposo: E = p / (gamma - 1)
        return np.abs(E[0] - E[-1]).max(), np.abs(np.diff(E, axis=0)).max()

    edge, inner = jumps(cases.periodic_pulse(n, **kw)[0])
    assert edge <= inner
    edge_old, inner_old = jumps(cases.pressure_pulse(n, **kw)[0])
    assert edge_old > inner_old


def test_periodic_pulse_tends_to_gaussian_and_is_even_in_width():
    n = 64
    a = np.asarray(cases.periodic_pulse(n, width=0.03)[0])
    g = np.asarray(cases.pressure_pulse(n, width=0.03)[0])
    assert np.abs(a - g).max() < 5e-3
    m = np.asarray(cases.periodic_pulse(n, width=-0.03)[0])
    np.testing.assert_array_equal(a, m)


def test_theta_roundtrip():
    theta = opt.to_theta(opt.PHYS_TRUE)
    np.testing.assert_allclose(opt.to_phys(theta), opt.PHYS_TRUE, rtol=1e-14)
    assert np.all(np.abs(np.asarray(theta)) < 2.0)  # incognitas de orden 1


# ------------------------------------------------------------------ problema A
def _problem_a(**kw):
    return opt.make_problem_a(n=N, phys_true=PHYS_TRUE_16, phys_ref=PHYS_START_16, **kw)


def test_a_loss_is_one_at_start_and_zero_at_truth():
    P = _problem_a()
    assert abs(float(P["loss"](P["theta_ref"])) - 1.0) < 1e-12
    assert float(P["loss"](P["theta_true"])) < 1e-25


def test_a_gradient_matches_finite_differences():
    """Verificacion previa a optimizar: gradiente completo (4 componentes)
    frente a diferencias finitas centradas, error relativo < 1e-6 en los tres
    h del requisito (1e-6, 3.16e-7, 1e-7), no en el mejor."""
    from dcfd.gradcheck import H_REQUIREMENT

    P = _problem_a()
    g, table = opt.gradient_table(P["loss"], P["theta_ref"], hs=H_REQUIREMENT)
    assert table[:, 1].max() < 1e-6, f"g={g}\n{table}"


def test_a_recovers_parameters():
    """Adam recupera los 4 parametros al 1 % y la perdida baja."""
    P = _problem_a()
    r = opt.solve_a(P, P["theta_ref"], lr=0.02, iters=400)
    assert r["loss"][-1] < 1e-6 * r["loss"][0]
    err = np.abs(r["theta"] - np.asarray(P["theta_true"]))
    print(f"A 16x16: perdida final {r['loss'][-1]:.2e}, error escalado maximo {err.max():.2e}")
    assert opt.converged(r["theta"], P["theta_true"]), f"error escalado: {err}"
    assert opt.final_cfl(P, jnp.asarray(r["theta"])) < 1.0


def test_a_multistart_vmap_matches_single_run():
    """vmap sobre la partida = ejecutar cada optimizacion por separado."""
    P = _problem_a()
    starts = opt.sample_starts([0, 1], box=((0.3, 0.7), (0.4, 0.7), (0.3, 0.6), (0.15, 0.30)))
    batch = opt.solve_a_multistart(P, starts, iters=30)
    single = opt.solve_a(P, starts[1], iters=30)
    assert batch["loss"].shape == (2, 31) and batch["theta_hist"].shape == (2, 31, 4)
    np.testing.assert_allclose(batch["loss"][1], single["loss"], rtol=1e-8)
    np.testing.assert_allclose(batch["theta"][1], single["theta"], rtol=1e-8)


# ------------------------------------------------------------------ problema B
def test_b_setup():
    P = opt.make_problem_b(n=N)
    assert abs(float(P["loss"](P["q_start"])) - 1.0) < 1e-12
    assert float(P["loss"](jnp.log(P["rho_true"]))) < 1e-25
    assert float(opt.smoothness_penalty(P["q_start"])) == 0.0
    assert float(opt.smoothness_penalty(jnp.log(P["rho_true"]))) > 0.0


def test_b_gradient_matches_finite_differences():
    """Derivada direccional de L(q) (256 incognitas) frente a diferencias
    finitas centradas, en un punto generico (no la partida uniforme), en TODOS
    los h de H_INTERVAL (1e-5 ... 1e-7): < 1e-6 a lo largo del gradiente y
    < 1e-5 en una direccion aleatoria. La aleatoria solo ve el 0.6 % del
    gradiente (derivada 8.5e-3 frente a norma 1.32), asi que el redondeo de
    las diferencias finitas pesa ~150 veces mas: en h = 1e-7 da 1.0e-6."""
    import jax
    from dcfd.gradcheck import H_INTERVAL

    P = opt.make_problem_b(n=N)
    rng = np.random.default_rng(0)
    q = jnp.asarray(0.05 * rng.standard_normal((N, N)))
    v = jnp.asarray(rng.standard_normal((N, N)) / N)
    f = jax.jit(P["loss"])
    g = jax.grad(P["loss"])(q)

    def errors(w):
        ad = float(jnp.vdot(g, w))
        return [abs(float(f(q + h * w) - f(q - h * w)) / (2 * h) - ad) / abs(ad)
                for h in H_INTERVAL]

    along, rand = errors(g / jnp.linalg.norm(g)), errors(v)
    assert max(along) < 1e-6, along
    assert max(rand) < 1e-5, rand


def test_b_loss_and_density_error_decrease():
    """La perdida baja y la densidad recuperada se acerca a la verdadera.
    La densidad es positiva por construccion (exp)."""
    P = opt.make_problem_b(n=N)
    r = opt.solve_b(P, lr=0.01, iters=200)
    print(f"B 16x16: desajuste {r['misfit'][0]:.2e} -> {r['misfit'][-1]:.2e}, "
          f"error L2 densidad {r['err_l2'][0]:.2e} -> {r['err_l2'][-1]:.2e}")
    assert r["misfit"][-1] < 1e-2 * r["misfit"][0]
    assert r["err_l2"][-1] < 0.5 * r["err_l2"][0]
    assert np.all(r["rho"] > 0.0)
    assert r["loss"].shape == (201,) and r["err_max"].shape == (201,)


def test_error_spectrum_is_parseval():
    rng = np.random.default_rng(1)
    e = rng.standard_normal((16, 16))
    k, E = opt.error_spectrum(e)
    np.testing.assert_allclose(E.sum(), np.sum(e * e), rtol=1e-12)
    k, E = opt.error_spectrum(opt.mode_field(16, 3, 0))
    assert np.argmax(E) == 3 and E[3] > 0.999 * E.sum()


def test_time_gradient_excludes_compilation():
    P = opt.make_problem_b(n=8, t_end=0.02)
    t, runs = opt.time_gradient(P["loss"], P["q_start"], repeats=3)
    assert len(runs) == 3 and 0.0 < t < 1.0  # compilar tarda varios segundos


# ------------------------------------------------------------------- hessiano
def test_hessian_spectrum_matches_jax_hessian():
    """En la solucion, hessian_spectrum (2 J^T J / norma) es el hessiano de la
    perdida: se compara con jax.hessian en una malla 8 x 8 (64 incognitas)."""
    import jax

    P = opt.make_problem_b(n=8)
    q_true = jnp.log(P["rho_true"])
    H = np.asarray(jax.hessian(P["misfit_loss"])(q_true)).reshape(64, 64)
    w, V = opt.hessian_spectrum(P)
    H_gn = (V * w) @ V.T
    scale = np.abs(H).max()
    np.testing.assert_allclose(H_gn, H, rtol=0, atol=1e-9 * scale)
    np.testing.assert_allclose(w, np.linalg.eigvalsh(H), rtol=1e-7, atol=1e-10 * w[-1])


def test_quadratic_model_is_half_dq_H_dq():
    """L(q_v + dq) -> (1/2) dq^T H dq cuando dq -> 0 (y no dq^T H dq): el
    cociente tiende a 1 y su distancia a 1 decrece con la amplitud."""
    P = opt.make_problem_b(n=8)
    q_true = jnp.log(P["rho_true"])
    w, V = opt.hessian_spectrum(P)
    dq = np.asarray(jax_normal((8, 8), 3))
    ratios = []
    for s in (1e-3, 1e-4):
        L = float(P["misfit_loss"](q_true + s * dq))
        ratios.append(L / opt.quadratic_model(w, V, s * dq))
    assert abs(ratios[0] - 1.0) < 1e-2
    assert abs(ratios[1] - 1.0) < 1e-3


def jax_normal(shape, seed):
    import jax

    return jax.random.normal(jax.random.PRNGKey(seed), shape)


def test_low_eigenvalue_table_counts_and_fractions():
    """Caso de juguete con espectro conocido: autovalores 1, 1e-2.5, 1e-3.5 y
    1e-5 y un error con componentes (1, 1, 1, 1) en los autovectores."""
    w = np.array([1e-5, 10 ** -3.5, 10 ** -2.5, 1.0])
    V = np.eye(4)
    rows = opt.low_eigenvalue_table(w, V, np.ones(4))
    assert [r["rel"] for r in rows] == [1e-2, 1e-3, 1e-4]
    assert [r["n_below"] for r in rows] == [3, 2, 1]
    np.testing.assert_allclose([r["error_fraction"] for r in rows], [0.75, 0.5, 0.25])


def test_trajectory_max_cfl_bounds_initial_and_final_states():
    """El CFL maximo de la trayectoria no es menor que el del estado inicial
    ni que el del final, y queda por debajo de 1 en el objetivo y en la partida."""
    from dcfd.solver import cfl_number

    P = _problem_a()
    for theta in (P["theta_true"], P["theta_ref"]):
        c = float(opt.trajectory_max_cfl(P, theta))
        c0 = float(cfl_number(P["initial_state"](theta), P["dt"], P["d"], P["d"]))
        assert c >= c0 and c >= opt.final_cfl(P, theta) - 1e-15 and c < 1.0


def test_b_lbfgs_recovers_the_field():
    """Con L-BFGS, 16 x 16 y 200 iteraciones, el campo se recupera (error L2
    relativo < 1e-6; medido 1.2e-9) y la perdida no sube en ninguna iteracion.
    Con Adam y las mismas iteraciones el error se queda en ~1e-3: el limite de
    aquel resultado era el optimizador, no solo el mal condicionamiento."""
    P = opt.make_problem_b(n=N)
    r = opt.solve_b_lbfgs(P, iters=200)
    assert np.isfinite(r["misfit"]).all()
    assert r["err_l2"][-1] < 1e-6, r["err_l2"][-1]
    assert (r["misfit"][1:] <= r["misfit"][:-1] * (1 + 1e-12)).all()
