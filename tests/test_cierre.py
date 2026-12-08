"""Cierre de la ampliacion: funciones anadidas a src/dcfd/drive.py el 2026-12-08
(`interval_power`, `simulate_history_of_power`, `ramp_fractions`,
`maximize_on_simplex`).

Malla reducida (64 x 4, 160 pasos), como tests/test_drive.py; el caso debil de
produccion se comprueba en run_all.py (parte pulso_slsqp).
Cotas fijadas antes de ejecutar: 1e-12 en error absoluto (magnitudes de orden 1).
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dcfd  # noqa: F401
from dcfd import drive

TOL = 1e-12
NX, NY, NSTEPS = 64, 4, 160
E_WEAK = 1e-3


def _problem(e_tot=E_WEAK, **kw):
    return drive.make_problem(e_tot, nx=NX, ny=NY, nsteps=NSTEPS, **kw)


# ------------------------------------------------------------- rampa lisa
@pytest.mark.parametrize("t0, t1, p", [(0.0, 0.3, 1.0), (0.0, 0.3006 * 0.3 / 0.45, 4.427), (0.11, 0.2, 0.0),
                                       (0.07, 0.071, 3.0), (0.0, 0.3, 20.0), (0.29, 0.3, 0.5)])
def test_ramp_fractions_add_up_to_one_and_are_not_negative(t0, t1, p):
    pr = _problem()
    f = drive.ramp_fractions(pr, t0, t1, p)
    assert f.shape == (pr["n_intervals"],)
    assert abs(f.sum() - 1.0) < TOL
    assert f.min() >= 0.0
    # nada de energia en los intervalos que quedan enteros fuera de [t0, t1]
    edges = np.arange(pr["n_intervals"] + 1) * pr["steps_per_interval"] * pr["dt"]
    outside = (edges[1:] <= t0) | (edges[:-1] >= t1)
    assert np.all(f[outside] == 0.0)
    assert np.all(f[~outside] > 0.0)


def test_ramp_fractions_exact_values():
    pr = _problem()
    K = pr["n_intervals"]
    k = np.arange(K)
    # rampa lineal en toda la ventana: integral de t en el intervalo k ~ 2 k + 1
    assert np.abs(drive.ramp_fractions(pr, 0.0, pr["t_pulse"], 1.0) - (2 * k + 1) / K ** 2).max() < TOL
    # p = 0 entre bordes de intervalos: el pulso cuadrado de drive.square_pulses
    starts, lengths, fractions = drive.square_pulses(K)
    dt_k = pr["steps_per_interval"] * pr["dt"]
    for i in (0, 5, 100, len(starts) - 1):
        f = drive.ramp_fractions(pr, starts[i] * dt_k, (starts[i] + lengths[i]) * dt_k, 0.0)
        assert np.abs(f - fractions[i]).max() < TOL
    # medio intervalo: la rampa empieza en mitad del intervalo 3 y acaba con el 4
    f = drive.ramp_fractions(pr, 2.5 * dt_k, 4.0 * dt_k, 0.0)
    assert np.abs(f[:5] - np.array([0.0, 0.0, 1.0 / 3.0, 2.0 / 3.0, 0.0])).max() < TOL


@pytest.mark.parametrize("t0, t1, p", [(-0.01, 0.2, 1.0), (0.2, 0.2, 1.0), (0.25, 0.2, 1.0), (0.0, 0.31, 1.0),
                                       (0.0, 0.3, -1.0)])
def test_ramp_fractions_rejects_invalid_parameters(t0, t1, p):
    with pytest.raises(ValueError):
        drive.ramp_fractions(_problem(), t0, t1, p)


# ------------------------------------------------ historia con potencia dada
def test_history_of_power_matches_history_of_theta_and_extends_without_source():
    pr = _problem(0.05)
    theta = jnp.asarray(np.random.default_rng(0).normal(size=24))
    f = drive.energy_fractions(theta)
    power = drive.power_steps_from_interval_power(pr, drive.interval_power(pr, f))
    assert float(jnp.abs(power - drive.power_per_step(pr, theta)).max()) < TOL * float(power.max())
    U1, h1 = drive.simulate_history(pr, theta)
    U2, h2 = drive.simulate_history_of_power(pr, drive.power_per_step(pr, theta))
    assert set(h1) == set(h2)
    for key in h1:
        assert float(jnp.abs(h1[key] - h2[key]).max()) < TOL, key
    assert float(jnp.abs(U1 - U2).max()) < TOL
    # alargada con ceros: los primeros pasos no cambian y despues no entra energia
    extra = 40
    _, h3 = drive.simulate_history_of_power(pr, jnp.concatenate([power, jnp.zeros(extra)]))
    assert h3["rho_c"].shape == (NSTEPS + extra,)
    assert float(jnp.abs(h3["rho_c"][:NSTEPS] - h2["rho_c"]).max()) < TOL
    assert float(jnp.abs(h3["energy"][NSTEPS:] - h3["energy"][NSTEPS - 1]).max()) < TOL
    # y rho_c(T) es el de central_density_of_power
    rho_c = drive.central_density_of_power(pr, drive.interval_power(pr, f), checkpoint=False)
    assert abs(float(rho_c) - float(h2["rho_c"][-1])) < TOL


# ------------------------------------------------------- SLSQP en el simplex
def _linear_value_and_grad(c):
    """Sustituto de la simulacion: rho_c = 1 + c . P (lineal), para probar la
    logica de `maximize_on_simplex` sin simular."""
    c = np.asarray(c)
    return lambda p_k: (1.0 + float(np.dot(c, np.asarray(p_k))), c)


def test_slsqp_on_a_linear_function_ends_in_the_best_vertex():
    pr = _problem()
    K = pr["n_intervals"]
    c = 1e-4 * np.random.default_rng(1).uniform(0.5, 1.0, size=K)
    seen = []
    r = drive.maximize_on_simplex(pr, np.full(K, 1.0 / K), scale=1e-3, value_and_grad_power=_linear_value_and_grad(c),
                                  diagnostics=lambda f: seen.append(f.copy()) or dict(extra=float(f.sum())))
    f = np.array(r["fractions"])
    assert not r["cut"] and r["status"] == 0
    assert f[np.argmax(c)] > 0.99
    assert abs(f.sum() - 1.0) < 1e-10 and f.min() >= 0.0
    # una fila por evaluacion, con sus fracciones y los diagnosticos
    assert r["n_evaluations"] == len(r["evaluations"]) == len(seen)
    assert all(e["extra"] == pytest.approx(sum(e["fractions"])) for e in r["evaluations"])
    assert np.array_equal(r["evaluations"][0]["fractions"], np.full(K, 1.0 / K))
    # la perdida es -(rho_c - 1) / escala
    e = r["evaluations"][-1]
    assert e["loss"] == pytest.approx(-(e["rho_c"] - 1.0) / 1e-3, rel=1e-14)
    assert all(i is not None for i in r["iterations"])


def test_slsqp_time_limit_cuts_before_the_first_evaluation():
    pr = _problem()
    K = pr["n_intervals"]
    f0 = np.full(K, 1.0 / K)
    r = drive.maximize_on_simplex(pr, f0, scale=1e-3, time_limit=-1.0,
                                  value_and_grad_power=_linear_value_and_grad(np.ones(K)))
    assert r["cut"] and r["n_evaluations"] == 0 and r["status"] is None
    assert np.array_equal(r["fractions"], f0)


def test_slsqp_weak_case_puts_all_the_energy_in_the_best_interval():
    """Caso debil (casi lineal) en la malla reducida: desde el reparto uniforme,
    SLSQP acaba con mas del 99 % de la energia en el intervalo que mas comprime
    por si solo, y rho_c no queda por debajo del de ese intervalo.

    Con E_tot = 1e-5, no con 1e-3: en esta malla y con 1e-3 los intervalos 9 y 10
    casi empatan (cociente 0.9966) y el maximo NO es un vertice: SLSQP acaba en
    una mezcla 20 % / 80 % que da mas densidad que el mejor intervalo solo
    (3.25575e-3 frente a 3.25360e-3). Con 1e-5 el segundo queda en 0.937."""
    pr = _problem(1e-5)
    K = pr["n_intervals"]
    single = jax.jit(lambda f: drive.central_density_of_power(pr, drive.interval_power(pr, f), checkpoint=False))
    G = np.array([float(single(jnp.asarray(np.eye(K)[k]))) for k in range(K)]) - 1.0
    best = int(np.argmax(G))
    r = drive.maximize_on_simplex(pr, np.full(K, 1.0 / K), drive.uniform_scale(pr))
    f = np.array(r["fractions"])
    assert not r["cut"]
    assert f[best] > 0.99
    assert abs(f.sum() - 1.0) < 1e-10 and f.min() >= 0.0
    rho_c = float(single(jnp.asarray(f)))
    assert rho_c - 1.0 >= G[best] * (1.0 - 1e-9)
    assert r["evaluations"][0]["loss"] == pytest.approx(-1.0, abs=1e-9)   # normalizada en la partida uniforme
