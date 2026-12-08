"""Ampliacion (G1.1): fuente de calentamiento sobre el solver 2D (src/dcfd/drive.py).

Malla reducida (64 x 4, 160 pasos) para no alargar la bateria; las mismas
comprobaciones se repiten en la malla de produccion en run_all.py (grupo pulso).
Cotas fijadas antes de ejecutar: 1e-12 en error absoluto (magnitudes de orden 1).
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dcfd  # noqa: F401
from dcfd import drive
from dcfd.solver import simulate

TOL = 1e-12
NX, NY, NSTEPS = 64, 4, 160
E_WEAK, E_STRONG = 1e-3, 0.05


def _problem(e_tot, **kw):
    return drive.make_problem(e_tot, nx=NX, ny=NY, nsteps=NSTEPS, **kw)


def _theta(seed=0):
    return jnp.asarray(np.random.default_rng(seed).normal(size=24))


def _run(pr, theta, **kw):
    return drive.simulate_driven(pr["U0"], drive.power_per_step(pr, theta), pr["g"], pr["dt"],
                                 pr["dx"], pr["dy"], pr["gamma"], pr["limiter"], pr["scheme"], **kw)


def test_heating_profile_is_normalized_on_the_grid_and_symmetric():
    for nx in (64, 256):
        g = np.asarray(drive.heating_profile(nx))
        assert abs(g.sum() / nx - 1.0) < 1e-15
        assert np.array_equal(g, g[::-1])
        assert g.argmax() in (0, nx - 1)          # centrada en x = 0 (equivalente a x = 1)


def test_production_step_count_and_strong_case_bound():
    """Prediccion escrita antes: N = 640 con CFL 0.3 y dy = 8 dx; con dy = dx, 1120."""
    assert drive.steps_for_cfl(256) == 640
    assert drive.steps_for_cfl(256, dy_factor=1.0) == 1120
    pr = drive.make_problem(1e-3)
    assert (pr["nsteps"], pr["pulse_steps"], pr["steps_per_interval"]) == (640, 384, 16)
    cfl0 = float(drive.cfl_number(pr["U0"], pr["dt"], pr["dx"], pr["dy"], pr["gamma"]))
    assert cfl0 == pytest.approx(0.2905, abs=5e-5)
    # caso fuerte: con N = 2480 y CFL <= 0.4, |u| + 1.125 c <= 7.75
    assert 0.4 * pr["dx"] / (0.5 / 2480) == pytest.approx(7.75, abs=1e-12)


def test_step_count_must_fit_the_intervals():
    with pytest.raises(ValueError):
        drive.make_problem(1e-3, nx=NX, nsteps=100)


def test_power_adds_up_to_e_tot():
    pr = _problem(E_STRONG)
    power = drive.power_per_step(pr, _theta())
    assert power.shape == (NSTEPS,)
    assert abs(float(jnp.sum(power) * pr["dt"]) - E_STRONG) < 1e-16
    assert np.all(np.asarray(power[pr["pulse_steps"]:]) == 0.0)


@pytest.mark.parametrize("e_tot", [E_WEAK, E_STRONG])
def test_energy_balance_mass_and_momentum(e_tot):
    """E(T) - E(0) = E_tot, masa conservada y momento total nulo, a redondeo
    (todo por unidad de longitud en y)."""
    pr = _problem(e_tot)
    U = _run(pr, _theta())
    gained = float(drive.energy_per_length(U, pr["dx"]) - drive.energy_per_length(pr["U0"], pr["dx"]))
    assert abs(gained - e_tot) < TOL
    assert abs(float(jnp.sum(U[0] - pr["U0"][0])) * pr["dx"] / NY) < TOL
    assert abs(float(jnp.sum(U[1])) * pr["dx"] / NY) < TOL
    assert abs(float(jnp.sum(U[2])) * pr["dx"] / NY) < TOL


@pytest.mark.parametrize("e_tot", [E_WEAK, E_STRONG])
def test_mirror_symmetry_about_the_center(e_tot):
    """x = 0.5 actua como pared: rho, p y E pares y rho u impar respecto a x = 0.5."""
    pr = _problem(e_tot)
    U = np.asarray(_run(pr, _theta()))
    mirror = U[:, ::-1] * np.array([1.0, -1.0, 1.0, 1.0])[:, None, None]
    assert np.abs(U - mirror).max() < TOL
    assert np.abs(U - U[:, :, :1]).max() < TOL      # uniforme en y


def test_no_energy_is_plain_simulate():
    """Con E_tot = 0 la simulacion con fuente es identica a solver.simulate.
    Se parte de un estado no trivial para que la comparacion no sea 1 = 1."""
    pr = _problem(0.0)
    x = jnp.asarray(pr["x"])[:, None] * jnp.ones((1, NY))
    W0 = jnp.stack([1.0 + 0.2 * jnp.sin(2 * jnp.pi * x), 0.3 * jnp.cos(2 * jnp.pi * x),
                    jnp.zeros_like(x), 1.0 + 0.1 * jnp.cos(4 * jnp.pi * x)])
    U0 = drive.prim_to_cons(W0, pr["gamma"])
    driven = drive.simulate_driven(U0, drive.power_per_step(pr, _theta()), pr["g"], pr["dt"],
                                   pr["dx"], pr["dy"], pr["gamma"], pr["limiter"], pr["scheme"])
    plain = simulate(U0, pr["dt"], NSTEPS, pr["dx"], pr["dy"], gamma=pr["gamma"],
                     limiter=pr["limiter"], scheme=pr["scheme"])
    assert np.array_equal(np.asarray(driven), np.asarray(plain))


@pytest.mark.parametrize("e_tot", [E_WEAK, E_STRONG])
def test_result_does_not_depend_on_dy(e_tot):
    """El problema es uniforme en y: con dy = dx y con dy = 8 dx (mismo dt) el
    resultado coincide a redondeo."""
    a, b = _problem(e_tot, dy_factor=1.0), _problem(e_tot, dy_factor=8.0)
    assert a["dt"] == b["dt"] and b["dy"] == 8.0 * a["dy"]
    Ua, Ub = np.asarray(_run(a, _theta())), np.asarray(_run(b, _theta()))
    assert np.abs(Ua - Ub).max() < TOL


@pytest.mark.parametrize("n_inner", [None, 7])   # 160 = 22 * 7 + 6: con resto
def test_checkpointed_value_and_gradient_match(n_inner):
    pr = _problem(E_STRONG)
    theta = _theta(1)
    plain = jax.jit(jax.value_and_grad(drive.make_loss(pr, 1.0, checkpoint=False)))
    ckpt = jax.jit(jax.value_and_grad(drive.make_loss(pr, 1.0, checkpoint=True, n_inner=n_inner)))
    (v0, g0), (v1, g1) = plain(theta), ckpt(theta)
    assert abs(float(v0 - v1)) < TOL * abs(float(v0))
    assert float(jnp.max(jnp.abs(g0 - g1))) < TOL * float(jnp.max(jnp.abs(g0)))
    assert float(jnp.max(jnp.abs(g0))) > 0.0


def test_history_matches_simulation_and_summary_warns():
    pr = _problem(E_STRONG)
    theta = _theta()
    U, h = jax.jit(lambda t: drive.simulate_history(pr, t))(theta)
    assert np.abs(np.asarray(U) - np.asarray(_run(pr, theta))).max() < TOL
    assert float(h["rho_c"][-1]) == pytest.approx(float(drive.window_density(U, pr["mask"])), abs=TOL)
    s = drive.summary(h)
    assert drive.check_physical(s)
    with pytest.warns(UserWarning, match="CFL"):
        assert not drive.check_physical(dict(s, cfl_max=0.41))
    with pytest.warns(UserWarning, match="no fisicos"):
        assert not drive.check_physical(dict(s, rho_min=-1e-3))


def test_loss_is_minus_one_for_the_uniform_pulse_and_scale_is_frozen():
    pr = _problem(E_WEAK)
    scale = drive.uniform_scale(pr)
    assert isinstance(scale, float) and scale != 0.0
    loss = drive.make_loss(pr, scale)
    assert float(loss(jnp.zeros(24))) == pytest.approx(-1.0, abs=1e-10)
    # softmax: sumar una constante a theta no cambia nada -> el gradiente suma 0
    g = jax.grad(loss)(_theta(2))
    assert abs(float(jnp.sum(g))) < 1e-10 * float(jnp.max(jnp.abs(g)))


def test_square_pulses_enumerates_all_pairs():
    starts, lengths, frac = drive.square_pulses(24)
    assert len(starts) == 300 and len(drive.square_pulses(36)[0]) == 666
    assert np.allclose(frac.sum(axis=1), 1.0, atol=1e-15)
    assert np.all((starts + lengths) <= 24)
    theta = drive.theta_from_fractions(frac[5])
    assert np.abs(np.asarray(drive.energy_fractions(theta)) - frac[5]).max() < 1e-15
