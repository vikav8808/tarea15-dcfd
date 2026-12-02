"""Solver "de la Tarea 9": separacion dimensional, vmap y equivalencia
JAX <-> NumPy a redondeo."""
import jax.numpy as jnp
import numpy as np
import pytest

import dcfd  # noqa: F401
from dcfd import cases, numpy_reference
from dcfd.solver import cfl_number, simulate_batch, simulate_jit, time_grid


def test_split_conserves_and_moves():
    U0, d = cases.pressure_pulse(32)
    dt, nsteps = time_grid(U0, 0.2, d, d, cfl=0.3)
    U = simulate_jit(U0, dt, nsteps, d, d, scheme="split")
    assert float(cfl_number(U, dt, d, d)) < 1.0
    np.testing.assert_allclose(np.asarray(U).sum(axis=(1, 2)),
                               np.asarray(U0).sum(axis=(1, 2)), rtol=1e-12, atol=1e-10)
    assert np.abs(np.asarray(U - U0)).max() > 1e-2


def test_split_is_second_order():
    e = [cases.run_density_wave(n, scheme="split") for n in (32, 64, 128)]
    orders = np.log2(np.array(e[:-1]) / np.array(e[1:]))
    assert orders[-1] > 1.8, f"errores={e}, ordenes={orders}"


@pytest.mark.parametrize("axis", ["x", "y"])
def test_split_sod(axis):
    _, Wn, We, cfl_end = cases.run_sod(200, scheme="split", axis=axis)
    assert cfl_end < 1.0
    assert np.mean(np.abs(Wn[0] - We[0])) < 5e-3


def test_split_and_unsplit_agree_to_second_order():
    """Son dos discretizaciones distintas del mismo problema: la diferencia
    entre ambas debe reducirse ~4x al duplicar la malla."""
    diffs = []
    for n in (32, 64):
        U0, d = cases.smooth_state(n)
        dt, nsteps = time_grid(U0, 0.1, d, d, cfl=0.3)
        a = simulate_jit(U0, dt, nsteps, d, d, scheme="split")
        b = simulate_jit(U0, dt, nsteps, d, d, scheme="unsplit")
        diffs.append(float(jnp.mean(jnp.abs(a - b))))
    assert diffs[1] < diffs[0] / 3.0, diffs


@pytest.mark.parametrize("scheme", ["split", "unsplit"])
@pytest.mark.parametrize("limiter", ["minmod", "vanleer", "vanalbada"])
def test_jax_equals_numpy_to_roundoff(scheme, limiter):
    U0, d = cases.smooth_state(24)
    dt, nsteps = time_grid(U0, 0.1, d, d, cfl=0.3)
    Uj = simulate_jit(U0, dt, nsteps, d, d, limiter=limiter, scheme=scheme)
    Un = numpy_reference.simulate(np.asarray(U0), dt, nsteps, d, d,
                                  limiter=limiter, scheme=scheme)
    np.testing.assert_allclose(np.asarray(Uj), Un, rtol=1e-11, atol=1e-11)


def test_jax_equals_numpy_sod_outflow():
    """Tambien con discontinuidades y contorno de salida libre."""
    n, d = 64, 1.0 / 64
    x = (np.arange(n) + 0.5) * d
    rho = np.where(x < 0.5, 1.0, 0.125)
    p = np.where(x < 0.5, 1.0, 0.1)
    W = np.repeat(np.stack([rho, 0 * x, 0 * x, p])[:, :, None], 2, axis=2)
    from dcfd.euler import prim_to_cons
    U0 = prim_to_cons(jnp.asarray(W))
    kw = dict(bc_x="outflow", bc_y="periodic", scheme="split")
    Uj = simulate_jit(U0, 0.002, 60, d, 1.0, **kw)
    Un = numpy_reference.simulate(np.asarray(U0), 0.002, 60, d, 1.0, **kw)
    np.testing.assert_allclose(np.asarray(Uj), Un, rtol=1e-11, atol=1e-11)


def test_vmap_batch_equals_individual_runs():
    states = [cases.smooth_state(16, amp=a)[0] for a in (0.5, 1.0, 1.3)]
    d = 1.0 / 16
    batch = simulate_batch(jnp.stack(states), 0.002, 25, d, d, scheme="split")
    assert batch.shape == (3, 4, 16, 16)
    for k, U0 in enumerate(states):
        single = simulate_jit(U0, 0.002, 25, d, d, scheme="split")
        np.testing.assert_allclose(np.asarray(batch[k]), np.asarray(single),
                                   rtol=1e-12, atol=1e-12)
