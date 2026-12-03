"""Diagnostico de los cambios de rama de HLLC (dcfd.branches)."""
import jax.numpy as jnp
import numpy as np
import pytest

import dcfd  # noqa: F401
from dcfd import branches, cases
from dcfd.solver import simulate, time_grid

N = 8


def _setup():
    U0, d = cases.smooth_state(N)
    dt, nsteps = time_grid(U0, 0.05, d, d, cfl=0.3)
    return U0, d, dt, nsteps


@pytest.mark.parametrize("scheme", ["split", "unsplit"])
def test_instrumented_solver_equals_solver(scheme):
    """La copia instrumentada da el mismo estado final que dcfd.solver."""
    U0, d, dt, nsteps = _setup()
    U, ind = branches.simulate_with_indicators(U0, dt, nsteps, d, d, scheme=scheme)
    ref = simulate(U0, dt, nsteps, d, d, limiter="vanalbada", scheme=scheme)
    np.testing.assert_allclose(np.asarray(U), np.asarray(ref), rtol=1e-13, atol=1e-13)
    assert ind.shape == (nsteps, len(branches.EVALS[scheme]), 5, N + 1, N)


def test_branch_distance_is_where_the_indicator_changes_sign():
    """En la incognita con el cambio de rama mas cercano, el indicador
    senalado cambia de signo entre 0.5 s y 1.5 s (s = distancia estimada)."""
    U0, d, dt, nsteps = _setup()
    dist, where = branches.branch_distances(U0, dt, nsteps, d, d)
    k = np.unravel_index(np.abs(dist).argmin(), dist.shape)
    s, w = dist[k], tuple(where[k])
    e = np.zeros(U0.shape)
    e[k] = 1.0
    val = lambda f: float(branches.simulate_with_indicators(
        U0 + f * s * jnp.asarray(e), dt, nsteps, d, d)[1][w])
    assert np.isfinite(s) and val(0.5) * val(1.5) < 0.0


def test_branches_along_a_direction():
    """A lo largo de una direccion: entre 0.5 s y 1.5 s (s = distancia al
    cambio de rama mas cercano) algun indicador cambia de signo, y antes de
    0.5 s ninguno."""
    from dcfd.gradcheck import random_direction

    U0, d, dt, nsteps = _setup()
    v = random_direction(U0.shape, 0)
    dist = branches.branches_along(U0, v, dt, nsteps, d, d)
    s = dist[0]
    sign = lambda f: np.sign(np.asarray(branches.simulate_with_indicators(
        U0 + f * v, dt, nsteps, d, d)[1]))
    assert np.all(dist[:-1] <= dist[1:]) and s > 0.0
    # el indicador mas cercano puede cambiar hacia +s o hacia -s
    changed = lambda a, b: int((sign(a) != sign(b)).sum())
    assert changed(0.5 * s, 1.5 * s) + changed(-0.5 * s, -1.5 * s) >= 1
    assert changed(-0.5 * s, 0.5 * s) == 0
