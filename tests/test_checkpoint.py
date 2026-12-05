"""Paso 3: el checkpointing no debe cambiar ni el resultado ni el gradiente."""
import jax
import numpy as np
import pytest

import dcfd  # noqa: F401
from dcfd import cases
from dcfd.gradcheck import build_problem
from dcfd.solver import simulate, simulate_checkpointed, split_steps


@pytest.mark.parametrize("nsteps", [1, 2, 7, 16, 23, 100, 257, 1024, 2048, 10000])
def test_split_steps_adds_up(nsteps):
    """El reparto suma nsteps y el tramo por defecto esta cerca del optimo del
    modelo de memoria n_outer + R * n_inner (en estados), R = 157: a menos de
    un 10 % del minimo sobre todos los tramos posibles. (El criterio anterior,
    n_outer + n_inner <= 2 sqrt(nsteps) + 2, suponia R = 1.)"""
    from dcfd.solver import STEP_STORAGE_IN_STATES as R

    n_outer, n_inner, rest = split_steps(nsteps)
    assert n_outer * n_inner + rest == nsteps
    assert 0 <= rest < n_inner
    cost = lambda k: nsteps // k + R * k
    assert cost(n_inner) <= 1.1 * min(cost(k) for k in range(1, nsteps + 1))


@pytest.mark.parametrize("nsteps,n_inner", [(16, None), (16, 4), (23, 5)])  # 23 = 4*5 + 3: resto
@pytest.mark.parametrize("scheme", ["split", "unsplit"])
def test_checkpointed_forward_is_identical(nsteps, n_inner, scheme):
    U0, d = cases.smooth_state(16)
    kw = dict(limiter="vanalbada", scheme=scheme)
    a = simulate(U0, 0.002, nsteps, d, d, **kw)
    b = simulate_checkpointed(U0, 0.002, nsteps, d, d, n_inner=n_inner, **kw)
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("n_inner", [None, 1, 2, 3, 7, 20, 50])
def test_checkpointed_gradient_is_identical(n_inner):
    """El gradiente no depende del tamano del tramo (20 pasos: tramos de 1,
    2, 3 y 7 con y sin resto, un solo tramo, y un tramo mayor que nsteps)."""
    from dcfd.gradcheck import make_loss
    from dcfd.solver import time_grid

    U0, d = cases.smooth_state(16)
    dt, nsteps = time_grid(U0, 0.1, d, d, cfl=0.3)
    target = simulate(cases.smooth_state(16, amp=1.3)[0], dt, nsteps, d, d,
                      limiter="vanalbada", scheme="split")
    kw = dict(limiter="vanalbada", scheme="split")
    g = jax.grad(make_loss(target, dt, nsteps, d, d, **kw))(U0)
    g_ck = jax.grad(make_loss(target, dt, nsteps, d, d, checkpoint=True, n_inner=n_inner, **kw))(U0)
    scale = float(np.abs(np.asarray(g)).max())
    np.testing.assert_allclose(np.asarray(g_ck), np.asarray(g), rtol=1e-10,
                               atol=1e-12 * scale)


@pytest.mark.parametrize("nsteps,n_inner", [(100, 3), (100, 1), (7, 50), (257, 16)])
def test_split_steps_with_given_segment(nsteps, n_inner):
    n_outer, n_in, rest = split_steps(nsteps, n_inner)
    assert n_outer * n_in + rest == nsteps and 0 <= rest < n_in
    assert n_in == min(n_inner, nsteps)
