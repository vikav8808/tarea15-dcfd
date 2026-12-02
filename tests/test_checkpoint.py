"""Paso 3: el checkpointing no debe cambiar ni el resultado ni el gradiente."""
import jax
import numpy as np
import pytest

import dcfd  # noqa: F401
from dcfd import cases
from dcfd.gradcheck import build_problem
from dcfd.solver import simulate, simulate_checkpointed, split_steps


@pytest.mark.parametrize("nsteps", [1, 2, 7, 16, 23, 100, 257])
def test_split_steps_adds_up(nsteps):
    n_outer, n_inner, rest = split_steps(nsteps)
    assert n_outer * n_inner + rest == nsteps
    assert 0 <= rest < n_inner
    assert n_outer + n_inner <= 2 * nsteps**0.5 + 2  # memoria ~ sqrt(nsteps)


@pytest.mark.parametrize("nsteps", [16, 23])  # 23 = 4*5 + 3: prueba el resto
@pytest.mark.parametrize("scheme", ["split", "unsplit"])
def test_checkpointed_forward_is_identical(nsteps, scheme):
    U0, d = cases.smooth_state(16)
    kw = dict(limiter="vanalbada", scheme=scheme)
    a = simulate(U0, 0.002, nsteps, d, d, **kw)
    b = simulate_checkpointed(U0, 0.002, nsteps, d, d, **kw)
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-13, atol=1e-13)


def test_checkpointed_gradient_is_identical():
    loss, U0 = build_problem("smooth", 16, 0.1, "vanalbada", scheme="split")
    loss_ck, _ = build_problem("smooth", 16, 0.1, "vanalbada", scheme="split",
                               checkpoint=True)
    g, g_ck = jax.grad(loss)(U0), jax.grad(loss_ck)(U0)
    scale = float(np.abs(np.asarray(g)).max())
    np.testing.assert_allclose(np.asarray(g_ck), np.asarray(g), rtol=1e-10,
                               atol=1e-12 * scale)
