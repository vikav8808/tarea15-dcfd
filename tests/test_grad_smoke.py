"""Prueba minima de que jax.grad atraviesa el bucle temporal.
La verificacion seria (diferencias finitas, error < 1e-6) es el paso 2."""
import jax
import jax.numpy as jnp
import numpy as np

import dcfd  # noqa: F401
from dcfd import cases
from dcfd.solver import simulate, time_grid


def test_grad_through_time_loop_is_finite():
    U0, d = cases.pressure_pulse(16)
    dt, nsteps = time_grid(U0, 0.05, d, d, cfl=0.3)

    def loss(U):
        return jnp.sum(simulate(U, dt, nsteps, d, d)[0] ** 2)

    g = jax.grad(loss)(U0)
    assert g.shape == U0.shape
    assert np.all(np.isfinite(np.asarray(g)))
    assert np.abs(np.asarray(g)).max() > 0.0
