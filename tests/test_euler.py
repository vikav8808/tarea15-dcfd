import jax.numpy as jnp
import numpy as np

import dcfd  # noqa: F401  (activa float64)
from dcfd.euler import cons_to_prim, flux_x, hllc_flux, minmod, prim_to_cons, vanleer


def random_prims(seed, shape=(5, 3)):
    rng = np.random.default_rng(seed)
    rho = rng.uniform(0.2, 2.0, shape)
    u = rng.uniform(-1.5, 1.5, shape)
    v = rng.uniform(-1.5, 1.5, shape)
    p = rng.uniform(0.2, 2.0, shape)
    return jnp.asarray(np.stack([rho, u, v, p]))


def test_prim_cons_roundtrip():
    W = random_prims(0)
    np.testing.assert_allclose(cons_to_prim(prim_to_cons(W)), W, rtol=1e-13)


def test_hllc_consistency():
    """F(W, W) debe ser el flujo fisico."""
    W = random_prims(1)
    np.testing.assert_allclose(hllc_flux(W, W), flux_x(W), rtol=1e-12, atol=1e-13)


def test_hllc_supersonic_upwind():
    """Si todo el abanico va hacia la derecha (izquierda), el flujo es FL (FR)."""
    WL = jnp.asarray([1.0, 5.0, 0.3, 1.0])
    WR = jnp.asarray([0.8, 5.5, -0.2, 0.9])
    np.testing.assert_allclose(hllc_flux(WL, WR), flux_x(WL), rtol=1e-13)
    WLm = jnp.asarray([1.0, -5.0, 0.3, 1.0])
    WRm = jnp.asarray([0.8, -5.5, -0.2, 0.9])
    np.testing.assert_allclose(hllc_flux(WLm, WRm), flux_x(WRm), rtol=1e-13)


def test_hllc_mirror_symmetry():
    """Reflejar el problema (x -> -x) cambia el signo de los flujos de masa y
    energia y conserva el de momento normal."""
    WL, WR = random_prims(2), random_prims(3)
    flip = jnp.asarray([1.0, -1.0, 1.0, 1.0]).reshape(4, 1, 1)
    F = hllc_flux(WL, WR)
    Fm = hllc_flux(WR * flip, WL * flip)
    sign = jnp.asarray([-1.0, 1.0, -1.0, -1.0]).reshape(4, 1, 1)
    np.testing.assert_allclose(Fm, sign * F, rtol=1e-12, atol=1e-13)


def test_limiters():
    a = jnp.asarray([1.0, 1.0, -2.0, 0.0, 3.0])
    b = jnp.asarray([2.0, -1.0, -1.0, 1.0, 3.0])
    np.testing.assert_allclose(minmod(a, b), [1.0, 0.0, -1.0, 0.0, 3.0])
    np.testing.assert_allclose(vanleer(a, b), [4.0 / 3.0, 0.0, -4.0 / 3.0, 0.0, 3.0])
