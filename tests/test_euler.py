import jax.numpy as jnp
import numpy as np
import pytest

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


# ------------------------------------------------- HLLC contra valores exactos
def _both_hllc(WL, WR):
    """El flujo con la version JAX y con la del gemelo NumPy (comparten
    formulas: un error comun solo lo detecta un valor de referencia externo)."""
    from dcfd.numpy_reference import _hllc

    WL, WR = np.asarray(WL, dtype=float), np.asarray(WR, dtype=float)
    return (np.asarray(hllc_flux(jnp.asarray(WL), jnp.asarray(WR))),
            _hllc(WL.reshape(4, 1), WR.reshape(4, 1), 1.4)[:, 0])


@pytest.mark.parametrize("u", [0.3, -0.3, 0.0])
def test_hllc_isolated_contact_is_exact(u):
    """Contacto aislado: uL = uR = u, pL = pR, densidades y velocidades
    tangenciales distintas. La solucion exacta es el salto transportado a
    velocidad u, y HLLC (a diferencia de HLL) la reproduce exactamente: S* = u
    y el flujo es el flujo FISICO del lado de barlovento (izquierda si u >= 0,
    derecha si u < 0). Valor analitico, independiente del codigo."""
    WL = np.array([1.0, u, 0.4, 0.8])
    WR = np.array([0.3, u, -0.7, 0.8])
    upwind = WL if u >= 0.0 else WR
    rho, _, v, p = upwind
    E = p / 0.4 + 0.5 * rho * (u * u + v * v)
    exact = np.array([rho * u, rho * u * u + p, rho * u * v, u * (E + p)])
    for F in _both_hllc(WL, WR):
        np.testing.assert_allclose(F, exact, rtol=1e-13, atol=1e-14)


def test_hllc_hand_computed_case():
    """Un caso calculado a mano, paso a paso (gamma = 1.4):

        WL = (rho, u, v, p) = (1.4, 0.5,  1, 0.25)    WR = (0.7, 1, -1, 2)

      cL = sqrt(1.4 * 0.25 / 1.4) = 0.5       cR = sqrt(1.4 * 2 / 0.7) = 2
      SL = min(0.5 - 0.5, 1 - 2) = -1         SR = max(0.5 + 0.5, 1 + 2) = 3
      qL = 1.4 * (-1 - 0.5) = -2.1            qR = 0.7 * (3 - 1) = 1.4
      S* = (2 - 0.25 + 0.5 * (-2.1) - 1 * 1.4) / (-2.1 - 1.4) = -0.7 / -3.5 = 0.2
      SL < 0 <= S*  ->  F = FL + SL * (U*L - UL)
      rho* = qL / (SL - S*) = -2.1 / -1.2 = 1.75
      EL = 0.25 / 0.4 + 0.5 * 1.4 * (0.5^2 + 1^2) = 0.625 + 0.875 = 1.5
      E* = 1.75 * [1.5 / 1.4 + (0.2 - 0.5) * (0.2 + 0.25 / (-2.1))] = 1.8325
      UL  = (1.4, 0.7, 1.4, 1.5)
      U*L = (1.75, 1.75 * 0.2, 1.75 * 1, 1.8325) = (1.75, 0.35, 1.75, 1.8325)
      FL  = (0.7, 1.4 * 0.25 + 0.25, 0.7 * 1, 0.5 * (1.5 + 0.25)) = (0.7, 0.6, 0.7, 0.875)
      F   = FL - (U*L - UL) = (0.35, 0.95, 0.35, 0.5425)

    Comprobacion cruzada: masa = rho* S* = 0.35; momento = rho* S*^2 + p*, con
    p* = pL + qL (S* - uL) = 0.25 + 0.63 = 0.88, da 0.07 + 0.88 = 0.95.
    El caso reflejado (x -> -x) pasa por la rama del lado derecho (S* < 0)."""
    WL, WR = [1.4, 0.5, 1.0, 0.25], [0.7, 1.0, -1.0, 2.0]
    for F in _both_hllc(WL, WR):
        np.testing.assert_allclose(F, [0.35, 0.95, 0.35, 0.5425], rtol=1e-13)
    WLm, WRm = [0.7, -1.0, -1.0, 2.0], [1.4, -0.5, 1.0, 0.25]
    for F in _both_hllc(WLm, WRm):
        np.testing.assert_allclose(F, [-0.35, 0.95, -0.35, -0.5425], rtol=1e-13)
