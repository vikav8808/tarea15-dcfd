import numpy as np

from dcfd.exact_riemann import sample, star_state

# Valores de la region estrella de Toro, tabla 4.2 (gamma = 1.4)
TORO = [
    ((1.0, 0.0, 1.0), (0.125, 0.0, 0.1), 0.30313, 0.92745),
    ((1.0, -2.0, 0.4), (1.0, 2.0, 0.4), 0.00189, 0.00000),
    ((1.0, 0.0, 1000.0), (1.0, 0.0, 0.01), 460.894, 19.5975),
    ((1.0, 0.0, 0.01), (1.0, 0.0, 100.0), 46.0950, -6.19633),
    ((5.99924, 19.5975, 460.894), (5.99242, -6.19633, 46.0950), 1691.64, 8.68975),
]


def test_star_values_against_toro():
    for left, right, ps_ref, us_ref in TORO:
        ps, us = star_state(left, right)
        assert abs(ps - ps_ref) <= 1e-5 * max(1.0, abs(ps_ref)) * 2
        assert abs(us - us_ref) <= 1e-5 * max(1.0, abs(us_ref)) * 2


def test_sod_sample_regions():
    left, right = TORO[0][0], TORO[0][1]
    W = sample(np.array([-2.0, 0.5, 1.2, 3.0]), left, right)
    np.testing.assert_allclose(W[:, 0], left)  # sin perturbar
    np.testing.assert_allclose(W[:, 3], right)
    np.testing.assert_allclose(W[0, 1], 0.42632, rtol=1e-4)  # rho*L
    np.testing.assert_allclose(W[0, 2], 0.26557, rtol=1e-4)  # rho*R
