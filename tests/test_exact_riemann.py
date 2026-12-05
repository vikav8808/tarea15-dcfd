import numpy as np

from dcfd.exact_riemann import sample, star_state

# Valores de la region estrella de Toro, tabla 4.2 (gamma = 1.4), como cadenas
# para conservar las cifras que da la tabla.
TORO = [
    ((1.0, 0.0, 1.0), (0.125, 0.0, 0.1), "0.30313", "0.92745"),
    ((1.0, -2.0, 0.4), (1.0, 2.0, 0.4), "0.00189", "0.00000"),
    ((1.0, 0.0, 1000.0), (1.0, 0.0, 0.01), "460.894", "19.5975"),
    ((1.0, 0.0, 0.01), (1.0, 0.0, 100.0), "46.0950", "-6.19633"),
    ((5.99924, 19.5975, 460.894), (5.99242, -6.19633, 46.0950), "1691.64", "8.68975"),
]


def _half_unit(text):
    """Media unidad del ultimo digito impreso: lo que puede diferir un valor
    exacto de su redondeo en la tabla."""
    return 0.5 * 10.0 ** (-len(text.split(".")[1]))


def test_star_values_against_toro():
    """Tests 1 a 4: p* y u* coinciden con la tabla hasta el redondeo de la
    propia tabla (media unidad del ultimo digito). Para p* = 0.00189 (test 2)
    eso es un 0.26 %: la tabla no da mas cifras; la comprobacion fuerte de ese
    caso es test_two_rarefactions_analytic."""
    for left, right, ps_ref, us_ref in TORO[:4]:
        ps, us = star_state(left, right)
        assert abs(ps - float(ps_ref)) <= _half_unit(ps_ref), (ps, ps_ref)
        assert abs(us - float(us_ref)) <= _half_unit(us_ref), (us, us_ref)


def test_star_values_toro_test_5():
    """Test 5: sus datos de entrada son valores de la tabla ya redondeados a 6
    cifras (salen de los tests 3 y 4), asi que el resultado no puede coincidir
    hasta el ultimo digito (diferencia medida en p*: 7.0e-3 frente a media
    unidad 5e-3). Tolerancia relativa 1e-5 (medido: 4.1e-6 y 2.8e-6)."""
    left, right, ps_ref, us_ref = TORO[4]
    ps, us = star_state(left, right)
    assert abs(ps - float(ps_ref)) <= 1e-5 * float(ps_ref), (ps, ps_ref)
    assert abs(us - float(us_ref)) <= 1e-5 * float(us_ref), (us, us_ref)


def test_two_rarefactions_analytic():
    """Test 2 (problema 123): dos rarefacciones simetricas. Solucion analitica:
    u* = 0 y p* = pL * [1 - (gamma - 1) |u| / (2 c)]^(2 gamma / (gamma - 1))."""
    left, right = TORO[1][0], TORO[1][1]
    g, (rho, u, p) = 1.4, left
    c = np.sqrt(g * p / rho)
    ps_exact = p * (1.0 - 0.5 * (g - 1.0) * abs(u) / c) ** (2.0 * g / (g - 1.0))
    ps, us = star_state(left, right)
    assert abs(ps - ps_exact) <= 1e-12 * ps_exact, (ps, ps_exact)
    assert abs(us) <= 1e-12


def test_sod_sample_regions():
    left, right = TORO[0][0], TORO[0][1]
    W = sample(np.array([-2.0, 0.5, 1.2, 3.0]), left, right)
    np.testing.assert_allclose(W[:, 0], left)  # sin perturbar
    np.testing.assert_allclose(W[:, 3], right)
    np.testing.assert_allclose(W[0, 1], 0.42632, rtol=1e-4)  # rho*L
    np.testing.assert_allclose(W[0, 2], 0.26557, rtol=1e-4)  # rho*R
