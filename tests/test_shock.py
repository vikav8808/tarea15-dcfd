"""Ampliacion (G2): relaciones de Rankine-Hugoniot y seguimiento del frente (src/dcfd/shock.py)."""
import numpy as np
import pytest

from dcfd import shock

G = 5.0 / 3.0


def test_rankine_hugoniot_limits():
    """Sin choque (M = 1) no hay salto; con M infinito y gamma = 5/3, 4 y 10."""
    assert shock.density_ratio(1.0, G) == pytest.approx(1.0, abs=1e-15)
    assert shock.pressure_ratio(1.0, G) == pytest.approx(1.0, abs=1e-15)
    assert shock.entropy_ratio(1.0, G) == pytest.approx(1.0, abs=1e-15)
    assert shock.reflected_ratios(1.0, G) == pytest.approx((1.0, 1.0, 1.0), abs=1e-14)
    assert shock.density_ratio(1e8, G) == pytest.approx(4.0, rel=1e-12)
    assert shock.reflected_ratios(1e8, G)[0] == pytest.approx(10.0, rel=1e-12)
    assert shock.density_ratio(1e8, 1.4) == pytest.approx(6.0, rel=1e-12)


def test_rankine_hugoniot_conserves_mass_momentum_and_energy():
    """Valores calculados aparte: en el sistema del choque, los flujos de masa,
    momento y energia son iguales a los dos lados (M = 2, gamma = 5/3)."""
    m, rho1, p1 = 2.0, 1.0, 1.0
    c1 = np.sqrt(G * p1 / rho1)
    rho2, p2 = rho1 * shock.density_ratio(m, G), p1 * shock.pressure_ratio(m, G)
    assert (rho2, p2) == pytest.approx((16.0 / 7.0, 4.75), rel=1e-14)   # a mano
    w1 = m * c1                      # velocidad del gas respecto al choque, delante
    w2 = w1 * rho1 / rho2            # detras (masa)
    assert rho1 * w1 ** 2 + p1 == pytest.approx(rho2 * w2 ** 2 + p2, rel=1e-13)
    h = lambda rho, p, w: G / (G - 1.0) * p / rho + 0.5 * w ** 2
    assert h(rho1, p1, w1) == pytest.approx(h(rho2, p2, w2), rel=1e-13)
    assert shock.mach_from_pressure_ratio(p2 / p1, G) == pytest.approx(m, rel=1e-14)
    assert shock.entropy_ratio(m, G) > 1.0


def test_reflected_shock_leaves_the_gas_at_rest():
    """El choque reflejado frena el gas: su salto de velocidad es la velocidad
    que dejo el choque incidente (M = 2)."""
    m = 2.0
    c1 = np.sqrt(G)
    rho2, p2 = shock.density_ratio(m, G), shock.pressure_ratio(m, G)
    u2 = m * c1 * (1.0 - 1.0 / rho2)
    r31, p31, _ = shock.reflected_ratios(m, G)
    rho3, p3 = r31, p31
    # salto de velocidad a traves de un choque entre (rho2, p2) y (rho3, p3)
    du = np.sqrt((p3 - p2) * (1.0 / rho2 - 1.0 / rho3))
    assert du == pytest.approx(u2, rel=1e-13)


def test_front_tracking_recovers_the_speed_of_a_moving_step():
    nx, speed = 256, 1.7
    x = (np.arange(nx) + 0.5) / nx
    t = np.linspace(0.0, 0.25, 400)
    xs = 0.05 + speed * t
    # escalon suavizado en ~2 celdas, con una rampa detras (estado no uniforme)
    p = 1.0 + 3.0 * 0.5 * (1.0 - np.tanh((x[None, :] - xs[:, None]) * nx / 1.5)) * (1.0 + 0.5 * x[None, :])
    front = shock.track_front(x, t, p, 2.0 * p)
    fit = shock.front_speed(t, front, 0.38, 0.46)
    assert fit["speed"] == pytest.approx(speed, rel=5e-3)
    assert fit["t_arrival"] == pytest.approx((0.5 - 0.05) / speed, abs=1e-3)
    assert fit["rho2"] == pytest.approx(2.0 * fit["p2"], rel=1e-12)
