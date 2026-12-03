import jax.numpy as jnp
import numpy as np
import pytest

import dcfd  # noqa: F401
from dcfd import cases
from dcfd.euler import prim_to_cons
from dcfd.solver import cfl_number, simulate_jit, time_grid


def test_uniform_state_is_preserved():
    W = jnp.asarray(np.tile(np.array([1.3, 0.4, -0.7, 0.9])[:, None, None], (1, 8, 6)))
    U0 = prim_to_cons(W)
    U = simulate_jit(U0, 0.01, 20, 0.1, 0.1)
    np.testing.assert_allclose(U, U0, rtol=1e-13)


@pytest.mark.parametrize("limiter", ["minmod", "vanleer"])
def test_conservation_periodic(limiter):
    """Con contorno periodico, masa, momento y energia totales se conservan
    a error de redondeo."""
    U0, d = cases.pressure_pulse(32)
    dt, nsteps = time_grid(U0, 0.2, d, d, cfl=0.3)
    U = simulate_jit(U0, dt, nsteps, d, d, limiter=limiter)
    assert float(cfl_number(U, dt, d, d)) < 1.0
    tot0 = np.asarray(U0).sum(axis=(1, 2))
    tot1 = np.asarray(U).sum(axis=(1, 2))
    np.testing.assert_allclose(tot1, tot0, rtol=1e-12, atol=1e-10)
    # y el pulso se ha movido de verdad
    assert np.abs(np.asarray(U - U0)).max() > 1e-2


def test_pulse_keeps_xy_symmetry():
    """Pulso centrado: la solucion debe ser simetrica al intercambiar x e y.
    Exacto (a redondeo) solo en el esquema sin separacion dimensional."""
    U0, d = cases.pressure_pulse(32)
    dt, nsteps = time_grid(U0, 0.15, d, d, cfl=0.3)
    U = np.asarray(simulate_jit(U0, dt, nsteps, d, d, scheme="unsplit"))
    np.testing.assert_allclose(U[0], U[0].T, atol=1e-12)
    np.testing.assert_allclose(U[1], U[2].T, atol=1e-12)


def test_split_xy_asymmetry_is_truncation_error():
    """Strang X-Y-X trata distinto x e y: la asimetria no es cero, pero es
    error de truncamiento y debe disminuir al refinar.
    Medido: 1.1e-4 (n=32) y 4.1e-5 (n=64) en densidad."""
    asym = []
    for n in (32, 64):
        U0, d = cases.pressure_pulse(n)
        dt, nsteps = time_grid(U0, 0.15, d, d, cfl=0.3)
        U = np.asarray(simulate_jit(U0, dt, nsteps, d, d, scheme="split"))
        asym.append(np.abs(U[0] - U[0].T).max())
    print(f"asimetria x-y del esquema split: {asym}")
    assert asym[0] < 5e-4 and asym[1] < 0.6 * asym[0], asym


def test_sod_x_equals_sod_y():
    """Unsplit: identicos a redondeo. Split: x recibe dos medios pasos e y uno
    entero, asi que solo coinciden a error de truncamiento (L1 medido 2.6e-4)."""
    _, Wx, _, _ = cases.run_sod(64, axis="x", scheme="unsplit")
    _, Wy, _, _ = cases.run_sod(64, axis="y", scheme="unsplit")
    np.testing.assert_allclose(Wx, Wy, atol=1e-12)
    _, Wx, _, _ = cases.run_sod(64, axis="x", scheme="split")
    _, Wy, _, _ = cases.run_sod(64, axis="y", scheme="split")
    assert np.mean(np.abs(Wx - Wy)) < 1e-3


def test_sod_converges_to_exact():
    """Error L1 frente al Riemann exacto: pequeno y decreciente con la malla.
    Con discontinuidades el orden esperado es < 1 en el contacto, ~1 en L1."""
    errs = []
    for n in (100, 200, 400):
        x, Wn, We, cfl_end = cases.run_sod(n)
        assert cfl_end < 1.0
        errs.append(np.mean(np.abs(Wn - We), axis=1))  # L1 de (rho, u, p)
    errs = np.array(errs)
    assert np.all(errs[1:] < errs[:-1])
    assert errs[1, 0] < 5e-3  # densidad, n=200
    order = np.log2(errs[0, 0] / errs[2, 0]) / 2.0
    assert 0.6 < order < 1.3


def test_second_order_on_smooth_flow():
    """Onda de densidad suave: el error L1 debe caer con orden ~2."""
    e = [cases.run_density_wave(n) for n in (32, 64, 128)]
    orders = np.log2(np.array(e[:-1]) / np.array(e[1:]))
    # medido: 1.77 (32->64) y 1.91 (64->128); tiende a 2 desde abajo porque
    # el limitador recorta los extremos de la onda
    assert orders[-1] > 1.8, f"errores={e}, ordenes={orders}"


def test_second_order_self_convergence_nonlinear():
    """Orden 2 en un flujo NO lineal (cases.smooth_state: todas las variables
    varian, ondas acusticas y adveccion a la vez), sin solucion exacta:
    autoconvergencia. e_n = ||U_n - R(U_2n)||_1, con R la media de 2 x 2 celdas
    (los datos son medias de celda), y orden = log2(e_n / e_2n).

    OJO: esto prueba que el esquema converge con orden 2 hacia SU limite, no
    que ese limite sea la solucion correcta de las ecuaciones de Euler (un
    error consistente, p. ej. en el flujo, no se veria). Lo segundo lo cubren
    los tests de HLLC contra valores exactos (test_euler.py: contacto aislado
    y caso calculado a mano), Sod frente al Riemann exacto y la onda de
    densidad. Sod solo no basta: la prueba de mutacion (tools/mutate_hllc.py)
    muestra que no detecta un error en el flujo de energia."""
    def run(n):
        U0, d = cases.smooth_state(n)
        dt, nsteps = time_grid(U0, 0.1, d, d, cfl=0.3)
        return np.asarray(simulate_jit(U0, dt, nsteps, d, d, limiter="vanalbada", scheme="split"))

    def restrict(U):
        return 0.25 * (U[:, 0::2, 0::2] + U[:, 1::2, 0::2] + U[:, 0::2, 1::2] + U[:, 1::2, 1::2])

    U = {n: run(n) for n in (16, 32, 64, 128)}
    e = [np.mean(np.abs(U[n] - restrict(U[2 * n]))) for n in (16, 32, 64)]
    orders = np.log2(np.array(e[:-1]) / np.array(e[1:]))
    print(f"autoconvergencia: errores {e}, ordenes {orders}")
    assert orders[-1] > 1.8, f"errores={e}, ordenes={orders}"
