"""Paso 2: verificacion del gradiente a traves del bucle temporal."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dcfd  # noqa: F401
from dcfd.gradcheck import (
    build_problem,
    directional_ad,
    directional_jvp,
    full_gradient_error,
    gradient_check,
    kink_ratio,
    random_direction,
)

N, T_END = 16, 0.1


SCHEMES = ["split", "unsplit"]


@pytest.mark.parametrize("scheme", SCHEMES)
def test_full_gradient_matches_finite_differences(scheme):
    """REQUISITO DE LA TAREA: error relativo del gradiente < 1e-6.
    Gradiente completo: ||g_AD - g_DF|| / ||g_AD||, con las 1024 componentes."""
    loss, U0 = build_problem("smooth", N, T_END, "vanalbada", scheme=scheme)
    err, _ = full_gradient_error(loss, U0)
    assert err < 1e-6, err


@pytest.mark.parametrize("scheme", SCHEMES)
def test_derivative_along_gradient_direction(scheme):
    """Derivada direccional en la direccion del propio gradiente (la de
    maxima pendiente, que es la que usa el optimizador)."""
    loss, U0 = build_problem("smooth", N, T_END, "vanalbada", scheme=scheme)
    g = np.asarray(jax.grad(loss)(U0))
    v = jnp.asarray(g / np.linalg.norm(g))
    ad, table = gradient_check(loss, U0, v)
    assert table[:, 2].min() < 1e-6, f"ad={ad}\n{table}"


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_derivative_along_random_directions(seed, scheme):
    """Direcciones aleatorias: prueba mas dura. Una direccion aleatoria solo
    ve ~1/32 del gradiente (1024 incognitas), asi que el mismo error absoluto
    pesa 32 veces mas; ademas el error de las diferencias finitas baja como
    O(h) y no O(h^2), porque min/max/where de HLLC hacen el esquema derivable
    solo a trozos. Estudio en el chat (solo DF): mejor error alcanzable entre
    1e-9 y ~6e-7 segun la direccion. Cota 1e-5; los valores van al informe."""
    loss, U0 = build_problem("smooth", N, T_END, "vanalbada", scheme=scheme)
    v = random_direction(U0.shape, seed)
    ad, table = gradient_check(loss, U0, v)
    assert table[:, 2].min() < 1e-5, f"ad={ad}\n{table}"


def test_reverse_mode_equals_forward_mode():
    """jax.grad (inverso) y jax.jvp (directo) son dos algoritmos distintos:
    deben dar la misma derivada direccional casi a redondeo."""
    loss, U0 = build_problem("smooth", N, T_END, "vanalbada")
    v = random_direction(U0.shape, 0)
    rev, fwd = directional_ad(loss, U0, v), directional_jvp(loss, U0, v)
    assert abs(rev - fwd) <= 1e-10 * abs(fwd)


@pytest.mark.parametrize("seed", [0, 1])
def test_tvd_limiter_is_not_differentiable_at_rest(seed):
    """Con el gas en reposo las pendientes son exactamente 0 y van Leer esta
    sobre su pico: las derivadas hacia delante y hacia atras NO coinciden al
    reducir h. Con van Albada si coinciden (la diferencia cae como O(h)).
    Solo usa diferencias finitas: no depende de la diferenciacion automatica."""
    loss_vl, U0 = build_problem("rest", N, T_END, "vanleer")
    loss_va, _ = build_problem("rest", N, T_END, "vanalbada")
    v = random_direction(U0.shape, seed)
    assert kink_ratio(loss_vl, U0, v, 1e-6) > 1e-2
    r5, r6 = kink_ratio(loss_va, U0, v, 1e-5), kink_ratio(loss_va, U0, v, 1e-6)
    assert r6 < 1e-3 and r6 < 0.2 * r5
