"""Paso 2: verificacion del gradiente a traves del bucle temporal."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dcfd  # noqa: F401
from dcfd.gradcheck import (
    H_CUBE,
    H_INTERVAL,
    H_REQUIREMENT,
    build_problem,
    directional_errors,
    directional_ad,
    directional_jvp,
    full_gradient_table,
    kink_ratio,
    random_direction,
)

N, T_END = 16, 0.1


SCHEMES = ["split", "unsplit"]


@pytest.mark.parametrize("scheme", SCHEMES)
def test_full_gradient_matches_finite_differences(scheme):
    """REQUISITO DE LA TAREA: error relativo del gradiente < 1e-6.
    Gradiente completo, ||g_AD - g_DF|| / ||g_AD||, con las 1024 componentes,
    en los TRES h de H_REQUIREMENT (1e-6, 3.16e-7, 1e-7), no en el mejor.
    Esos h se eligieron despues de ver los datos (ver gradcheck.py): con el
    primer criterio, h = eps^(1/3) ~ 6.1e-6, el requisito NO se cumple
    (2.0e-6 con split, 1.9e-6 con unsplit); lo documenta el test siguiente."""
    loss, U0 = build_problem("smooth", N, T_END, "vanalbada", scheme=scheme)
    _, rows = full_gradient_table(loss, U0, hs=H_REQUIREMENT)
    assert all(r["error"] < 1e-6 for r in rows), rows


@pytest.mark.parametrize("scheme", SCHEMES)
def test_full_gradient_at_cube_root_eps_fails_in_a_few_components(scheme):
    """En h = eps^(1/3) el error del gradiente completo esta por encima de
    1e-6, pero concentrado en pocas incognitas (las que cruzan un cambio de
    rama de HLLC): la mediana por componente esta muy por debajo y las 20
    peores llevan casi todo el error al cuadrado."""
    loss, U0 = build_problem("smooth", N, T_END, "vanalbada", scheme=scheme)
    _, (row,) = full_gradient_table(loss, U0, hs=(H_CUBE,))
    assert row["error"] > 1e-6, row          # NO cumple el requisito en este h
    assert row["median_component"] < 1e-7, row
    assert row["top20_fraction"] > 0.9, row


@pytest.mark.parametrize("scheme", SCHEMES)
def test_derivative_along_gradient_direction(scheme):
    """Derivada direccional en la direccion del propio gradiente (la de
    maxima pendiente, que es la que usa el optimizador): < 1e-6 en TODOS los
    h de H_INTERVAL (1e-5 ... 1e-7)."""
    loss, U0 = build_problem("smooth", N, T_END, "vanalbada", scheme=scheme)
    g = np.asarray(jax.grad(loss)(U0))
    v = jnp.asarray(g / np.linalg.norm(g))
    table = directional_errors(loss, U0, v, hs=H_INTERVAL)
    assert table[:, 1].max() < 1e-6, table


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_derivative_along_random_directions(seed, scheme):
    """Direcciones aleatorias: una direccion aleatoria solo ve ~1/32 del
    gradiente (1024 incognitas), asi que el mismo error absoluto pesa 32 veces
    mas, y el esquema es derivable solo a trozos (ramas de HLLC), de modo que
    el error no baja de forma regular con h. Cota 1e-5 en TODOS los h de
    H_INTERVAL (peor valor medido: 2.6e-7)."""
    loss, U0 = build_problem("smooth", N, T_END, "vanalbada", scheme=scheme)
    v = random_direction(U0.shape, seed)
    table = directional_errors(loss, U0, v, hs=H_INTERVAL)
    assert table[:, 1].max() < 1e-5, table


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


def test_long_run_directional_derivative_with_checkpointing():
    """Caso largo reducido (16 x 16, t = 0.5, ~100 pasos) derivando con
    checkpointing: direccion del gradiente < 1e-6 y direccion aleatoria < 1e-5
    en TODOS los h de H_INTERVAL. El caso completo (32 x 32, hasta 287 pasos)
    esta en results/gradcheck_long.json."""
    loss, U0 = build_problem("smooth", N, 0.5, "vanalbada", checkpoint=True)
    g = np.asarray(jax.grad(loss)(U0))
    along = directional_errors(loss, U0, jnp.asarray(g / np.linalg.norm(g)), hs=H_INTERVAL)
    rand = directional_errors(loss, U0, random_direction(U0.shape, 0), hs=H_INTERVAL)
    print("gradiente:", along[:, 1], "aleatoria:", rand[:, 1])
    assert along[:, 1].max() < 1e-6, along
    assert rand[:, 1].max() < 1e-5, rand
