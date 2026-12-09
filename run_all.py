"""Regenera todos los resultados y figuras del informe.

    python run_all.py                  calcula todo y dibuja (~57 min)
    python run_all.py cost convergence solo esas partes
    python run_all.py gradiente        solo las partes de ese grupo
    python run_all.py --solo-figuras   redibuja a partir de los datos guardados
                                       en results/ sin recalcular nada
    python run_all.py --lista          grupos, partes y ficheros que genera cada una

Cada parte tiene dos funciones: compute_<parte>() hace las simulaciones y
guarda los numeros en results/ (JSON o txt); plot_<parte>() solo lee esos
ficheros y dibuja. Asi una figura se puede retocar sin repetir el calculo.
(sod y pulse son tan rapidas que se calculan al dibujar.)

Grupos y tiempos medidos (ejecucion completa del 2026-12-05, 3424 s):
    validacion     sod 2 s, convergence 46 s, pulse 3 s, toro123 13 s
    gradiente      gradcheck 215 s, gradcheck_limiters 187 s, gradcheck_eps 93 s,
                   gradcheck_long 86 s
    coste          cost 267 s, cost_segment 676 s (solo Linux; enchufado)
    optimizacion   opt_params 455 s, opt_field 451 s, opt_hessian 88 s
                   (necesita opt_field.json), opt_lbfgs 646 s, cfl_history 194 s
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

import dcfd  # noqa: F401
from dcfd import cases
from dcfd.solver import cfl_number, simulate_jit, time_grid

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

# mismos colores en todas las figuras (y en el notebook)
COL = {"exacta": "k", "vanalbada": "C0", "vanleer": "C1", "minmod": "C2",
       "forward": "C7", "grad": "C3", "grad_ckpt": "C0", "reg": "C4"}
LIMITER_NAME = {"vanalbada": "van Albada", "vanleer": "van Leer", "minmod": "minmod"}


# Con --sufijo=_rerun los ficheros que se leen y escriben con _load, _dump y
# _save llevan ese sufijo antes de la extension (pulso_debil_rerun.json): sirve para
# repetir una parte desde cero sin pisar los resultados guardados. Lo usan todas
# las partes del grupo pulso; las partes de la base que escriben txt no.
SUFFIX = ""


def _path(name):
    stem, dot, ext = name.rpartition(".")
    return OUT / f"{stem}{SUFFIX}{dot}{ext}"


def _load(name):
    return json.loads(_path(name).read_text())


def _dump(name, data):
    _path(name).write_text(json.dumps(data, indent=1))


def _plain_log_xticks(ax, values):
    """Eje x logaritmico con una etiqueta por valor medido, sin etiquetas
    intermedias (que son las que se pisaban)."""
    ax.set_xticks(list(values))
    ax.set_xticklabels([str(int(v)) for v in values])
    ax.xaxis.set_minor_formatter(NullFormatter())


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(_path(name), dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------------ Sod
SOD_NS = (100, 200, 400)
SOD_LIMITERS = ("vanleer", "vanalbada", "minmod")


def compute_sod():
    """Errores L1 de Sod frente al Riemann exacto y rebase (cuanto se sale la
    solucion numerica del intervalo de la exacta) con los tres limitadores. La
    figura se calcula al dibujar."""
    rows = []
    for n in SOD_NS:
        ref = None
        for lim in SOD_LIMITERS:
            _, Wn, We, cfl_end = cases.run_sod(n, limiter=lim)
            e = np.mean(np.abs(Wn - We), axis=1)
            ref = e if lim == "vanleer" else ref
            over = np.maximum(Wn.max(axis=1) - We.max(axis=1), 0.0)     # por encima del maximo exacto
            under = np.maximum(We.min(axis=1) - Wn.min(axis=1), 0.0)    # por debajo del minimo exacto
            rows.append(dict(n=n, limiter=lim, cfl_final=cfl_end,
                             l1=dict(zip(("rho", "u", "p"), e.tolist())),
                             l1_over_vanleer=dict(zip(("rho", "u", "p"), (e / ref).tolist())),
                             overshoot=dict(zip(("rho", "u", "p"), over.tolist())),
                             undershoot=dict(zip(("rho", "u", "p"), under.tolist()))))
            print(f"   N = {n:3d}, {lim:9s}: L1 rho {e[0]:.3e}, u {e[1]:.3e}, p {e[2]:.3e} "
                  f"({e[0] / ref[0] - 1:+.1%}, {e[1] / ref[1] - 1:+.1%}, {e[2] / ref[2] - 1:+.1%} sobre van Leer); "
                  f"rebase de rho {max(over[0], under[0]):.1e}, de u {max(over[1], under[1]):.1e}")
    _dump("sod.json", dict(t_end=0.2, scheme="split", cfl=0.2, rows=rows))


def plot_sod():
    x, Wn, We, _ = cases.run_sod(200)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    names = (r"densidad $\rho$", "velocidad $u$", "presión $p$")
    for ax, num, ex, name in zip(axes, Wn, We, names):
        ax.plot(x, ex, "-", color=COL["exacta"], lw=1, label="exacta")
        ax.plot(x, num, "o", ms=2.5, color=COL["vanleer"], label="MUSCL-HLLC (van Leer), N = 200")
        ax.set_xlabel("$x$")
        ax.set_ylabel(name)
        ax.set_title(name)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Tubo de Sod, $t = 0{,}2$")
    _save(fig, "sod.png")


# --------------------------------------------------------------- convergencia
CONV_LIMITERS = ("vanalbada", "vanleer", "minmod")
CONV_NS = (16, 32, 64, 128)


def compute_convergence():
    for lim in CONV_LIMITERS:
        e = [cases.run_density_wave(n, limiter=lim) for n in CONV_NS]
        np.savetxt(OUT / f"convergence_{lim}.txt", np.c_[CONV_NS, e], header="N  error_L1_rho")


def plot_convergence():
    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    for lim in CONV_LIMITERS:
        ns, e = np.loadtxt(OUT / f"convergence_{lim}.txt", unpack=True)
        order = np.log2(e[-2] / e[-1])
        ax.loglog(ns, e, "o-", color=COL[lim],
                  label=f"{LIMITER_NAME[lim]} (orden {order:.2f} entre {int(ns[-2])} y {int(ns[-1])})")
    ax.loglog(ns, 2.0 * ns**-2.0, "--", color=COL["exacta"], lw=1, label=r"pendiente $N^{-2}$")
    _plain_log_xticks(ax, ns)
    ax.set_xlabel("$N$ (celdas por lado)")
    ax.set_ylabel(r"error $L_1$ en $\rho$")
    ax.set_title("Onda de densidad suave, $t = 1$")
    ax.legend(frameon=False, fontsize=8)
    _save(fig, "convergence.png")


# ---------------------------------------------------------------------- pulso
def compute_pulse():
    pass  # rapido: se calcula al dibujar


def plot_pulse():
    n = 128
    U0, d = cases.pressure_pulse(n)
    dt, nsteps = time_grid(U0, 0.2, d, d, cfl=0.3)
    U = simulate_jit(U0, dt, nsteps, d, d, limiter="vanleer")
    fig, ax = plt.subplots(figsize=(4.4, 3.6))
    im = ax.imshow(np.asarray(U[0]).T, origin="lower", extent=(0, 1, 0, 1), cmap="viridis")
    fig.colorbar(im, ax=ax, label=r"densidad $\rho$")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_title("Pulso de presión 2D, $t = 0{,}2$\nMUSCL-HLLC, limitador de van Leer", fontsize=10)
    _save(fig, "pulse.png")


# ------------------------------------------------------------------ gradiente
GRAD_N, GRAD_T = 16, 0.1
VAR_NAME = ("rho", "rho u", "rho v", "E")


def _branch_summary(loss, U0, scheme, g, hs):
    """Distancia de cada incognita al cambio de rama de HLLC mas cercano
    (dcfd.branches) y su relacion con el error de las diferencias finitas en
    h = eps^(1/3)."""
    from dcfd import branches
    from dcfd.gradcheck import H_CUBE, fd_gradient
    from dcfd.solver import time_grid

    d = 1.0 / GRAD_N
    dt, nsteps = time_grid(U0, GRAD_T, d, d, cfl=0.3)
    dist, where = branches.branch_distances(U0, dt, nsteps, d, d, scheme=scheme)
    absd = np.abs(dist)
    err = np.abs(fd_gradient(loss, U0, H_CUBE) - g)
    inside = absd < H_CUBE
    worst = [np.unravel_index(k, err.shape) for k in np.argsort(err.ravel())[::-1][:5]]
    return dict(
        nsteps=nsteps, nearest=float(absd.min()),
        components_within=[dict(h=float(h), n=int((absd < h).sum())) for h in hs],
        nearest_kind_count={branches.KINDS[k]: int((where[..., 2] == k).sum())
                            for k in range(len(branches.KINDS))},
        n_within_cube=int(inside.sum()),
        error2_fraction_within_cube=float((err[inside] ** 2).sum() / (err ** 2).sum()),
        median_error_within_cube=float(np.median(err[inside]) / np.linalg.norm(g)),
        median_error_rest=float(np.median(err[~inside]) / np.linalg.norm(g)),
        worst5_at_cube=[dict(
            component=f"{VAR_NAME[i[0]]}[{i[1]},{i[2]}]",
            error=float(err[i] / np.linalg.norm(g)), distance=float(dist[i]),
            step=int(where[i][0]) + 1, evaluation=branches.EVALS[scheme][where[i][1]],
            kind=branches.KINDS[where[i][2]], face=[int(where[i][3]), int(where[i][4])])
            for i in worst])


def compute_gradcheck():
    """Gradiente AD frente a diferencias finitas centradas (16 x 16, t = 0.1):
    derivada direccional en funcion de h (direccion aleatoria, split) para los
    tres limitadores y los dos estados; gradiente completo por h (van Albada,
    estado suave, split y unsplit) con las medidas complementarias; derivada a
    lo largo del gradiente; y cambios de rama de HLLC. Ningun "mejor h": el
    requisito se mira en los h de gradcheck.H_REQUIREMENT."""
    import jax
    import jax.numpy as jnp
    from dcfd.gradcheck import (H_CUBE, H_INTERVAL, H_REQUIREMENT, H_SQRT, H_TABLE,
                                build_problem, directional_errors, full_gradient_table,
                                gradient_check, random_direction)

    lines = ["# estado limitador h df_centrada error_relativo  (ad en la cabecera de cada bloque)"]
    data = dict(n=GRAD_N, t_end=GRAD_T, scheme="split",
                criterion=dict(h_requirement=list(H_REQUIREMENT), h_cube=H_CUBE, h_sqrt=H_SQRT,
                               note="h_requirement elegidos despues de ver los datos; "
                                    "en h_cube (primer criterio) el requisito no se cumple"),
                directional={}, full={}, gradient_direction={}, branches={})
    for state in ("smooth", "rest"):
        data["directional"][state] = {}
        for lim in ("vanalbada", "vanleer", "minmod"):
            loss, U0 = build_problem(state, GRAD_N, GRAD_T, lim, scheme="split")
            v = random_direction(U0.shape, 0)
            ad, table = gradient_check(loss, U0, v)
            data["directional"][state][lim] = dict(ad=ad, table=table.tolist())
            lines.append(f"# {state} {lim} ad={ad:.12e}")
            lines += [f"{state} {lim} {h:.3e} {fd:.12e} {err:.3e}" for h, fd, err in table]
    for scheme in ("split", "unsplit"):
        loss, U0 = build_problem("smooth", GRAD_N, GRAD_T, "vanalbada", scheme=scheme)
        g, rows = full_gradient_table(loss, U0, hs=H_TABLE)
        by_h = {r["h"]: r["error"] for r in rows}
        data["full"][scheme] = dict(
            norm=float(np.linalg.norm(g)), table=rows,
            requirement_errors=[by_h[h] for h in H_REQUIREMENT],
            requirement_max=max(by_h[h] for h in H_REQUIREMENT),
            error_at_cube=by_h[H_CUBE])
        lines.append(f"# gradiente_completo smooth vanalbada {scheme} norma={np.linalg.norm(g):.6e}"
                     "  columnas: h error mediana_por_componente fraccion_componentes_ok top20")
        lines += [f"completo {scheme} {r['h']:.3e} {r['error']:.3e} {r['median_component']:.3e} "
                  f"{r['frac_components']:.4f} {r['top20_fraction']:.4f}" for r in rows]
        v = jnp.asarray(g / np.linalg.norm(g))
        data["gradient_direction"][scheme] = directional_errors(loss, U0, v, hs=H_TABLE).tolist()
        data["branches"][scheme] = _branch_summary(loss, U0, scheme, g, H_TABLE)
    (OUT / "gradcheck.txt").write_text("\n".join(lines) + "\n")
    _dump("gradcheck.json", data)


def plot_gradcheck():
    data = _load("gradcheck.json")
    crit = data["criterion"]
    titles = {"smooth": "Estado suave", "rest": "Gas en reposo + pulso de presión"}
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 3.9))
    for ax, state in zip(axes, ("smooth", "rest")):
        for lim, r in data["directional"][state].items():
            table = np.array(r["table"])
            ax.loglog(table[:, 0], np.maximum(table[:, 2], 1e-16), "o-", ms=3,
                      color=COL[lim], label=LIMITER_NAME[lim])
        ax.set_xlabel("paso de las diferencias finitas, $h$")
        ax.set_ylabel("error relativo de la derivada direccional")
        ax.set_title(titles[state] + " (dirección aleatoria)", fontsize=10)
    axes[1].legend(frameon=False, fontsize=8)
    ax = axes[2]
    for scheme, color in (("split", COL["vanalbada"]), ("unsplit", COL["forward"])):
        rows = data["full"][scheme]["table"]
        ax.loglog([r["h"] for r in rows], [r["error"] for r in rows], "o-", ms=3,
                  color=color, label=f"gradiente completo, {scheme}")
    ax.axvspan(min(crit["h_requirement"]), max(crit["h_requirement"]), color="0.9",
               label="$h$ donde se exige el requisito")
    ax.axvline(crit["h_cube"], color=COL["grad"], ls=":", lw=1, label=r"$h = \varepsilon^{1/3}$ (no cumple)")
    ax.axhline(1e-6, color=COL["exacta"], ls="--", lw=1, label=r"requisito $10^{-6}$")
    ax.set_xlabel("paso de las diferencias finitas, $h$")
    ax.set_ylabel(r"$\|g_{AD} - g_{DF}\| / \|g_{AD}\|$")
    ax.set_title("Estado suave, van Albada: gradiente completo", fontsize=10)
    ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Gradiente automático frente a diferencias finitas centradas")
    _save(fig, "gradcheck.png")


def compute_gradcheck_limiters():
    """Gradiente COMPLETO (no direccional) frente a diferencias finitas con los
    tres limitadores en los dos estados (suave y gas en reposo + pulso), split,
    en los h del requisito y en eps^(1/3). Solo mide: el requisito de la tarea
    se exige con van Albada en el estado suave (compute_gradcheck)."""
    from dcfd.gradcheck import H_CUBE, H_REQUIREMENT, build_problem, full_gradient_table

    out = dict(n=GRAD_N, t_end=GRAD_T, scheme="split", h_requirement=list(H_REQUIREMENT),
               h_cube=H_CUBE, states={})
    for state in ("smooth", "rest"):
        out["states"][state] = {}
        for lim in ("vanalbada", "vanleer", "minmod"):
            loss, U0 = build_problem(state, GRAD_N, GRAD_T, lim, scheme="split")
            g, rows = full_gradient_table(loss, U0, hs=H_REQUIREMENT + (H_CUBE,))
            errs = [r["error"] for r in rows[:len(H_REQUIREMENT)]]
            out["states"][state][lim] = dict(
                norm=float(np.linalg.norm(g)), table=rows, requirement_errors=errs,
                requirement_max=max(errs), meets_requirement=bool(max(errs) < 1e-6),
                error_at_cube=rows[-1]["error"])
    _dump("gradcheck_limiters.json", out)


def plot_gradcheck_limiters():
    pass  # sin figura: es una tabla


def compute_gradcheck_eps():
    """Van Albada con el gas en reposo: error del gradiente completo frente a
    h para tres valores de eps (1e-6, 1e-8 = el del codigo, 1e-10). Comprueba
    que el fallo en h = 1e-6 es truncamiento O(h^2) con constante ~ 1 / eps y
    no un cambio de rama. Solo mide: registra limitadores temporales con otro
    eps, sin tocar el del solver."""
    from dcfd import euler
    from dcfd.gradcheck import build_problem, full_gradient_table

    hs = [float(h) for h in 10.0 ** np.arange(-4.0, -7.25, -0.5)]
    out = dict(n=GRAD_N, t_end=GRAD_T, scheme="split", state="rest", hs=hs, eps={})
    for eps in (1e-6, 1e-8, 1e-10):
        name = f"vanalbada_eps{eps:.0e}"
        euler.LIMITERS[name] = lambda a, b, eps=eps: euler.vanalbada(a, b, eps=eps)
        try:
            loss, U0 = build_problem("rest", GRAD_N, GRAD_T, name, scheme="split")
            g, rows = full_gradient_table(loss, U0, hs=hs)
        finally:
            del euler.LIMITERS[name]
        errs = [r["error"] for r in rows]
        slopes = [float(np.log(errs[i - 1] / errs[i]) / np.log(hs[i - 1] / hs[i]))
                  for i in range(1, len(hs))]
        out["eps"][f"{eps:.0e}"] = dict(norm=float(np.linalg.norm(g)), table=rows,
                                         slopes=slopes)
    _dump("gradcheck_eps.json", out)


def plot_gradcheck_eps():
    pass  # sin figura: es una tabla


LONG_N, LONG_TIMES = 32, (0.25, 0.5, 0.75)


def _neighbor_jump(U, k):
    """Mayor salto de la primitiva k entre celdas vecinas, dividido por su rango."""
    from dcfd.euler import cons_to_prim

    f = np.asarray(cons_to_prim(U))[k]
    return float(max(np.abs(f - np.roll(f, 1, 0)).max(), np.abs(f - np.roll(f, 1, 1)).max())
                 / (f.max() - f.min()))


def compute_gradcheck_long():
    """Caso largo: derivada direccional a 32 x 32 con ~100-300 pasos, con y sin
    checkpointing, en todos los h de H_INTERVAL, y numero de cambios de rama de
    HLLC que cruza cada diferencia finita. Antes se mide si el estado sigue
    siendo suave: cociente del salto maximo entre celdas vecinas al pasar de
    n a 2n (2 si el campo esta resuelto; hacia 1 si se ha formado un frente)."""
    import jax
    import jax.numpy as jnp
    from dcfd import branches
    from dcfd.gradcheck import H_INTERVAL, build_problem, fd_central, random_direction

    out = dict(n=LONG_N, limiter="vanalbada", scheme="split", hs=list(H_INTERVAL), cases=[])
    for t_end in LONG_TIMES:
        smooth = {}
        for n in (LONG_N, 2 * LONG_N):
            U0, d = cases.smooth_state(n)
            dt, nsteps = time_grid(U0, t_end, d, d, cfl=0.3)
            U = simulate_jit(U0, dt, nsteps, d, d, limiter="vanalbada", scheme="split")
            smooth[n] = dict(rho=_neighbor_jump(U, 0), p=_neighbor_jump(U, 3), nsteps=nsteps,
                             cfl_final=float(cfl_number(U, dt, d, d)))
        loss, U0 = build_problem("smooth", LONG_N, t_end, "vanalbada", scheme="split")
        loss_ck, _ = build_problem("smooth", LONG_N, t_end, "vanalbada", scheme="split",
                                   checkpoint=True)
        g = np.asarray(jax.grad(loss)(U0))
        g_ck = np.asarray(jax.grad(loss_ck)(U0))
        d = 1.0 / LONG_N
        dt, nsteps = time_grid(U0, t_end, d, d, cfl=0.3)
        case = dict(
            t_end=t_end, nsteps=nsteps, cfl_final=smooth[LONG_N]["cfl_final"],
            jump_rho=smooth[LONG_N]["rho"], jump_p=smooth[LONG_N]["p"],
            jump_ratio_rho=smooth[LONG_N]["rho"] / smooth[2 * LONG_N]["rho"],
            jump_ratio_p=smooth[LONG_N]["p"] / smooth[2 * LONG_N]["p"],
            grad_norm=float(np.linalg.norm(g)),
            checkpoint_vs_plain=float(np.abs(g_ck - g).max() / np.abs(g).max()),
            directions={})
        for name, v in (("gradient", jnp.asarray(g / np.linalg.norm(g))),
                        ("random", random_direction(U0.shape, 0))):
            ad = float(np.vdot(g, np.asarray(v)))
            ad_ck = float(np.vdot(g_ck, np.asarray(v)))
            dist = branches.branches_along(U0, v, dt, nsteps, d, d)
            rows = []
            for h in H_INTERVAL:
                fd = fd_central(loss, U0, v, h)
                rows.append(dict(h=h, error=abs(fd - ad) / abs(ad),
                                 error_checkpoint=abs(fd - ad_ck) / abs(ad_ck),
                                 branches_crossed=int(np.searchsorted(dist, h))))
            case["directions"][name] = dict(ad=ad, n_indicators=int(dist.size),
                                            nearest_branch=float(dist[0]), table=rows)
        out["cases"].append(case)
    _dump("gradcheck_long.json", out)


def plot_gradcheck_long():
    pass  # sin figura: es una tabla


# ---------------------------------------------------------------------- coste
COST_N = 64
COST_STEPS = (32, 64, 128, 256)          # los tres modos
COST_STEPS_CKPT = (512, 1024, 2048)      # sin "grad": no cabria en memoria


def _cost_measurable(part):
    """Fuera de Linux no hay /proc/self/status: se avisa y se salta la medida
    (la figura se dibuja con el JSON guardado en results/)."""
    from dcfd.cost import memory_available

    if memory_available():
        return True
    print(f"AVISO: la medida de memoria (VmHWM) solo existe en Linux; se salta "
          f"el calculo de '{part}' y se usa el fichero guardado en results/.")
    return False


def compute_cost():
    """Memoria y tiempo del gradiente con y sin checkpointing (malla 64^2).
    Lanza un proceso nuevo por cada medida. Tarda ~4,5 min."""
    from dcfd.cost import run_matrix

    if not _cost_measurable("cost"):
        return
    data = run_matrix(n=COST_N, steps=COST_STEPS)
    data += run_matrix(n=COST_N, steps=COST_STEPS_CKPT, modes=("forward", "grad_ckpt"))
    _dump("cost.json", data)


# tamano del tramo del checkpointing. El ultimo de cada lista es el tramo por
# defecto ANTERIOR, round(sqrt(nsteps)), escrito de forma explicita: con None se
# mediria el tramo por defecto actual (sqrt(nsteps / 157) = 1, 3 y 4), que ya
# esta en la lista, y se perderia la comparacion con el anterior.
COST_SEGMENTS = {256: (1, 2, 4, 8, 16), 1024: (2, 3, 8, 16, 32), 2048: (2, 4, 8, 16, 45)}


def compute_cost_segment():
    """Memoria y tiempo del gradiente con checkpointing en funcion del tamano
    del tramo interior (malla 64^2). Un proceso por medida. Tarda ~11 min."""
    from dcfd.cost import run_one
    from dcfd.solver import split_steps

    if not _cost_measurable("cost_segment"):
        return
    data = []
    for nsteps, segments in COST_SEGMENTS.items():
        for n_inner in segments:
            r = run_one("grad_ckpt", COST_N, nsteps, n_inner)
            n_outer, n_in, rest = split_steps(nsteps, n_inner)
            r.update(n_inner=n_in, n_outer=n_outer, rest=rest,
                     default_segment=n_in == split_steps(nsteps)[1],
                     previous_default_segment=n_in == int(round(nsteps ** 0.5)))
            data.append(r)
            print(f"   {nsteps} pasos, tramo {n_in}: {r['t_run']:.2f} s, "
                  f"anadida {r['run_peak_mb'] - r['rss_before_runs_mb']:.0f} MB", flush=True)
    _dump("cost_segment.json", data)


def plot_cost():
    from dcfd.cost import MODES

    data = _load("cost.json")
    labels = {"forward": "simulación directa", "grad": "gradiente",
              "grad_ckpt": "gradiente + checkpointing"}
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(14.5, 4.0))
    all_steps = sorted({r["nsteps"] for r in data})
    for mode in MODES:
        rows = sorted((r for r in data if r["mode"] == mode), key=lambda r: r["nsteps"])
        steps = np.array([r["nsteps"] for r in rows])
        a1.loglog(steps, [r["peak_mb"] for r in rows], "o-", color=COL[mode], label=labels[mode])
        if mode != "forward":
            extra = np.array([r["run_peak_mb"] - r["rss_before_runs_mb"] for r in rows])
            a2.loglog(steps, extra, "o-", color=COL[mode], label=labels[mode])
            if mode == "grad":  # referencia lineal solo para el gradiente normal
                a2.loglog(steps, extra[0] * steps / steps[0], ":", color=COL[mode], lw=1,
                          label=r"$\propto n$")
        a3.loglog(steps, [r["t_run"] for r in rows], "o-", color=COL[mode], label=labels[mode])
    a1.set_ylabel("memoria pico del proceso, VmHWM (MB)")
    a1.set_title("Memoria pico (incluye compilación)")
    a2.set_ylabel("memoria añadida al ejecutar (MB)")
    a2.set_title("Memoria añadida por una llamada ya compilada")
    a3.set_ylabel("tiempo por llamada, sin compilación (s)")
    a3.set_title("Tiempo")
    a1.set_ylim(top=3e4)  # hueco para la leyenda encima de las curvas
    for ax in (a1, a2, a3):
        _plain_log_xticks(ax, all_steps)
        ax.set_xlabel("número de pasos de tiempo, $n$")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"Coste del gradiente, malla {COST_N} × {COST_N}")
    _save(fig, "cost.png")


# ------------------------------------------------------------------ problema A
def compute_opt_params():
    """Problema A: recuperar los 4 parametros del pulso. Tarda ~7,5 min
    (la mayor parte, las 8 partidas en paralelo con vmap)."""
    import time
    from dcfd import optimize as opt

    lr, iters = 0.02, 400
    out = dict(lr=lr, iters=iters, phys_true=list(opt.PHYS_TRUE),
               phys_start=list(opt.PHYS_START), tol=opt.TOL_CONVERGED, runs={})
    for lim in ("vanalbada", "vanleer"):
        P = opt.make_problem_a(limiter=lim)
        g, table = opt.gradient_table(P["loss"], P["theta_ref"])
        t0 = time.perf_counter()
        r = opt.solve_a(P, P["theta_ref"], lr=lr, iters=iters)
        seconds = time.perf_counter() - t0   # tiempo de pared, compilacion incluida
        err = np.abs(r["theta_hist"] - np.asarray(P["theta_true"])).max(axis=1)
        inside = err < opt.TOL_CONVERGED
        out["runs"][lim] = dict(
            n=P["n"], nsteps=P["nsteps"], dt=P["dt"],
            gradcheck=[list(map(float, row)) for row in table], grad_ad=g.tolist(),
            loss=r["loss"].tolist(), theta_hist=r["theta_hist"].tolist(),
            phys_final=np.asarray(opt.to_phys(r["theta"])).tolist(),
            scaled_error_final=float(err[-1]),
            converged=bool(opt.converged(r["theta"], P["theta_true"])), seconds=seconds,
            # primera iteracion a partir de la cual el error no vuelve a pasar del 1 %
            iter_within_tol=int(len(err) - np.argmin(inside[::-1])) if inside[-1] else None,
            cfl_final=opt.final_cfl(P, r["theta"]))
    _dump("opt_params.json", out)

    seeds = list(range(8))
    P = opt.make_problem_a(checkpoint=True)
    starts = opt.sample_starts(seeds)
    t0 = time.perf_counter()
    m = opt.solve_a_multistart(P, starts, lr=lr, iters=iters)
    seconds = time.perf_counter() - t0       # tiempo de pared, compilacion incluida
    ok = opt.converged(m["theta"], P["theta_true"])
    multi = dict(lr=lr, iters=iters, seeds=seeds, box=[list(b) for b in opt.BOX],
                 n_converged=int(ok.sum()), converged=ok.tolist(), seconds=seconds,
                 phys_start=np.asarray(opt.to_phys(starts)).tolist(),
                 phys_final=np.asarray(opt.to_phys(m["theta"])).tolist(),
                 scaled_error_final=np.abs(m["theta"] - np.asarray(P["theta_true"])).max(axis=1).tolist(),
                 cfl_final=[opt.final_cfl(P, t) for t in m["theta"]],
                 loss=m["loss"].tolist(), theta_hist=m["theta_hist"].tolist())
    _dump("opt_multistart.json", multi)


def plot_opt_params():
    from dcfd import optimize as opt

    out, multi = _load("opt_params.json"), _load("opt_multistart.json")
    iters = out["iters"]
    theta_true = np.asarray(opt.to_theta(out["phys_true"]))
    it = np.arange(iters + 1)
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13.5, 3.9))
    floor = 1e-20  # la perdida llega a redondeo: se recorta para la escala log
    for lim, style in (("vanalbada", "-"), ("vanleer", "--")):
        a1.semilogy(it, np.maximum(out["runs"][lim]["loss"], floor), style,
                    color=COL[lim], label=LIMITER_NAME[lim])
    a1.set_xlabel("iteración de Adam")
    a1.set_ylabel("pérdida normalizada (1 en la partida)")
    a1.set_title("Pérdida, partida nominal")
    a1.legend(frameon=False)
    hist = np.asarray(opt.to_phys(np.asarray(out["runs"]["vanalbada"]["theta_hist"])))
    for k, name in enumerate(("amplitud $a$", "$x_0$", "$y_0$", "anchura $w$")):
        a2.plot(it, hist[:, k] / out["phys_true"][k], label=name)
    a2.axhline(1.0, color=COL["exacta"], lw=0.8, ls=":")
    a2.set_xlabel("iteración de Adam")
    a2.set_ylabel("parámetro / valor verdadero")
    a2.set_title("Historial de parámetros (van Albada)")
    a2.legend(frameon=False, ncol=2)
    hist_m = np.asarray(multi["theta_hist"])
    for k, seed in enumerate(multi["seeds"]):
        e = np.abs(hist_m[k] - theta_true).max(axis=1)
        a3.semilogy(it, np.maximum(e, 1e-12), lw=1, label=f"semilla {seed}")
    a3.axhline(out["tol"], color=COL["exacta"], lw=0.8, ls="--", label="criterio 1 %")
    a3.set_xlabel("iteración de Adam")
    a3.set_ylabel("error máximo de los parámetros escalados")
    a3.set_title(f"{len(multi['seeds'])} partidas (vmap): convergen {multi['n_converged']}")
    a3.legend(frameon=False, fontsize=7, ncol=2)
    _save(fig, "opt_params.png")


# ------------------------------------------------------------------ problema B
def compute_opt_field():
    """Problema B: recuperar la densidad inicial completa (1024 incognitas).
    Tambien mide el coste del gradiente en A y en B y, aparte, una unica
    ejecucion con penalizacion de suavidad. Adam con paso decreciente (coseno);
    las dos ejecuciones se repiten con paso constante para comparar. Tarda ~7,5 min."""
    from dcfd import optimize as opt

    lr, iters, weight = 0.01, 1000, 0.1
    P = opt.make_problem_b()
    rho_true = np.asarray(P["rho_true"])
    # paso decreciente (coseno): es la configuracion principal
    r = opt.solve_b(P, lr=lr, iters=iters)
    Preg = opt.make_problem_b(smooth_weight=weight)
    rr = opt.solve_b(Preg, lr=lr, iters=iters)
    # comparacion: las mismas dos ejecuciones con paso constante (dan saltos)
    rc = opt.solve_b(P, lr=lr, iters=iters, schedule="constant")
    rrc = opt.solve_b(Preg, lr=lr, iters=iters, schedule="constant")

    def summary(res):
        k, E = opt.error_spectrum(res["rho"] - rho_true)
        m = res["misfit"]
        return dict(misfit_final=float(m[-1]), misfit_min=float(m.min()),
                    misfit_argmin=int(m.argmin()),
                    err_l2_start=float(res["err_l2"][0]),
                    err_l2_final=float(res["err_l2"][-1]),
                    err_l2_min=float(res["err_l2"].min()),
                    err_l2_argmin=int(res["err_l2"].argmin()),
                    err_max_start=float(res["err_max"][0]),
                    err_max_final=float(res["err_max"][-1]),
                    # mayor subida de la perdida entre dos iteraciones seguidas
                    misfit_max_jump=float((m[1:] / m[:-1]).max()),
                    misfit_max_jump_iter=int((m[1:] / m[:-1]).argmax()) + 1,
                    misfit=m.tolist(), loss=res["loss"].tolist(),
                    err_l2=res["err_l2"].tolist(), err_max=res["err_max"].tolist(),
                    rho=res["rho"].tolist(), error_spectrum=E.tolist(),
                    error_fraction_k_ge_8=float(E[8:].sum() / E.sum()))

    # sensibilidad modo a modo (el espectro del hessiano va en opt_hessian)
    modes = [(1, 0), (4, 0), (8, 0), (12, 0), (16, 0), (1, 1), (8, 8), (12, 12), (16, 16)]
    out = dict(
        n=P["n"], nsteps=P["nsteps"], dt=P["dt"], lr=lr, iters=iters,
        schedule="cosine_decay_schedule(lr, iters)",
        rho_true=rho_true.tolist(), main=summary(r),
        regularized=dict(weight=weight, **summary(rr)),
        constant_lr=dict(main=summary(rc), regularized=dict(weight=weight, **summary(rrc))),
        mode_sensitivity=[dict(kx=kx, ky=ky, loss_per_energy=v)
                          for (kx, ky), v in zip(modes, opt.mode_sensitivity(P, modes))],
        cfl_final=float(cfl_number(P["final_state"](np.log(r["rho"])), P["dt"], P["d"], P["d"])))
    _dump("opt_field.json", out)

    # coste de un gradiente: 4 incognitas (A) frente a 1024 (B), misma malla y pasos
    PA = opt.make_problem_a(grid=(P["dt"], P["nsteps"]))
    PA_own = opt.make_problem_a()
    cost = []
    for name, loss, x0, prob, unknowns in (
            ("A", PA["loss"], PA["theta_ref"], PA, 4),
            ("B", P["loss"], P["q_start"], P, P["n"] ** 2),
            ("A (T = 0.2)", PA_own["loss"], PA_own["theta_ref"], PA_own, 4)):
        t, runs = opt.time_gradient(loss, x0)
        cost.append(dict(problem=name, unknowns=unknowns, n=prob["n"], nsteps=prob["nsteps"],
                         t_grad=t, t_grad_per_step=t / prob["nsteps"], runs=runs))
    _dump("opt_cost.json", cost)


def compute_opt_hessian():
    """Espectro del hessiano de la perdida del problema B en la solucion
    verdadera (H = 2 J^T J / norma) y reparto del error final de la ejecucion
    principal entre sus autovectores. Lee la densidad recuperada de
    opt_field.json (no repite la optimizacion)."""
    from dcfd import optimize as opt

    field = _load("opt_field.json")
    P = opt.make_problem_b(n=field["n"])
    assert P["nsteps"] == field["nsteps"]
    rho_true = np.asarray(P["rho_true"])
    w, V = opt.hessian_spectrum(P)
    eq = (np.log(np.array(field["main"]["rho"])) - np.log(rho_true)).ravel()  # error en q
    _, E_min = opt.error_spectrum(V[:, 0].reshape(P["n"], P["n"]))
    out = dict(
        n=P["n"], nsteps=P["nsteps"], definition="H = 2 J^T J / norm; L ~ 0.5 dq^T H dq",
        eig_max=float(w[-1]), eig_min=float(w[0]), cond=float(w[-1] / w[0]),
        low_eig_rel=opt.LOW_EIG_REL,   # umbral principal; la tabla da los tres
        low_eig_table=opt.low_eigenvalue_table(w, V, eq),
        least_visible_fraction_k_ge_8=float(E_min[8:].sum() / E_min.sum()),
        quadratic_model_loss=opt.quadratic_model(w, V, eq),
        misfit_final=field["main"]["misfit_final"],
        eigenvalues=w.tolist())

    # modelo cuadratico frente a la perdida real a lo largo del error final de
    # Adam: L(q* + s e) / (0.5 s^2 e^T H e). Control del efecto de seleccion:
    # los mismos coeficientes en los autovectores con signos al azar.
    import jax
    import jax.numpy as jnp
    from dcfd import euler

    q_true = np.log(rho_true)
    scales = [1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 0.3, 1.0]

    def ratios(problem, w_, V_, direction):
        f = jax.jit(problem["misfit_loss"])
        return [float(f(jnp.asarray(q_true + s * direction.reshape(q_true.shape))))
                / opt.quadratic_model(w_, V_, s * direction) for s in scales]

    e = eq.reshape(q_true.shape)
    rng = np.random.default_rng(0)
    coef = V.T @ eq
    control = [ratios(P, w, V, V @ (coef * rng.choice([-1.0, 1.0], coef.size))) for _ in range(3)]
    by_eps = {}
    for eps in (1e-6, 1e-10):   # el del codigo es 1e-8
        name = f"vanalbada_eps{eps:.0e}"
        euler.LIMITERS[name] = lambda a, b, eps=eps: euler.vanalbada(a, b, eps=eps)
        try:
            Pe = opt.make_problem_b(n=field["n"], limiter=name)
            we, Ve = opt.hessian_spectrum(Pe)
            by_eps[f"{eps:.0e}"] = ratios(Pe, we, Ve, eq)
        finally:
            del euler.LIMITERS[name]
    out["quadratic_scan"] = dict(
        scales=scales, error_max_abs_q=float(np.abs(e).max()), ratio=ratios(P, w, V, eq),
        ratio_random_signs=control, ratio_other_eps=by_eps,
        note="ratio = L(q* + s e) / (0.5 s^2 e^T H e); e = error final de Adam en q")

    # reparto de la perdida (sin ponderar) entre las cuatro variables conservadas
    target = np.asarray(P["final_state"](jnp.asarray(q_true)))

    def by_variable(q):
        r = np.asarray(P["final_state"](jnp.asarray(q))) - target
        part = (r ** 2).sum(axis=(1, 2))
        return (part / part.sum()).tolist()

    out["loss_fraction_by_variable"] = dict(
        variables=["rho", "rho u", "rho v", "E"],
        start=by_variable(np.zeros_like(q_true)), adam_final=by_variable(q_true + e))
    _dump("opt_hessian.json", out)


def plot_opt_hessian():
    pass  # sin figura propia: los numeros se citan en el notebook y el informe


def compute_opt_lbfgs():
    """Problema B con L-BFGS en vez de Adam (misma partida, sin regularizar,
    32 x 32): separa lo que es del optimizador de lo que es del mal
    condicionamiento. Coste real de cada ejecucion: evaluaciones de perdida +
    gradiente y tiempo de pared (comparar por iteraciones no es justo: L-BFGS
    hace una busqueda lineal). Tarda ~11 min."""
    import time
    from dcfd import optimize as opt

    def timed(fn):
        t0 = time.perf_counter()
        out = fn()
        return out, time.perf_counter() - t0

    P = opt.make_problem_b()
    Preg = opt.make_problem_b(smooth_weight=0.1)
    # compilacion: la misma funcion con 2 iteraciones (no depende de la longitud del scan)
    _, c_adam = timed(lambda: opt.solve_b(P, lr=0.01, iters=2))
    _, c_lbfgs = timed(lambda: opt.solve_b_lbfgs(P, iters=2))
    ra, t_adam = timed(lambda: opt.solve_b(P, lr=0.01, iters=1000))
    rr, t_reg = timed(lambda: opt.solve_b(Preg, lr=0.01, iters=1000))
    r1, t_l1 = timed(lambda: opt.solve_b_lbfgs(P, iters=1000))
    r, t_l3 = timed(lambda: opt.solve_b_lbfgs(P, iters=3000))
    # las 1000 primeras iteraciones de la ejecucion larga no tienen por que ser
    # identicas bit a bit a la corta (son dos programas compilados distintos):
    # se guarda cuanto difieren
    same = np.abs(r["misfit"][:1001] / r1["misfit"] - 1.0)

    def row(name, res, iters, evals, seconds, compile_s):
        return dict(run=name, iters=iters, value_and_grad_evals=int(evals),
                    monitor_forward_sims=iters + 1, seconds_total=seconds,
                    seconds_compile_estimate=compile_s,
                    misfit=float(res["misfit"][iters]), err_l2=float(res["err_l2"][iters]),
                    err_max=float(res["err_max"][iters]))

    ls = r["linesearch_steps"]
    marks = [0, 10, 50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 2500, 3000]
    _dump("opt_lbfgs.json", dict(
        n=P["n"], nsteps=P["nsteps"], iters=3000, memory=10,
        cost=[row("Adam (coseno)", ra, 1000, 1000, t_adam, c_adam),
              row("Adam + suavidad 0.1", rr, 1000, 1000, t_reg, c_adam),
              row("L-BFGS, 1000 iteraciones", r1, 1000, r1["linesearch_steps"].sum(), t_l1, c_lbfgs),
              row("L-BFGS, 3000 iteraciones", r, 3000, ls.sum(), t_l3, c_lbfgs)],
        cost_note="value_and_grad_evals: una simulacion directa y una inversa cada una. "
                  "monitor_forward_sims: simulacion extra por iteracion solo para registrar "
                  "la perdida sin regularizar (no la usa el optimizador). seconds_total "
                  "incluye compilar; seconds_compile_estimate es la misma funcion con 2 iteraciones.",
        linesearch_steps_max=int(ls.max()), linesearch_steps_mean=float(ls.mean()),
        short_vs_long_run_max_rel_diff=float(same.max()),
        short_vs_long_run_rel_diff_at_1000=float(same[-1]),
        marks=[dict(iter=k, misfit=float(r["misfit"][k]), err_l2=float(r["err_l2"][k]),
                    err_max=float(r["err_max"][k]),
                    value_and_grad_evals=int(ls[:k].sum())) for k in marks],
        misfit_max_jump=float((r["misfit"][1:] / r["misfit"][:-1]).max()),
        misfit=r["misfit"].tolist(), err_l2=r["err_l2"].tolist(), err_max=r["err_max"].tolist(),
        linesearch_steps=ls.tolist(), rho=r["rho"].tolist()))


def plot_opt_field():
    out = _load("opt_field.json")
    rho_true = np.array(out["rho_true"])
    r, rr = out["main"], out["regularized"]
    rc, rrc = out["constant_lr"]["main"], out["constant_lr"]["regularized"]
    weight = rr["weight"]
    it = np.arange(out["iters"] + 1)
    ext = (0, 1, 0, 1)

    fig, axes = plt.subplots(1, 4, figsize=(16, 3.7))
    ax = axes[0]
    ax.semilogy(it, r["misfit"], color=COL["vanalbada"], label="pérdida (estado final)")
    ax.semilogy(it, r["err_l2"], color=COL["grad"], label=r"error $L_2$ relativo de $\rho_0$")
    ax.set_xlabel("iteración de Adam")
    ax.set_ylabel("valor (adimensional)")
    ax.set_title("Pérdida y error de la densidad inicial")
    ax.legend(frameon=False, fontsize=8)
    vmin, vmax = rho_true.min(), rho_true.max()
    for ax, field, title in ((axes[1], rho_true, r"$\rho_0$ verdadera"),
                             (axes[2], np.array(r["rho"]), r"$\rho_0$ recuperada")):
        im = ax.imshow(field.T, origin="lower", extent=ext, vmin=vmin, vmax=vmax, cmap="viridis")
        fig.colorbar(im, ax=ax, fraction=0.046, label=r"densidad inicial $\rho_0$")
        ax.set_title(title)
    diff = np.array(r["rho"]) - rho_true
    lim = np.abs(diff).max()
    im = axes[3].imshow(diff.T, origin="lower", extent=ext, vmin=-lim, vmax=lim, cmap="RdBu_r")
    fig.colorbar(im, ax=axes[3], fraction=0.046, label=r"diferencia de $\rho_0$")
    axes[3].set_title("recuperada − verdadera")
    for ax in axes[1:]:
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")
    _save(fig, "opt_field.png")

    # figura aparte: una unica ejecucion con penalizacion de suavidad
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.7))
    for ax, key, title in ((axes[0], "misfit", "Pérdida (estado final)"),
                           (axes[1], "err_l2", r"Error $L_2$ relativo de $\rho_0$")):
        ax.semilogy(it, rc[key], ":", color=COL["vanalbada"], lw=1, label="sin regularizar, paso constante")
        ax.semilogy(it, rrc[key], ":", color=COL["reg"], lw=1, label="suavidad, paso constante")
        ax.semilogy(it, r[key], color=COL["vanalbada"], label="sin regularizar, paso coseno")
        ax.semilogy(it, rr[key], color=COL["reg"], label=f"suavidad (peso {weight}), paso coseno")
        ax.set_xlabel("iteración de Adam")
        ax.set_ylabel("valor (adimensional)")
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=7)
    for ax, res, title in ((axes[2], r, "error de $\\rho_0$, sin regularizar"),
                           (axes[3], rr, "error de $\\rho_0$, con suavidad")):
        im = ax.imshow((np.array(res["rho"]) - rho_true).T, origin="lower", extent=ext,
                       vmin=-lim, vmax=lim, cmap="RdBu_r")
        fig.colorbar(im, ax=ax, fraction=0.046, label=r"diferencia de $\rho_0$")
        ax.set_title(title)
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")
    _save(fig, "opt_field_reg.png")


# --------------------------------------------- medidas sin figura (fase 2)
def compute_toro123():
    """Problema 123 de Toro (dos rarefacciones que casi hacen vacio): el
    esquema no tiene ninguna garantia de positividad. Se mide si aparece
    densidad o presion no positivas o NaN, en que paso, y los minimos."""
    import jax
    import jax.numpy as jnp
    from dcfd import exact_riemann
    from dcfd.euler import cons_to_prim, prim_to_cons
    from dcfd.solver import STEPS

    left, right, t_end = (1.0, -2.0, 0.4), (1.0, 2.0, 0.4), 0.15
    ps, _ = exact_riemann.star_state(left, right)
    out = dict(left=left, right=right, t_end=t_end, p_star=ps,
               rho_star=left[0] * (ps / left[2]) ** (1.0 / 1.4), runs=[])
    for n, cfl, scheme in ((100, 0.2, "split"), (200, 0.2, "split"), (400, 0.2, "split"),
                           (100, 0.1, "split"), (100, 0.4, "split"), (100, 0.2, "unsplit")):
        x = (np.arange(n) + 0.5) / n
        W1 = np.stack([np.where(x < 0.5, left[0], right[0]), np.where(x < 0.5, left[1], right[1]),
                       np.zeros(n), np.where(x < 0.5, left[2], right[2])])
        U0 = prim_to_cons(jnp.asarray(np.repeat(W1[:, :, None], 2, axis=2)))
        d = 1.0 / n
        dt, nsteps = time_grid(U0, t_end, d, 1.0, cfl=cfl)
        exact = exact_riemann.sample((x - 0.5) / t_end, left, right, 1.4)
        for lim in ("vanalbada", "vanleer", "minmod"):
            step = jax.jit(lambda U: STEPS[scheme](U, dt, d, 1.0, "outflow", "periodic", 1.4, lim))
            U, first, rho_min, p_min = U0, None, np.inf, np.inf
            for k in range(nsteps):
                U = step(U)
                W = np.asarray(cons_to_prim(U))
                if not np.isfinite(W).all():
                    first = first or dict(step=k + 1, kind="NaN")
                    break
                rho_min, p_min = min(rho_min, W[0].min()), min(p_min, W[3].min())
                if first is None and (W[0].min() <= 0.0 or W[3].min() <= 0.0):
                    first = dict(step=k + 1, kind="rho <= 0" if W[0].min() <= 0.0 else "p <= 0")
            W = np.asarray(cons_to_prim(U))[:, :, 0]
            err = np.mean(np.abs(W[[0, 1, 3]] - exact), axis=1)
            out["runs"].append(dict(n=n, cfl=cfl, scheme=scheme, limiter=lim, nsteps=nsteps,
                                    first_unphysical=first, rho_min=float(rho_min),
                                    p_min=float(p_min), l1_rho_u_p=err.tolist()))
    _dump("toro123.json", out)


def compute_cfl_history():
    """CFL maximo (sobre todos los pasos de la simulacion) en cada iteracion
    de una optimizacion de A y otra de B, configuracion completa. El paso de
    tiempo es fijo: se mide si los estados que visita Adam lo desbordan."""
    import jax
    from dcfd import optimize as opt

    PA = opt.make_problem_a()
    ra = opt.solve_a(PA, PA["theta_ref"], lr=0.02, iters=400)
    cfl_a = np.asarray(jax.jit(jax.vmap(lambda t: opt.trajectory_max_cfl(PA, t)))(ra["theta_hist"]))
    PB = opt.make_problem_b()
    step = opt.optax.cosine_decay_schedule(0.01, 1000)
    run = jax.jit(lambda q: opt.run_adam(PB["loss"], q, step, 1000,
                                         record=lambda q: opt.trajectory_max_cfl(PB, q)))
    _, loss_b, cfl_b = run(PB["q_start"])
    cfl_b = np.asarray(cfl_b)
    out = {}
    for name, P, c, x_true in (("A", PA, cfl_a, PA["theta_true"]),
                               ("B", PB, cfl_b, np.log(np.asarray(PB["rho_true"])))):
        out[name] = dict(n=P["n"], nsteps=P["nsteps"], dt=P["dt"], cfl_design=0.3,
                         cfl_target=float(opt.trajectory_max_cfl(P, x_true)),
                         cfl_start=float(c[0]), cfl_max=float(c.max()),
                         iter_of_max=int(c.argmax()), cfl_final=float(c[-1]), history=c.tolist())
    out["B"]["loss_final"] = float(loss_b[-1])
    _dump("cfl_history.json", out)


# ----------------------------------------------------------------------- pulso
# Pulso de calentamiento que comprime el centro (src/dcfd/drive.py), 256 x 4.
# E_tot del caso debil: 1.1814e-3 da una sobrepresion maxima del 1 % en todo el
# dominio con toda la energia en un intervalo; se redondea a dos cifras y se congela.
PULSO_E_WEAK = 1.2e-3
PULSO_HS = tuple(float(h) for h in 10.0 ** np.arange(-1.0, -8.25, -0.5))   # 1e-1 ... 1e-8


def _pulso_gradient_table(e_tot, thetas, **problem_kw):
    """Gradiente de la perdida respecto a theta (jax.grad, con checkpointing)
    frente a diferencias finitas centradas, tabla por h; ruido de redondeo de
    la perdida (residuo respecto a la prediccion lineal con perturbaciones de
    tamano 1e-9) y tiempo de un gradiente. Solo mide."""
    import time

    import jax
    import jax.numpy as jnp

    from dcfd import drive
    from dcfd.gradcheck import H_REQUIREMENT

    pr = drive.make_problem(e_tot, **problem_kw)
    K = pr["n_intervals"]
    scale = drive.uniform_scale(pr)
    loss = drive.make_loss(pr, scale)
    f = jax.jit(loss)
    f_batch = jax.jit(jax.vmap(loss))
    value_and_grad = jax.jit(jax.value_and_grad(loss))
    forward = jax.jit(drive.make_loss(pr, scale, checkpoint=False))
    out = dict(e_tot=e_tot, nsteps=pr["nsteps"], n_intervals=K, scale=scale,
               h_requirement=list(H_REQUIREMENT), points={})
    for name, theta in thetas.items():
        theta = jnp.asarray(theta)
        value, g = value_and_grad(theta)
        g = np.asarray(g)
        norm = float(np.linalg.norm(g))
        rows = []
        for h in sorted(set(PULSO_HS) | set(H_REQUIREMENT), reverse=True):
            batch = jnp.concatenate([theta + h * jnp.eye(K), theta - h * jnp.eye(K)])
            v = np.asarray(f_batch(batch))
            g_fd = (v[:K] - v[K:]) / (2.0 * h)
            rows.append(dict(h=h, error=float(np.linalg.norm(g - g_fd)) / norm,
                             in_requirement=bool(any(abs(h - r) < 1e-12 * r for r in H_REQUIREMENT))))
        # ruido de redondeo de la perdida
        rng = np.random.default_rng(1)
        res = []
        for _ in range(60):
            d = 1e-9 * rng.normal(size=K)
            res.append(float(f(theta + jnp.asarray(d))) - float(value) - float(g @ d))
        sigma = float(np.std(res))
        for r in rows:  # error que explica ese ruido: sqrt(K) sigma / (sqrt(2) h |g|)
            r["error_from_noise"] = float(np.sqrt(K) * sigma / (np.sqrt(2.0) * r["h"] * norm))
        out["points"][name] = dict(
            theta=[float(t) for t in theta], loss=float(value), grad=[float(x) for x in g],
            grad_norm=norm, grad_sum_over_max=float(g.sum() / np.abs(g).max()), table=rows,
            loss_noise_sigma=sigma, rho_c_noise_in_eps=sigma * abs(scale) / np.finfo(float).eps,
            requirement_errors=[r["error"] for r in rows if r["in_requirement"]],
            h_below_1e6=[r["h"] for r in rows if r["error"] < 1e-6])
    theta = jnp.asarray(next(iter(thetas.values())))

    def median_time(fn):
        fn(theta)
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            jax.block_until_ready(fn(theta))
            times.append(time.perf_counter() - t0)
        return float(np.median(times))

    out["t_grad"], out["t_forward"] = median_time(value_and_grad), median_time(forward)
    out["grad_over_forward"] = out["t_grad"] / out["t_forward"]
    return out


def _pulso_print_gradient(name, r):
    print(f"   {name}: E_tot = {r['e_tot']:g}, {r['nsteps']} pasos; gradiente {r['t_grad']:.2f} s, "
          f"simulacion {r['t_forward']:.3f} s (cociente {r['grad_over_forward']:.1f})")
    for point, p in r["points"].items():
        print(f"   theta {point}: |g| = {p['grad_norm']:.4f}, suma(g) / max|g| = "
              f"{p['grad_sum_over_max']:.1e}, ruido de L = {p['loss_noise_sigma']:.1e} "
              f"({p['rho_c_noise_in_eps']:.1f} eps en rho_c)")
        print("        h        error      error que explica el ruido")
        for row in p["table"]:
            print(f"     {row['h']:.3e}  {row['error']:.3e}  {row['error_from_noise']:.3e}"
                  + ("   <- h del requisito" if row["in_requirement"] else ""))


def compute_pulso_grad():
    """G1.2: gradiente respecto a theta frente a diferencias finitas, caso debil."""
    thetas = {"uniforme": np.zeros(24), "aleatorio": np.random.default_rng(0).normal(size=24)}
    out = _load("pulso_grad.json") if _path("pulso_grad.json").exists() else {}
    out["debil"] = _pulso_gradient_table(PULSO_E_WEAK, thetas)
    _dump("pulso_grad.json", out)
    _pulso_print_gradient("caso debil", out["debil"])


PULSO_ADAM_WEAK = dict(lr=0.05, iters=500)   # fijado antes de lanzar (1.82 s por gradiente)


def _pulso_checks(pr, U):
    """Balance de energia, masa, momento y simetria respecto a x = 0.5 de un
    estado final (todo por unidad de longitud en y)."""
    from dcfd import drive

    U, U0 = np.asarray(U), np.asarray(pr["U0"])
    mirror = U[:, ::-1] * np.array([1.0, -1.0, 1.0, 1.0])[:, None, None]
    per_length = pr["dx"] / pr["ny"]
    return dict(energy_balance=float(drive.energy_per_length(U, pr["dx"])
                                     - drive.energy_per_length(U0, pr["dx"])) - pr["e_tot"],
                mass=float((U[0] - U0[0]).sum() * per_length),
                momentum_x=float(U[1].sum() * per_length),
                momentum_y=float(U[2].sum() * per_length),
                mirror_symmetry=float(np.abs(U - mirror).max()),
                y_uniformity=float(np.abs(U - U[:, :, :1]).max()))


def _pulso_summary_dict(s, i=None):
    return {k: float(np.asarray(v) if i is None else np.asarray(v)[i]) for k, v in s.items()}


def compute_pulso_debil():
    """G1.3: pulso debil. Tres caminos para el instante optimo (a mano,
    respuesta lineal G_k, Adam), linealidad y barrido de pulsos cuadrados."""
    import time

    import jax
    import jax.numpy as jnp

    from dcfd import drive
    from dcfd.optimize import run_adam

    t_start = time.perf_counter()
    pr = drive.make_problem(PULSO_E_WEAK)
    K, dt, m = pr["n_intervals"], pr["dt"], pr["steps_per_interval"]
    edges = np.arange(K + 1) * m * dt
    history = jax.jit(lambda th: drive.simulate_history(pr, th))
    history_rows = jax.jit(lambda th: drive.simulate_history(pr, th, rows=True))
    summaries = jax.jit(jax.vmap(lambda th: drive.summary(drive.simulate_history(pr, th)[1])))
    out = dict(e_tot=PULSO_E_WEAK, nx=pr["nx"], ny=pr["ny"], nsteps=pr["nsteps"], dt=dt, dy_over_dx=8.0,
               n_intervals=K, steps_per_interval=m, t_end=pr["t_end"], t_pulse=pr["t_pulse"],
               gamma=pr["gamma"], interval_edges=edges.tolist(), x=pr["x"].tolist())

    # (a) a mano
    c0 = float(np.sqrt(pr["gamma"]))
    t_hand = pr["t_end"] - 0.5 / c0
    out["t_hand"] = t_hand
    out["t_hand_interval"] = int(np.searchsorted(edges, t_hand, side="right"))   # contando desde 1

    # (b) respuesta lineal: toda la energia en un intervalo cada vez
    single = summaries(drive.theta_from_fractions(np.eye(K)))
    drive.check_physical(single, "pulso_debil, un intervalo")
    G = np.asarray(single["rho_c"]) - 1.0
    order = np.argsort(G)[::-1]
    out["G"] = G.tolist()
    out["G_argmax_interval"] = int(order[0]) + 1
    out["G_second_interval"] = int(order[1]) + 1
    out["G_ratio_first_second"] = float(G[order[0]] / G[order[1]])
    out["single_overpressure_max"] = float(np.max(single["p_max"])) - 1.0
    out["single_cfl_max"] = float(np.max(single["cfl_max"]))
    out["single_rho_min"] = float(np.min(single["rho_min"]))
    out["single_p_min"] = float(np.min(single["p_min"]))

    # comprobaciones en la malla de produccion, con todo en el intervalo del argmax
    theta_single = drive.theta_from_fractions(np.eye(K)[order[0]])
    U_single, h_single = history(theta_single)
    out["checks_single_interval"] = _pulso_checks(pr, U_single)

    # linealidad: reparto uniforme frente a la MEDIA de los G_k
    theta_uniform = jnp.zeros(K)
    _, h_uniform = history(theta_uniform)
    rho_uniform = float(h_uniform["rho_c"][-1]) - 1.0
    out["uniform_rho_c_minus_1"] = rho_uniform
    out["G_mean"] = float(G.mean())
    out["linearity_deviation"] = rho_uniform / float(G.mean()) - 1.0
    out["tie_is_legitimate"] = bool(out["G_ratio_first_second"] < 1.0 + abs(out["linearity_deviation"]))

    # barrido de pulsos cuadrados: K (K + 1) / 2 pares (inicio, duracion)
    starts, lengths, fractions = drive.square_pulses(K)
    square = summaries(drive.theta_from_fractions(fractions))
    drive.check_physical(square, "pulso_debil, pulsos cuadrados")
    sq = np.asarray(square["rho_c"]) - 1.0
    best = int(np.argmax(sq))
    out["squares"] = dict(n=len(starts), start=(starts + 1).tolist(), length=lengths.tolist(),
                          rho_c_minus_1=sq.tolist(), best_start=int(starts[best]) + 1,
                          best_length=int(lengths[best]), best_rho_c_minus_1=float(sq[best]),
                          best_entropy=float(np.asarray(square["s_c"])[best]),
                          cfl_max=float(np.max(square["cfl_max"])),
                          # prediccion lineal: media de los G_k del pulso; diferencia
                          # maxima en unidades del mayor G_k
                          max_deviation_from_linear=float(np.abs(sq - fractions @ G).max() / G.max()))

    # (c) Adam desde el reparto uniforme
    scale = drive.uniform_scale(pr)
    loss = drive.make_loss(pr, scale)
    t0 = time.perf_counter()
    theta_opt, values, frac_hist = jax.jit(lambda x0: run_adam(
        loss, x0, PULSO_ADAM_WEAK["lr"], PULSO_ADAM_WEAK["iters"], record=drive.energy_fractions))(theta_uniform)
    frac_hist = np.asarray(frac_hist)
    seconds = time.perf_counter() - t0
    top2 = np.sort(frac_hist, axis=1)[:, -2:].sum(axis=1)
    frac_final = frac_hist[-1]
    top = np.argsort(frac_final)[::-1]
    _, h_opt = history_rows(theta_opt)
    s_opt = drive.summary(h_opt)
    drive.check_physical(s_opt, "pulso_debil, optimo de Adam")
    out["adam"] = dict(PULSO_ADAM_WEAK, scale=scale, seconds=seconds, loss=np.asarray(values).tolist(),
                       theta=np.asarray(theta_opt).tolist(), fractions=frac_final.tolist(),
                       top2_fraction=top2.tolist(), top2_fraction_final=float(top2[-1]),
                       max_interval=int(top[0]) + 1, second_interval=int(top[1]) + 1,
                       max_fraction=float(frac_final[top[0]]),
                       top2_contiguous=bool(abs(int(top[0]) - int(top[1])) == 1),
                       fractions_every_50=frac_hist[::50].tolist(),
                       rho_c_minus_1=float(s_opt["rho_c"]) - 1.0, summary=_pulso_summary_dict(s_opt))
    out["adam"]["max_in_G_argmax"] = bool(out["adam"]["max_interval"] == out["G_argmax_interval"])
    out["adam"]["max_in_top2_of_G"] = bool(out["adam"]["max_interval"] in
                                           (out["G_argmax_interval"], out["G_second_interval"]))
    out["adam"]["rho_c_over_best_square"] = out["adam"]["rho_c_minus_1"] / out["squares"]["best_rho_c_minus_1"]

    # historias para la figura
    _, h_best = history(drive.theta_from_fractions(fractions[best]))
    skip = 4
    out["history"] = dict(
        t=((np.arange(pr["nsteps"]) + 1) * dt).tolist(),
        rho_c=dict(uniforme=np.asarray(h_uniform["rho_c"]).tolist(),
                   adam=np.asarray(h_opt["rho_c"]).tolist(),
                   cuadrado=np.asarray(h_best["rho_c"]).tolist()),
        s_c_final=dict(uniforme=float(h_uniform["s_c"][-1]), adam=float(h_opt["s_c"][-1]),
                       cuadrado=float(h_best["s_c"][-1])),
        xt_skip=skip,
        p_row_adam=np.round(np.asarray(h_opt["p_row"])[skip - 1::skip], 9).tolist())
    out["seconds"] = time.perf_counter() - t_start
    _dump("pulso_debil.json", out)

    a, c = out["adam"], out["checks_single_interval"]
    print(f"   (a) a mano: t* = {t_hand:.4f} (intervalo {out['t_hand_interval']})")
    print(f"   (b) G_k: argmax en el intervalo {out['G_argmax_interval']}, segundo el "
          f"{out['G_second_interval']}, cociente {out['G_ratio_first_second']:.5f}")
    print("       G_k / media: " + " ".join(f"{g / G.mean():.2f}" for g in G))
    print(f"   (c) Adam ({a['iters']} iteraciones, {a['seconds']:.0f} s): maximo en el intervalo "
          f"{a['max_interval']} ({a['max_fraction']:.4f}), segundo el {a['second_interval']}; "
          f"fraccion en los dos mayores {a['top2_fraction_final']:.4f}")
    print(f"   linealidad: uniforme {rho_uniform:.6e} frente a media de G_k {G.mean():.6e}: "
          f"desviacion {out['linearity_deviation']:+.3%}; empate legitimo: {out['tie_is_legitimate']}")
    print(f"   mejor cuadrado de {out['squares']['n']}: inicio {out['squares']['best_start']}, "
          f"duracion {out['squares']['best_length']}, rho_c - 1 = {out['squares']['best_rho_c_minus_1']:.6e}; "
          f"Adam {a['rho_c_minus_1']:.6e} (cociente {a['rho_c_over_best_square']:.5f})")
    print(f"   malla de produccion, todo en el intervalo {out['G_argmax_interval']}: balance "
          f"{c['energy_balance']:.1e}, masa {c['mass']:.1e}, momento {c['momentum_x']:.1e}, "
          f"simetria {c['mirror_symmetry']:.1e}; sobrepresion maxima {out['single_overpressure_max']:.4%}, "
          f"CFL maximo {out['single_cfl_max']:.3f}")


def _pulso_steps(ax, edges, values, **kw):
    """Funcion constante a trozos en los intervalos del pulso."""
    ax.step(edges, np.append(values, values[-1]), where="post", **kw)


def plot_pulso_debil():
    d = _load("pulso_debil.json")
    a, h = d["adam"], d["history"]
    edges, K = np.array(d["interval_edges"]), d["n_intervals"]
    width = edges[1] - edges[0]
    centers = 0.5 * (edges[1:] + edges[:-1])
    G = np.array(d["G"])
    t = np.array(h["t"])
    fig, axes = plt.subplots(1, 4, figsize=(17.5, 3.9))

    ax = axes[0]   # potencia en unidades de la potencia media del pulso, E_tot / T_p
    _pulso_steps(ax, edges, np.ones(K), color=COL["forward"], label="inicial (reparto uniforme)")
    _pulso_steps(ax, edges, K * np.array(a["fractions"]), color=COL["vanalbada"],
                label=f"óptima (Adam, {a['iters']} iteraciones)")
    ax.axvline(d["t_hand"], color=COL["exacta"], ls="--", lw=1,
               label=rf"$t^* = T - 0{{,}}5/c_0 = {d['t_hand']:.4f}$".replace(".", "{,}"))
    ax.set_xlabel("tiempo, $t$")
    ax.set_ylabel(r"potencia, $P(t)\,/\,(E_\mathrm{tot}/T_p)$")
    ax.set_title("Potencia de calentamiento")
    ax.legend(frameon=False, fontsize=7)

    ax = axes[1]
    ax.bar(centers, G / G.mean(), width=0.9 * width, color=COL["forward"])
    k = d["G_argmax_interval"] - 1
    ax.bar(centers[k], G[k] / G.mean(), width=0.9 * width, color=COL["vanalbada"],
           label=f"máximo: intervalo {k + 1}")
    ax.axvline(d["t_hand"], color=COL["exacta"], ls="--", lw=1, label="$t^*$ a mano")
    ax.axhline(0.0, color=COL["exacta"], lw=0.6)
    ax.set_xlabel("tiempo del intervalo calentado, $t$")
    ax.set_ylabel(r"$G_k\,/\,\overline{G}$")
    ax.set_title(r"Respuesta a un solo intervalo, $G_k = \rho_c(T) - 1$")
    ax.legend(frameon=False, fontsize=7)

    ax = axes[2]
    sq = d["squares"]
    for key, color, label in (("uniforme", COL["forward"], "reparto uniforme"),
                              ("adam", COL["vanalbada"], "óptima (Adam)"),
                              ("cuadrado", COL["vanleer"],
                               f"mejor cuadrado (intervalo {sq['best_start']}, duración {sq['best_length']})")):
        ax.plot(t, 1e3 * (np.array(h["rho_c"][key]) - 1.0), color=color, label=label,
                ls=(0, (4, 4)) if key == "cuadrado" else "-", lw=2.0 if key == "cuadrado" else 1.5)
    ax.axvline(d["t_end"], color=COL["exacta"], ls=":", lw=1)
    ax.set_xlabel("tiempo, $t$")
    ax.set_ylabel(r"densidad central, $(\rho_c - 1)\times 10^{3}$")
    ax.set_title("Densidad media en $|x - 0{,}5| < 0{,}02$")
    ax.legend(frameon=False, fontsize=7)

    ax = axes[3]
    p = 1e2 * (np.array(h["p_row_adam"]) - 1.0)
    lim = np.abs(p).max()
    im = ax.imshow(p, origin="lower", aspect="auto", extent=(0, 1, 0, d["t_end"]),
                   cmap="RdBu_r", vmin=-lim, vmax=lim)
    fig.colorbar(im, ax=ax, label=r"sobrepresión, $(p - 1)\times 10^{2}$")
    ax.axvline(0.5, color=COL["exacta"], ls=":", lw=0.8)
    ax.set_xlabel("$x$")
    ax.set_ylabel("tiempo, $t$")
    ax.set_title("Diagrama $x$–$t$ de la presión (pulso óptimo)")
    fig.suptitle(rf"Pulso débil ($E_\mathrm{{tot}} = {d['e_tot']:g}$, {d['nx']} × {d['ny']}, "
                 rf"{d['nsteps']} pasos, $\gamma = 5/3$, van Albada)")
    _save(fig, "pulso_debil.png")


def _pulso_forward_vs_reverse(e_tot, thetas, **problem_kw):
    """Gradiente sin h: modo inverso (jax.grad, con checkpointing) frente a modo
    directo (jax.jacfwd). Diferencia relativa en norma y en la peor componente."""
    import jax
    import jax.numpy as jnp

    from dcfd import drive

    pr = drive.make_problem(e_tot, **problem_kw)
    scale = drive.uniform_scale(pr)
    reverse = jax.jit(jax.grad(drive.make_loss(pr, scale)))
    forward = jax.jit(jax.jacfwd(drive.make_loss(pr, scale, checkpoint=False)))
    out = {}
    for name, theta in thetas.items():
        g_r, g_f = np.asarray(reverse(jnp.asarray(theta))), np.asarray(forward(jnp.asarray(theta)))
        out[name] = dict(grad_norm=float(np.linalg.norm(g_r)),
                         rel_diff_norm=float(np.linalg.norm(g_r - g_f) / np.linalg.norm(g_r)),
                         rel_diff_max_component=float(np.abs(g_r - g_f).max() / np.abs(g_r).max()))
    return out


def compute_pulso_medidas():
    """Dos medidas entre G1 y G2: (1) modo inverso frente a modo directo en el
    caso debil; (2) instante del maximo de rho_c con toda la energia en el
    intervalo 10, para E_tot, E_tot / 10 y E_tot / 100."""
    import jax

    from dcfd import drive

    thetas = {"uniforme": np.zeros(24), "aleatorio": np.random.default_rng(0).normal(size=24)}
    out = dict(forward_vs_reverse=_pulso_forward_vs_reverse(PULSO_E_WEAK, thetas))
    for name, r in out["forward_vs_reverse"].items():
        print(f"   inverso frente a directo, theta {name}: diferencia relativa {r['rel_diff_norm']:.2e} "
              f"(peor componente {r['rel_diff_max_component']:.2e})")

    # (2) tiempo de llegada al centro frente a la energia
    interval, gamma = 10, drive.GAMMA_DRIVE
    c0 = float(np.sqrt(gamma))
    rows = []
    for factor in (1.0, 0.1, 0.01):
        e = PULSO_E_WEAK * factor
        pr = drive.make_problem(e, nsteps=800, t_end=0.625)      # mismo dt, T mas largo
        theta = drive.theta_from_fractions(np.eye(24)[interval - 1])
        _, h = jax.jit(lambda th: drive.simulate_history(pr, th, rows=True))(theta)
        rho_c = np.asarray(h["rho_c"])
        t = (np.arange(pr["nsteps"]) + 1) * pr["dt"]
        i = int(np.argmax(rho_c))
        a2, a1, _ = np.polyfit(t[i - 1:i + 2], rho_c[i - 1:i + 2], 2)
        t_max = -a1 / (2.0 * a2)
        t_emit = (interval - 0.5) * pr["steps_per_interval"] * pr["dt"]   # centro del intervalo
        travel = t_max - t_emit
        # velocidad del pico de la onda a mitad de camino (t = 0.3), en 0 < x < 0.5
        k = int(round(0.3 / pr["dt"])) - 1
        u_peak = float(np.abs(np.asarray(h["u_row"])[k, :pr["nx"] // 2]).max())
        p_peak = float(np.asarray(h["p_row"])[k, :pr["nx"] // 2].max()) - 1.0
        rows.append(dict(e_tot=e, t_max=float(t_max), t_emit=t_emit, travel_time=float(travel),
                         speed=0.5 / float(travel), speed_over_c0=0.5 / float(travel) / c0,
                         shift=0.5 / c0 - float(travel), u_peak=u_peak, p_peak_minus_1=p_peak,
                         shift_estimate=(gamma + 1.0) / 2.0 * u_peak / c0 * 0.5 / c0,
                         rho_c_max=float(rho_c[i]) - 1.0, dt=pr["dt"]))
    e = np.array([r["e_tot"] for r in rows])
    shift = np.array([r["shift"] for r in rows])
    a, b = np.polyfit(e, shift, 1)
    # con tres puntos: recta por los dos extremos y residuo del punto intermedio
    a2 = (shift[0] - shift[2]) / (e[0] - e[2])
    b2 = shift[2] - a2 * e[2]
    a_est = rows[0]["shift_estimate"] / rows[0]["e_tot"]
    out["arrival"] = dict(interval=interval, c0=c0, rows=rows, fit_a=float(a), fit_b=float(b),
                          fit_residuals=(shift - (a * e + b)).tolist(),
                          middle_point_residual_two_point_line=float(shift[1] - (a2 * e[1] + b2)),
                          a_estimate=a_est, a_over_estimate=float(a / a_est),
                          b_in_steps=float(b / rows[0]["dt"]))
    _dump("pulso_medidas.json", out)
    r = out["arrival"]
    print("     E_tot      t_max     viaje    veloc/c0  desplaz.   u_pico     estimacion")
    for x in rows:
        print(f"   {x['e_tot']:.2e}  {x['t_max']:.5f}  {x['travel_time']:.5f}  {x['speed_over_c0']:.5f}  "
              f"{x['shift']:+.2e}  {x['u_peak']:.3e}  {x['shift_estimate']:.2e}")
    print(f"   ajuste: desplazamiento = a E_tot + b, a = {r['fit_a']:.4f}, b = {r['fit_b']:+.2e} "
          f"({r['b_in_steps']:+.2f} pasos); residuos {['%.1e' % x for x in r['fit_residuals']]}")
    print(f"   estimacion de a: {r['a_estimate']:.4f}; a / estimacion = {r['a_over_estimate']:.3f}")


def compute_pulso_refino():
    """Punto 4: el desplazamiento del maximo de rho_c del caso debil (toda la
    energia en el intervalo 10, E_tot / 100) con nx = 128, 256 y 512 y el mismo
    CFL. Si es error del esquema, cambia al refinar."""
    import jax

    from dcfd import drive

    interval, gamma = 10, drive.GAMMA_DRIVE
    c0 = float(np.sqrt(gamma))
    e = PULSO_E_WEAK * 0.01
    rows = []
    for nx in (128, 256, 512):
        pr = drive.make_problem(e, nx=nx, nsteps=800 * nx // 256, t_end=0.625)   # mismo CFL
        theta = drive.theta_from_fractions(np.eye(24)[interval - 1])
        _, h = jax.jit(lambda th: drive.simulate_history(pr, th))(theta)
        rho_c = np.asarray(h["rho_c"])
        t = (np.arange(pr["nsteps"]) + 1) * pr["dt"]
        i = int(np.argmax(rho_c))
        a2, a1, _ = np.polyfit(t[i - 1:i + 2], rho_c[i - 1:i + 2], 2)
        t_max = float(-a1 / (2.0 * a2))
        t_emit = (interval - 0.5) * pr["steps_per_interval"] * pr["dt"]
        shift = 0.5 / c0 - (t_max - t_emit)
        rows.append(dict(nx=nx, nsteps=pr["nsteps"], dt=pr["dt"], dx=pr["dx"],
                         steps_per_interval=pr["steps_per_interval"],
                         cells_in_window=int(np.count_nonzero(np.asarray(pr["mask"]))),
                         cfl_max=float(np.asarray(h["cfl"]).max()),
                         t_max=t_max, t_max_sample=float(t[i]), t_emit=t_emit, shift=shift,
                         shift_in_steps=shift / pr["dt"], rho_c_max=float(rho_c[i]) - 1.0))
    sh = [r["shift"] for r in rows]
    # extrapolacion de Richardson con tres mallas, s = s_inf + C dx^p (tres puntos y
    # tres incognitas: no es un ajuste, no tiene residuo que la respalde)
    q = (sh[0] - sh[1]) / (sh[1] - sh[2])
    order = float(np.log2(q))
    out = dict(e_tot=e, interval=interval, c0=c0, rows=rows,
               ratio_128_256=sh[0] / sh[1], ratio_256_512=sh[1] / sh[2],
               richardson_order=order, richardson_limit=sh[2] - (sh[1] - sh[2]) / (q - 1.0))
    _dump("pulso_refino.json", out)
    print("     nx   pasos  celdas   CFL     t_max     desplaz.   en pasos   rho_c max - 1")
    for r in rows:
        print(f"   {r['nx']:4d}  {r['nsteps']:5d}  {r['cells_in_window']:4d}   {r['cfl_max']:.4f}  "
              f"{r['t_max']:.6f}  {r['shift']:+.3e}  {r['shift_in_steps']:+.3f}   {r['rho_c_max']:.4e}")
    print(f"   cocientes del desplazamiento: 128/256 = {out['ratio_128_256']:.3f}, "
          f"256/512 = {out['ratio_256_512']:.3f}")
    print(f"   Richardson con las tres mallas: orden {out['richardson_order']:.2f}, "
          f"limite {out['richardson_limit']:+.2e} (extrapolacion, sin residuo)")


# Caso fuerte: N = 2480 pasos (el mayor multiplo de 40 por debajo de 2500).
PULSO_N_STRONG = 2480
PULSO_WINDOWS = {"corta": dict(t_pulse=0.3, n_intervals=24),    # la del caso debil
                "larga": dict(t_pulse=0.45, n_intervals=36)}   # mismo Dt_k = 0.0125
PULSO_SWEEP = {"corta": (0.2, 0.4, 0.8, 1.2), "larga": (0.4, 0.8, 0.9, 1.0, 1.2)}
PULSO_THREADS = 8


def _pulso_many(fn, args):
    """Lanza fn(*a) para cada a de `args` como simulaciones sueltas en varios
    hilos (medido: 8 simulaciones en 1.6 s frente a 8.6 s en serie, resultados
    identicos; jax.vmap es mas lento que las simulaciones sueltas en esta malla)."""
    from concurrent.futures import ThreadPoolExecutor

    import jax

    with ThreadPoolExecutor(PULSO_THREADS) as ex:
        return list(ex.map(lambda a: jax.block_until_ready(fn(*a)), args))


def _pulso_squares(pr, summary_fn, e_tot):
    """Barrido de todos los pulsos cuadrados (K (K + 1) / 2) con energia e_tot.
    Devuelve (starts, lengths, fractions, dict de arrays con el resumen de cada caso)."""
    from dcfd import drive

    starts, lengths, fractions = drive.square_pulses(pr["n_intervals"])
    res = _pulso_many(summary_fn, [(drive.theta_from_fractions(f), e_tot) for f in fractions])
    return starts, lengths, fractions, {k: np.array([float(r[k]) for r in res]) for k in res[0]}


def _pulso_shock(pr, h, e_tot):
    """Choque de cabeza de una simulacion con perfiles guardados: Mach al
    llegar al centro (ajuste de la posicion del frente entre x = 0.38 y 0.46,
    justo antes de la ventana central), instante de llegada y comparacion con
    Rankine-Hugoniot (gas sin perturbar delante: rho = 1, p = 1)."""
    from dcfd import shock

    gamma = pr["gamma"]
    c0 = float(np.sqrt(gamma))
    t = (np.arange(pr["nsteps"]) + 1) * pr["dt"]
    front = shock.track_front(pr["x"], t, np.asarray(h["p_row"]), np.asarray(h["rho_row"]))
    fit = shock.front_speed(t, front, 0.38, 0.46)
    if fit is None:
        return dict(reaches_center=False)
    mach = fit["speed"] / c0
    r31, p31, s31 = shock.reflected_ratios(mach, gamma)
    early = shock.front_speed(t, front, 0.10, 0.18)
    return dict(reaches_center=bool(fit["t_arrival"] < pr["t_end"]), mach=mach, speed=fit["speed"],
                t_arrival=fit["t_arrival"], fit_points=fit["n_points"], fit_residual=fit["residual"],
                mach_early=None if early is None else early["speed"] / c0,   # entre x = 0.10 y 0.18
                rho2_measured=fit["rho2"], rho2_rankine_hugoniot=float(shock.density_ratio(mach, gamma)),
                rho2_relative_difference=fit["rho2"] / float(shock.density_ratio(mach, gamma)) - 1.0,
                p2_measured=fit["p2"], p2_rankine_hugoniot=float(shock.pressure_ratio(mach, gamma)),
                mach_from_p2=float(shock.mach_from_pressure_ratio(fit["p2"], gamma)),
                rho_reflected_rankine_hugoniot=float(r31), s_reflected_rankine_hugoniot=float(s31),
                s_single_rankine_hugoniot=float(shock.entropy_ratio(mach, gamma)))


def _pulso_zones(pr, h):
    """Donde esta el limite del paso: maximo de dt ((|u| + c) / dx + c / dy) en
    la zona calentada (a menos de 0.1 de x = 0) y en el centro (a menos de 0.1
    de x = 0.5), con la densidad minima de cada zona, en todo el tiempo."""
    x, gamma = pr["x"], pr["gamma"]
    rho, u, p = (np.asarray(h[k]) for k in ("rho_row", "u_row", "p_row"))
    c = np.sqrt(gamma * p / rho)
    local = pr["dt"] * ((np.abs(u) + c) / pr["dx"] + c / pr["dy"])
    out = {}
    for name, sel in (("zona_calentada", np.minimum(x, 1.0 - x) < 0.1), ("centro", np.abs(x - 0.5) < 0.1)):
        n, i = np.unravel_index(np.argmax(local[:, sel]), local[:, sel].shape)
        out[name] = dict(cfl_local_max=float(local[:, sel].max()), t=float((n + 1) * pr["dt"]),
                         x=float(x[sel][i]), rho_min=float(rho[:, sel].min()),
                         c_max=float(c[:, sel].max()), u_max=float(np.abs(u[:, sel]).max()))
    return out


def compute_pulso_barrido():
    """G2.1: barrido de E_tot con el mejor pulso cuadrado de CADA energia, en la
    ventana del caso debil (T_p = 0.3, K = 24) y en la alargada (T_p = 0.45,
    K = 36). Compresion central, Mach del choque al llegar al centro, instante
    de llegada, CFL y minimos; eleccion de E_tot; Rankine-Hugoniot; que limita."""
    import time

    import jax

    from dcfd import drive

    t_start = time.perf_counter()
    out = dict(nsteps=PULSO_N_STRONG, cfl_limit=drive.CFL_WARNING, windows={})
    problems = {}
    for name, window in PULSO_WINDOWS.items():
        pr = drive.make_problem(1.0, nsteps=PULSO_N_STRONG, **window)
        K = pr["n_intervals"]
        summary_fn = jax.jit(lambda th, e, pr=pr: drive.summary(drive.simulate_history(pr, th, e_tot=e)[1]))
        rows_fn = jax.jit(lambda th, e, pr=pr: drive.simulate_history(pr, th, e_tot=e, rows=True)[1])
        problems[name] = (pr, summary_fn, rows_fn)
        table = []
        for e in PULSO_SWEEP[name]:
            starts, lengths, fractions, s = _pulso_squares(pr, summary_fn, e)
            ok = np.isfinite(s["cfl_max"]) & (s["rho_min"] > 0.0) & (s["p_min"] > 0.0)
            best = int(np.nanargmax(np.where(ok, s["rho_c"], -np.inf)))
            worst = int(np.nanargmax(s["cfl_max"]))
            single = lengths == 1
            last = int(np.nonzero(single & (starts == K - 1))[0][0])
            h_best = rows_fn(drive.theta_from_fractions(fractions[best]), e)
            row = dict(
                e_tot=e, n_squares=len(starts), n_unphysical=int((~ok).sum()),
                cfl_max=float(np.nanmax(s["cfl_max"])), cfl_max_start=int(starts[worst]) + 1,
                cfl_max_length=int(lengths[worst]), n_cfl_above_limit=int((s["cfl_max"] > drive.CFL_WARNING).sum()),
                cfl_max_single_interval=float(s["cfl_max"][single].max()),
                rho_min=float(np.nanmin(s["rho_min"])), p_min=float(np.nanmin(s["p_min"])),
                admissible=bool(ok.all() and np.nanmax(s["cfl_max"]) <= drive.CFL_WARNING),
                best_start=int(starts[best]) + 1, best_length=int(lengths[best]),
                best_rho_c=float(s["rho_c"][best]), best_s_c=float(s["s_c"][best]),
                best_cfl_max=float(s["cfl_max"][best]), best_rho_min=float(s["rho_min"][best]),
                best_single_interval=int(starts[single][np.argmax(s["rho_c"][single])]) + 1,
                best_single_rho_c=float(s["rho_c"][single].max()),
                uniform_rho_c=float(s["rho_c"][(starts == 0) & (lengths == K)][0]),
                # el choque del ULTIMO intervalo, llega al centro antes de T?
                last_interval_rho_c_minus_1=float(s["rho_c"][last]) - 1.0,
                last_interval_reaches_center=bool(abs(s["rho_c"][last] - 1.0) > 1e-3),
                shock=_pulso_shock(pr, h_best, e), zones_best=_pulso_zones(pr, h_best))
            if row["cfl_max_start"] != row["best_start"] or row["cfl_max_length"] != row["best_length"]:
                row["zones_worst"] = _pulso_zones(pr, rows_fn(drive.theta_from_fractions(fractions[worst]), e))
            table.append(row)
            sh = row["shock"]
            print(f"   ventana {name} (K = {K}), E_tot = {e:g}: mejor cuadrado (inicio {row['best_start']}, "
                  f"duracion {row['best_length']}) rho_c = {row['best_rho_c']:.4f}, s_c = {row['best_s_c']:.4f}, "
                  f"Mach {sh.get('mach', float('nan')):.3f}, llegada {sh.get('t_arrival', float('nan')):.4f}; "
                  f"CFL maximo {row['cfl_max']:.3f} (inicio {row['cfl_max_start']}, duracion "
                  f"{row['cfl_max_length']}), rho minima {row['rho_min']:.4f}, p minima {row['p_min']:.4f}; "
                  f"ultimo intervalo llega: {row['last_interval_reaches_center']}; "
                  f"admisible: {row['admissible']}", flush=True)
        out["windows"][name] = dict(PULSO_WINDOWS[name], steps_per_interval=pr["steps_per_interval"], sweep=table)

    # eleccion: el mayor E_tot admisible de la ventana corta; si alli el choque del
    # ultimo intervalo llega al centro antes de T, ventana larga y nueva eleccion
    short = [r for r in out["windows"]["corta"]["sweep"] if r["admissible"]]
    e_short = max(r["e_tot"] for r in short)
    extend = bool(next(r for r in short if r["e_tot"] == e_short)["last_interval_reaches_center"])
    window = "larga" if extend else "corta"
    chosen = max((r for r in out["windows"][window]["sweep"] if r["admissible"]), key=lambda r: r["e_tot"])
    out["choice"] = dict(e_tot_short_window=e_short, last_interval_reaches_center=extend, window=window,
                         e_tot=chosen["e_tot"], **PULSO_WINDOWS[window],
                         next_e_tot_not_admissible=min((r["e_tot"] for r in out["windows"][window]["sweep"]
                                                        if not r["admissible"]), default=None))
    out["seconds"] = time.perf_counter() - t_start
    _dump("pulso_barrido.json", out)
    sh, z = chosen["shock"], chosen["zones_best"]
    print(f"   eleccion: ventana {window}, E_tot = {chosen['e_tot']:g} (el siguiente del barrido, "
          f"{out['choice']['next_e_tot_not_admissible']}, no cumple)")
    print(f"   Rankine-Hugoniot (mejor cuadrado): Mach {sh['mach']:.4f} (velocidad {sh['speed']:.4f}); salto de "
          f"densidad medido {sh['rho2_measured']:.4f}, el de ese Mach {sh['rho2_rankine_hugoniot']:.4f} "
          f"({sh['rho2_relative_difference']:+.2%}); Mach segun el salto de presion {sh['mach_from_p2']:.4f}")
    for zone, v in (chosen.get("zones_worst") or z).items():
        print(f"   pulso de CFL maximo, {zone}: CFL local maximo {v['cfl_local_max']:.3f} en x = {v['x']:.3f}, "
              f"t = {v['t']:.3f}; rho minima {v['rho_min']:.4f}, c maxima {v['c_max']:.2f}")


PULSO_HS_SHORT = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
PULSO_SQUARE_SPREAD = 0.01   # partida "mejor cuadrado": 1 % de la energia repartida por igual
                            # (con el cuadrado exacto el softmax esta saturado: gradiente nulo
                            # en los intervalos apagados)


def _pulso_strong_problem():
    """Problema del caso fuerte segun la eleccion guardada en pulso_barrido.json,
    con el mejor pulso cuadrado de ese E_tot."""
    from dcfd import drive

    sweep = _load("pulso_barrido.json")
    c = sweep["choice"]
    pr = drive.make_problem(c["e_tot"], nsteps=sweep["nsteps"], t_pulse=c["t_pulse"],
                            n_intervals=c["n_intervals"])
    row = next(r for r in sweep["windows"][c["window"]]["sweep"] if r["e_tot"] == c["e_tot"])
    return pr, row


def _pulso_starts(pr, row):
    """Las cuatro partidas del caso fuerte, en el orden en que se lanzan."""
    K = pr["n_intervals"]
    k = np.arange(K)
    square = ((k >= row["best_start"] - 1) & (k < row["best_start"] - 1 + row["best_length"])) / row["best_length"]
    square = (1.0 - PULSO_SQUARE_SPREAD) * square + PULSO_SQUARE_SPREAD / K
    ramp = (k + 1.0) / (k + 1.0).sum()
    return {"cuadrado": np.log(square), "uniforme": np.zeros(K), "rampa": np.log(ramp),
            "aleatoria": np.random.default_rng(0).normal(size=K)}


def compute_pulso_grad_fuerte():
    """G2.2: gradiente respecto a theta en el caso fuerte, tabla corta de h,
    modo directo frente a inverso y tiempo de un gradiente. Solo mide."""
    import time

    import jax
    import jax.numpy as jnp

    from dcfd import drive
    from dcfd.solver import STEP_STORAGE_IN_STATES

    pr, row = _pulso_strong_problem()
    K = pr["n_intervals"]
    scale = drive.uniform_scale(pr)
    loss = drive.make_loss(pr, scale)
    f = jax.jit(drive.make_loss(pr, scale, checkpoint=False))
    value_and_grad = jax.jit(jax.value_and_grad(loss))
    forward_mode = jax.jit(jax.jacfwd(drive.make_loss(pr, scale, checkpoint=False)))
    starts = _pulso_starts(pr, row)
    out = dict(e_tot=pr["e_tot"], nsteps=pr["nsteps"], n_intervals=K, t_pulse=pr["t_pulse"], scale=scale,
               hs=list(PULSO_HS_SHORT), points={})
    for name in ("uniforme", "cuadrado"):
        theta = jnp.asarray(starts[name])
        value, g = value_and_grad(theta)
        g = np.asarray(g)
        norm = float(np.linalg.norm(g))
        g_fwd = np.asarray(forward_mode(theta))
        rows = []
        for h in PULSO_HS_SHORT:
            args = [(theta + sign * h * jnp.eye(K)[i],) for sign in (1.0, -1.0) for i in range(K)]
            v = np.array([float(x) for x in _pulso_many(f, args)])
            rows.append(dict(h=h, error=float(np.linalg.norm(g - (v[:K] - v[K:]) / (2.0 * h))) / norm))
        out["points"][name] = dict(
            loss=float(value), grad_norm=norm, grad_sum_over_max=float(g.sum() / np.abs(g).max()),
            table=rows, h_below_1e6=[r["h"] for r in rows if r["error"] < 1e-6],
            forward_vs_reverse=float(np.linalg.norm(g - g_fwd) / norm),
            forward_vs_reverse_max_component=float(np.abs(g - g_fwd).max() / np.abs(g).max()))
    theta = jnp.asarray(starts["uniforme"])

    def median_time(fn, repeats=3):
        fn(theta)
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            jax.block_until_ready(fn(theta))
            times.append(time.perf_counter() - t0)
        return float(np.median(times))

    out["t_grad_checkpointed"] = median_time(value_and_grad)
    out["t_forward"] = median_time(f)
    out["grad_over_forward"] = out["t_grad_checkpointed"] / out["t_forward"]
    # sin checkpointing no se mide en el caso fuerte: no cabe en memoria
    state_mb = 4 * pr["nx"] * pr["ny"] * 8 / 2 ** 20
    out["memory_without_checkpointing_estimate_gb"] = state_mb * STEP_STORAGE_IN_STATES * pr["nsteps"] / 1024
    # comparacion de tiempos con y sin checkpointing en el caso debil (640 pasos), que si cabe
    weak = drive.make_problem(PULSO_E_WEAK)
    weak_scale = drive.uniform_scale(weak)
    theta = jnp.zeros(weak["n_intervals"])
    out["weak_t_grad_checkpointed"] = median_time(jax.jit(jax.value_and_grad(drive.make_loss(weak, weak_scale))))
    out["weak_t_grad_plain"] = median_time(jax.jit(jax.value_and_grad(
        drive.make_loss(weak, weak_scale, checkpoint=False))))
    grad = _load("pulso_grad.json") if _path("pulso_grad.json").exists() else {}
    grad["fuerte"] = out
    _dump("pulso_grad.json", grad)
    print(f"   caso fuerte: E_tot = {out['e_tot']:g}, K = {K}, {out['nsteps']} pasos; gradiente con "
          f"checkpointing {out['t_grad_checkpointed']:.2f} s, simulacion {out['t_forward']:.3f} s "
          f"(cociente {out['grad_over_forward']:.1f}); sin checkpointing harian falta "
          f"~{out['memory_without_checkpointing_estimate_gb']:.0f} GB (no se mide)")
    print(f"   caso debil (640 pasos): gradiente con checkpointing {out['weak_t_grad_checkpointed']:.2f} s, "
          f"sin el {out['weak_t_grad_plain']:.2f} s")
    for name, p_ in out["points"].items():
        print(f"   theta {name}: L = {p_['loss']:.4f}, |g| = {p_['grad_norm']:.4f}, suma(g) / max|g| = "
              f"{p_['grad_sum_over_max']:.1e}; inverso frente a directo {p_['forward_vs_reverse']:.2e}")
        for r in p_["table"]:
            print(f"     h = {r['h']:.0e}  error = {r['error']:.3e}")


# G2.3: L-BFGS en serie desde cuatro partidas. Presupuesto de calculo: 75 min en total.
# Las iteraciones por partida se fijan ANTES de lanzar, con el tiempo de un gradiente
# medido en G2.2 (ver report/claude_log.md).
PULSO_LBFGS = dict(budget_s=4500.0, memory=10, iters_per_start=110)
# adam_iters: numero fijo de iteraciones de Adam (decision del 2026-12-06). Las
# ejecuciones guardadas en pulso_fuerte.json son anteriores y se cortaron con el reloj
# (presupuesto de 4500 s): 211 iteraciones desde el mejor cuadrado y 207 desde uniforme.
PULSO_ALT_STOP = dict(max_mean_linesearch=5.0, stall_iters=10, adam_lr=0.05, adam_iters=211)


_PULSO_STEP_CACHE = {}


def _pulso_optimize(pr, loss, summary_fn, theta0, method, iters, budget_s):
    """Optimiza desde theta0 con L-BFGS (optax.lbfgs, busqueda lineal de zoom) o
    con Adam, iteracion a iteracion (un paso compilado por iteracion), hasta
    `iters` iteraciones o hasta agotar `budget_s`. Despues de cada iteracion se
    simula el punto nuevo con diagnosticos (rho_c, s_c, CFL maximo, minimos).
    Con L-BFGS se para tambien si se cumple el criterio de parada alternativo."""
    import time

    import jax
    import jax.numpy as jnp
    import optax
    import optax.tree_utils as otu

    if method in _PULSO_STEP_CACHE:
        opt, step = _PULSO_STEP_CACHE[method]
    elif method == "lbfgs":
        opt = optax.lbfgs(memory_size=PULSO_LBFGS["memory"])
        value_and_grad = optax.value_and_grad_from_state(loss)

        @jax.jit
        def step(theta, state):
            value, grad = value_and_grad(theta, state=state)
            updates, state = opt.update(grad, state, theta, value=value, grad=grad, value_fn=loss)
            return optax.apply_updates(theta, updates), state, value, otu.tree_get(state, "num_linesearch_steps")
    else:
        opt = optax.adam(PULSO_ALT_STOP["adam_lr"])
        value_and_grad = jax.value_and_grad(loss)

        @jax.jit
        def step(theta, state):
            value, grad = value_and_grad(theta)
            updates, state = opt.update(grad, state, theta)
            return optax.apply_updates(theta, updates), state, value, 1

    _PULSO_STEP_CACHE[method] = (opt, step)   # un solo paso compilado por metodo y proceso
    theta = jnp.asarray(theta0)
    state = opt.init(theta)
    step(theta, state)                       # compilacion fuera del tiempo medido
    first = {k: float(v) for k, v in summary_fn(theta).items()}
    rec = dict(method=method, loss=[], linesearch_steps=[], seconds=[],
               rho_c=[first["rho_c"]], s_c=[first["s_c"]], cfl_max=[first["cfl_max"]],
               rho_min=[first["rho_min"]], p_min=[first["p_min"]])
    stop = "iteraciones"
    t0 = time.perf_counter()
    for it in range(iters):
        theta, state, value, ls = step(theta, state)
        s = {k: float(v) for k, v in summary_fn(theta).items()}
        rec["loss"].append(float(value))
        rec["linesearch_steps"].append(int(ls))
        rec["seconds"].append(time.perf_counter() - t0)
        for k in ("rho_c", "s_c", "cfl_max", "rho_min", "p_min"):
            rec[k].append(s[k])
        if not np.isfinite(s["rho_c"]):
            stop = "valor no finito"
            break
        if method == "lbfgs" and it + 1 >= PULSO_ALT_STOP["stall_iters"]:
            if np.mean(rec["linesearch_steps"]) > PULSO_ALT_STOP["max_mean_linesearch"]:
                stop = "criterio de parada alternativo: mas de 5 evaluaciones por iteracion de media"
                break
            if rec["rho_c"][-1] <= rec["rho_c"][-1 - PULSO_ALT_STOP["stall_iters"]]:
                stop = "criterio de parada alternativo: la perdida no baja en 10 iteraciones"
                break
        if rec["seconds"][-1] > budget_s:
            stop = "presupuesto de tiempo"
            break
    rec.update(stop=stop, iterations=len(rec["loss"]), evaluations=int(np.sum(rec["linesearch_steps"])),
               theta=np.asarray(theta).tolist(),
               fractions=np.asarray(jax.nn.softmax(theta)).tolist(),
               rho_c_final=rec["rho_c"][-1], s_c_final=rec["s_c"][-1],
               cfl_max_final=rec["cfl_max"][-1], rho_min_final=rec["rho_min"][-1],
               p_min_final=rec["p_min"][-1],
               cfl_max_along=float(np.nanmax(rec["cfl_max"])), rho_min_along=float(np.nanmin(rec["rho_min"])))
    return rec


def _pulso_shape(fractions, threshold=1e-3):
    """Forma del pulso: intervalos activos (fraccion > threshold), intervalo del
    maximo y si la potencia crece dentro del tramo activo."""
    f = np.asarray(fractions)
    active = np.nonzero(f > threshold)[0]
    seg = f[active[0]:active[-1] + 1]
    steps = np.diff(seg)
    return dict(first_active=int(active[0]) + 1, last_active=int(active[-1]) + 1, n_active=int(len(active)),
                max_interval=int(np.argmax(f)) + 1, max_fraction=float(f.max()),
                energy_in_active_window=float(seg.sum()),
                n_increases=int((steps > 0).sum()), n_decreases=int((steps < 0).sum()),
                max_is_last_active=bool(np.argmax(f) == active[-1]),
                # centro de energia del tramo activo, de 0 (principio) a 1 (final)
                energy_centroid=float(np.sum(seg * np.linspace(0.0, 1.0, len(seg))) / seg.sum())
                if len(seg) > 1 else 0.5)


def compute_pulso_fuerte():
    """G2.3: optimizacion del pulso fuerte desde cuatro partidas, en serie, con
    L-BFGS (criterio de parada alternativo: Adam desde el mejor cuadrado y desde uniforme)."""
    import time

    import jax

    from dcfd import drive, shock

    if PULSO_LBFGS["iters_per_start"] is None:
        sys.exit("fija antes PULSO_LBFGS['iters_per_start'] con el tiempo medido en G2.2")
    t_start = time.perf_counter()
    pr, row = _pulso_strong_problem()
    K = pr["n_intervals"]
    scale = drive.uniform_scale(pr)
    loss = drive.make_loss(pr, scale)
    summary_fn = jax.jit(lambda th: drive.summary(drive.simulate_history(pr, th)[1]))
    rows_fn = jax.jit(lambda th: drive.simulate_history(pr, th, rows=True)[1])
    starts = _pulso_starts(pr, row)
    budget = PULSO_LBFGS["budget_s"]
    out = dict(e_tot=pr["e_tot"], nsteps=pr["nsteps"], dt=pr["dt"], n_intervals=K, t_pulse=pr["t_pulse"],
               t_end=pr["t_end"], gamma=pr["gamma"], scale=scale, settings=dict(PULSO_LBFGS, **PULSO_ALT_STOP),
               square_spread=PULSO_SQUARE_SPREAD, interval_edges=(np.arange(K + 1) * pr["steps_per_interval"]
                                                                * pr["dt"]).tolist(),
               x=pr["x"].tolist(), runs={}, order=list(starts))
    plan_b = False
    for i, (name, theta0) in enumerate(starts.items()):
        left = budget - (time.perf_counter() - t_start)
        if left < 60.0:
            out["runs"][name] = dict(skipped="sin presupuesto")
            print(f"   partida {name}: no se lanza, presupuesto agotado")
            continue
        r = _pulso_optimize(pr, loss, summary_fn, theta0, "lbfgs", PULSO_LBFGS["iters_per_start"],
                           left / (len(starts) - i))
        r["start_fractions"] = np.asarray(jax.nn.softmax(np.asarray(theta0))).tolist()
        r["shape"] = _pulso_shape(r["fractions"])
        out["runs"][name] = r
        print(f"   partida {name} (L-BFGS): {r['iterations']} iteraciones, {r['evaluations']} evaluaciones, "
              f"{r['seconds'][-1]:.0f} s, parada: {r['stop']}; rho_c {r['rho_c'][0]:.4f} -> "
              f"{r['rho_c_final']:.4f}, s_c {r['s_c_final']:.4f}, CFL maximo {r['cfl_max_final']:.3f} "
              f"(en el camino {r['cfl_max_along']:.3f}), rho minima {r['rho_min_final']:.4f}", flush=True)
        if r["stop"].startswith("criterio de parada alternativo"):
            plan_b = True
            break
    out["plan_b"] = plan_b
    if plan_b:   # Adam desde el mejor cuadrado y desde uniforme, iteraciones fijas (sin reloj)
        for name in ("cuadrado", "uniforme"):
            r = _pulso_optimize(pr, loss, summary_fn, starts[name], "adam", PULSO_ALT_STOP["adam_iters"],
                               float("inf"))
            r["shape"] = _pulso_shape(r["fractions"])
            out["runs"][name + "_adam"] = r
            print(f"   criterio de parada alternativo, {name} (Adam): {r['iterations']} iteraciones, {r['seconds'][-1]:.0f} s; "
                  f"rho_c {r['rho_c'][0]:.4f} -> {r['rho_c_final']:.4f}, s_c {r['s_c_final']:.4f}", flush=True)
    out["optimization_seconds"] = time.perf_counter() - t_start

    # comparacion: mejor partida admisible frente al mejor cuadrado y a Rankine-Hugoniot
    done = {k: v for k, v in out["runs"].items() if "rho_c_final" in v}
    ok = {k: v for k, v in done.items() if v["cfl_max_final"] <= drive.CFL_WARNING
          and v["rho_min_final"] > 0.0 and v["p_min_final"] > 0.0 and np.isfinite(v["rho_c_final"])}
    best = max(ok, key=lambda k: ok[k]["rho_c_final"])
    names = list(done)
    out["same_pulse"] = dict(
        rho_c={k: done[k]["rho_c_final"] for k in names},
        max_fraction_difference={f"{a}-{b}": float(np.abs(np.array(done[a]["fractions"])
                                                          - np.array(done[b]["fractions"])).max())
                                 for i, a in enumerate(names) for b in names[i + 1:]})
    theta_sq = drive.theta_from_fractions(np.asarray(
        ((np.arange(K) >= row["best_start"] - 1) & (np.arange(K) < row["best_start"] - 1 + row["best_length"]))
        / row["best_length"]))
    h_opt = rows_fn(np.asarray(done[best]["theta"]))
    h_sq = rows_fn(theta_sq)
    sh_opt, sh_sq = _pulso_shock(pr, h_opt, pr["e_tot"]), _pulso_shock(pr, h_sq, pr["e_tot"])
    gamma = pr["gamma"]
    out["best"] = best
    out["comparison"] = dict(
        optimum=dict(rho_c=done[best]["rho_c_final"], s_c=done[best]["s_c_final"], shock=sh_opt,
                     zones=_pulso_zones(pr, h_opt), shape=done[best]["shape"]),
        square=dict(start=row["best_start"], length=row["best_length"], rho_c=float(h_sq["rho_c"][-1]),
                    s_c=float(h_sq["s_c"][-1]), shock=sh_sq),
        limits=dict(single_shock_mach_infinity=float(shock.density_ratio(1e8, gamma)),
                    reflected_mach_infinity=float(shock.reflected_ratios(1e8, gamma)[0])),
        rho_c_gain=done[best]["rho_c_final"] / float(h_sq["rho_c"][-1]) - 1.0,
        success_more_density=bool(done[best]["rho_c_final"] > float(h_sq["rho_c"][-1])),
        success_less_entropy=bool(done[best]["s_c_final"] < float(h_sq["s_c"][-1])))
    out["comparison"]["success"] = bool(out["comparison"]["success_more_density"]
                                        and out["comparison"]["success_less_entropy"])
    skip_t, skip_xt = 2, 10
    out["history"] = dict(
        t=((np.arange(pr["nsteps"]) + 1) * pr["dt"])[skip_t - 1::skip_t].tolist(), xt_skip=skip_xt,
        **{f"{q}_{name}": np.asarray(h[q])[skip_t - 1::skip_t].tolist()
           for name, h in (("optimo", h_opt), ("cuadrado", h_sq)) for q in ("rho_c", "s_c")},
        **{f"p_row_{name}": np.round(np.asarray(h["p_row"])[skip_xt - 1::skip_xt], 6).tolist()
           for name, h in (("optimo", h_opt), ("cuadrado", h_sq))})
    out["seconds"] = time.perf_counter() - t_start
    _dump("pulso_fuerte.json", out)
    c = out["comparison"]
    print(f"   mejor partida: {best}. rho_c {c['optimum']['rho_c']:.4f} frente a {c['square']['rho_c']:.4f} del "
          f"mejor cuadrado ({c['rho_c_gain']:+.2%}); s_c {c['optimum']['s_c']:.4f} frente a {c['square']['s_c']:.4f}; "
          f"criterio de exito: {c['success']}")
    for name, sh in (("optimo", sh_opt), ("cuadrado", sh_sq)):
        if "mach" in sh:
            print(f"   {name}: Mach del choque de cabeza al llegar al centro {sh['mach']:.3f} (llegada "
                  f"{sh['t_arrival']:.4f}); Rankine-Hugoniot de ese Mach: un choque {sh['rho2_rankine_hugoniot']:.3f}, "
                  f"con reflexion {sh['rho_reflected_rankine_hugoniot']:.3f} (s = {sh['s_reflected_rankine_hugoniot']:.4f})")
        else:
            print(f"   {name}: no se detecta frente entre x = 0.38 y 0.46")
    print(f"   diferencia maxima de fracciones entre partidas: {out['same_pulse']['max_fraction_difference']}")
    print(f"   forma del optimo: {c['optimum']['shape']}")


def plot_pulso_fuerte():
    d = _load("pulso_fuerte.json")
    c, h = d["comparison"], d["history"]
    edges, K = np.array(d["interval_edges"]), d["n_intervals"]
    best = d["runs"][d["best"]]
    k = np.arange(K)
    sq = c["square"]
    square = ((k >= sq["start"] - 1) & (k < sq["start"] - 1 + sq["length"])) / sq["length"]
    t = np.array(h["t"])
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.0))

    ax = axes[0, 0]   # potencia en unidades de la potencia media del pulso, E_tot / T_p
    _pulso_steps(ax, edges, K * square, color=COL["vanleer"],
                label=f"mejor cuadrado (inicio {sq['start']}, duración {sq['length']})")
    method = {"lbfgs": "L-BFGS", "adam": "Adam"}
    run_name = lambda name, r: f"{name.replace('_adam', '')} ({method[r['method']]})"
    _pulso_steps(ax, edges, K * np.array(best["fractions"]), color=COL["vanalbada"],
                label=f"mejor resultado: partida {run_name(d['best'], best)}")
    ax.set_xlabel("tiempo, $t$")
    ax.set_ylabel(r"potencia, $P(t)\,/\,(E_\mathrm{tot}/T_p)$")
    ax.set_title("Potencia de calentamiento")
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    ax = axes[0, 1]
    styles = {"cuadrado": "-", "uniforme": "--", "rampa": "-.", "aleatoria": ":"}
    for name, r in d["runs"].items():
        if "rho_c" in r:
            ax.plot(np.arange(len(r["rho_c"])), r["rho_c"], styles.get(name.replace("_adam", ""), "-"),
                    color=COL["vanalbada"] if name == d["best"] else COL["forward"],
                    label=f"{run_name(name, r)}: {r['rho_c_final']:.3f}")
    ax.axhline(sq["rho_c"], color=COL["vanleer"], lw=1, label=f"mejor cuadrado: {sq['rho_c']:.3f}")
    ax.set_xlabel("iteración")
    ax.set_ylabel(r"densidad central final, $\rho_c(T)$")
    ax.set_title("Historia de la optimización")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[0, 2]
    ax.plot(t, h["rho_c_cuadrado"], color=COL["vanleer"], label="mejor cuadrado")
    ax.plot(t, h["rho_c_optimo"], color=COL["vanalbada"], label="mejor resultado")
    ax.axvline(d["t_end"], color=COL["exacta"], ls=":", lw=1)
    ax.set_xlabel("tiempo, $t$")
    ax.set_ylabel(r"densidad central, $\rho_c$")
    ax.set_title("Densidad media en $|x - 0{,}5| < 0{,}02$")
    ax.legend(frameon=False, fontsize=8)
    ax.set_xlim(0.3, d["t_end"] * 1.01)

    p_all = np.log10(np.concatenate([np.array(h["p_row_cuadrado"]), np.array(h["p_row_optimo"])]))
    for ax, key, title in ((axes[1, 0], "cuadrado", "mejor cuadrado"), (axes[1, 1], "optimo", "mejor resultado")):
        im = ax.imshow(np.log10(np.array(h[f"p_row_{key}"])), origin="lower", aspect="auto",
                       extent=(0, 1, 0, d["t_end"]), cmap="magma", vmin=p_all.min(), vmax=p_all.max())
        fig.colorbar(im, ax=ax, label=r"presión, $\log_{10} p$")
        ax.axvline(0.5, color="w", ls=":", lw=0.8)
        ax.set_xlabel("$x$")
        ax.set_ylabel("tiempo, $t$")
        ax.set_title(f"Diagrama $x$–$t$ de la presión ({title})")

    ax = axes[1, 2]
    ax.plot(t, h["s_c_cuadrado"], color=COL["vanleer"], label="mejor cuadrado")
    ax.plot(t, h["s_c_optimo"], color=COL["vanalbada"], label="mejor resultado")
    ax.axvline(d["t_end"], color=COL["exacta"], ls=":", lw=1)
    ax.set_xlabel("tiempo, $t$")
    ax.set_ylabel(r"entropía central, $p/\rho^{\gamma}$")
    ax.set_title("Entropía media en $|x - 0{,}5| < 0{,}02$")
    ax.legend(frameon=False, fontsize=8)
    ax.set_xlim(0.3, d["t_end"] * 1.01)
    fig.suptitle(rf"Pulso fuerte ($E_\mathrm{{tot}} = {d['e_tot']:g}$, $T_p = {d['t_pulse']:g}$, "
                 rf"$K = {K}$, 256 × 4, {d['nsteps']} pasos, $\gamma = 5/3$, van Albada)")
    _save(fig, "pulso_fuerte.png")


PULSO_ACTIVE = 1e-3   # un intervalo es "activo" si su fraccion de energia pasa de 1e-3


def _pulso_simplex_conditions(pr, grad_fn, fractions):
    """Condiciones de optimo en el simplex para un reparto de energia dado:
    derivadas d rho_c / d P_k, multiplicador lambda (media de las derivadas de
    los intervalos activos ponderada por su fraccion), mayor exceso de un
    intervalo apagado sobre lambda y dispersion entre los activos."""
    import jax.numpy as jnp

    s = np.asarray(fractions)
    dt_k = pr["steps_per_interval"] * pr["dt"]
    d = np.asarray(grad_fn(jnp.asarray(pr["e_tot"] * s / dt_k)))     # d rho_c / d P_k
    active = s > PULSO_ACTIVE
    lam = float(np.sum(s[active] * d[active]) / np.sum(s[active]))
    excess = np.where(active, -np.inf, d - lam)
    k = int(np.argmax(excess))
    spread = float(d[active].max() - d[active].min())
    # ganancia de primer orden al pasar una fraccion de energia eps de los activos al intervalo k:
    # d rho_c = eps (E_tot / Dt_k) (d_k - lambda)
    return dict(d_rho_c_d_power=d.tolist(), fractions=s.tolist(), active=(np.nonzero(active)[0] + 1).tolist(),
                multiplier=lam, max_inactive_excess=float(excess[k]), max_inactive_interval=k + 1,
                max_inactive_fraction=float(s[k]), max_inactive_excess_over_multiplier=float(excess[k] / lam),
                n_inactive_above_multiplier=int((excess > 0).sum()),
                inactive_above_multiplier=(np.nonzero(excess > 0)[0] + 1).tolist(),
                active_spread=spread, active_spread_over_multiplier=spread / lam,
                active_max_interval=int(np.nonzero(active)[0][np.argmax(d[active])]) + 1,
                active_min_interval=int(np.nonzero(active)[0][np.argmin(d[active])]) + 1,
                first_order_gain_per_percent=float(0.01 * pr["e_tot"] / dt_k * excess[k]),
                is_simplex_optimum=bool(excess[k] <= 1e-6 * abs(lam) and spread <= 1e-6 * abs(lam)))


def compute_pulso_simplex():
    """Punto 1: son optimos del simplex los puntos finales de G2.3?"""
    import jax

    from dcfd import drive

    pr, _ = _pulso_strong_problem()
    grad_fn = jax.jit(jax.grad(lambda p_k: drive.central_density_of_power(pr, p_k)))
    runs = _load("pulso_fuerte.json")["runs"]
    out = dict(e_tot=pr["e_tot"], n_intervals=pr["n_intervals"], active_threshold=PULSO_ACTIVE, points={})
    for name, r in runs.items():
        if "fractions" not in r:
            continue
        c = _pulso_simplex_conditions(pr, grad_fn, r["fractions"])
        c["rho_c"] = r["rho_c_final"]
        out["points"][name] = c
        print(f"   {name}: activos {c['active']}; lambda = {c['multiplier']:.5f}; mayor exceso de un apagado "
              f"{c['max_inactive_excess']:+.5f} ({c['max_inactive_excess_over_multiplier']:+.1%} de lambda) en el "
              f"intervalo {c['max_inactive_interval']} (s = {c['max_inactive_fraction']:.1e}); apagados por encima "
              f"de lambda: {c['inactive_above_multiplier']}; dispersion entre activos {c['active_spread']:.2e} "
              f"({c['active_spread_over_multiplier']:.1e} de lambda; mayor en el {c['active_max_interval']}, menor "
              f"en el {c['active_min_interval']}); optimo del simplex: {c['is_simplex_optimum']}")
    _dump("pulso_simplex.json", out)


PULSO_RAMP = dict(iters=211)   # las iteraciones de Adam desde el mejor cuadrado; sin corte por reloj


def compute_pulso_rampa():
    """Punto 2: Adam desde la partida rampa, mismas iteraciones que las otras
    dos de Adam. Se guarda aparte (pulso_fuerte_rampa.json), sin tocar pulso_fuerte.json."""
    import time

    import jax

    from dcfd import drive

    t_start = time.perf_counter()
    pr, row = _pulso_strong_problem()
    base = _load("pulso_fuerte.json")
    loss = drive.make_loss(pr, base["scale"])
    summary_fn = jax.jit(lambda th: drive.summary(drive.simulate_history(pr, th)[1]))
    rows_fn = jax.jit(lambda th: drive.simulate_history(pr, th, rows=True)[1])
    r = _pulso_optimize(pr, loss, summary_fn, _pulso_starts(pr, row)["rampa"], "adam",
                       PULSO_RAMP["iters"], float("inf"))
    r["start_fractions"] = np.asarray(jax.nn.softmax(_pulso_starts(pr, row)["rampa"])).tolist()
    r["shape"] = _pulso_shape(r["fractions"])
    drive.check_physical(dict(cfl_max=r["cfl_max_along"], rho_min=r["rho_min_along"],
                              p_min=min(r["p_min"])), "pulso_rampa, a lo largo de la optimizacion")
    h = rows_fn(np.asarray(r["theta"]))
    others = {k: v for k, v in base["runs"].items() if "fractions" in v}
    skip_t, skip_xt = 2, 10
    out = dict(e_tot=pr["e_tot"], settings=dict(PULSO_RAMP, adam_lr=PULSO_ALT_STOP["adam_lr"]), run=r,
               shock=_pulso_shock(pr, h, pr["e_tot"]), zones=_pulso_zones(pr, h),
               max_fraction_difference={k: float(np.abs(np.array(v["fractions"]) - np.array(r["fractions"])).max())
                                        for k, v in others.items()},
               rho_c_others={k: v["rho_c_final"] for k, v in others.items()},
               history=dict(t=((np.arange(pr["nsteps"]) + 1) * pr["dt"])[skip_t - 1::skip_t].tolist(),
                            rho_c=np.asarray(h["rho_c"])[skip_t - 1::skip_t].tolist(),
                            s_c=np.asarray(h["s_c"])[skip_t - 1::skip_t].tolist(),
                            p_row=np.round(np.asarray(h["p_row"])[skip_xt - 1::skip_xt], 6).tolist()),
               seconds=time.perf_counter() - t_start)
    _dump("pulso_fuerte_rampa.json", out)
    rc = np.array(r["rho_c"])
    print(f"   rampa (Adam): {r['iterations']} iteraciones, {r['seconds'][-1]:.0f} s, parada: {r['stop']}; "
          f"rho_c {rc[0]:.4f} -> {r['rho_c_final']:.4f}, s_c {r['s_c_final']:.4f}; CFL maximo final "
          f"{r['cfl_max_final']:.3f}, en el camino {r['cfl_max_along']:.3f} (iteracion {int(np.argmax(r['cfl_max']))}); "
          f"rho minima en el camino {r['rho_min_along']:.4f}; subida media de las ultimas 10 iteraciones "
          f"{(rc[-1] - rc[-11]) / 10:.1e}")
    print(f"   forma: {r['shape']}")
    print(f"   distancia maxima de fracciones a las otras: {out['max_fraction_difference']}")


def plot_pulso_rampa():
    """Figura de G2 con la partida rampa anadida (pulso_fuerte_rampa.png; la
    figura anterior, pulso_fuerte.png, no se toca)."""
    d, ramp = _load("pulso_fuerte.json"), _load("pulso_fuerte_rampa.json")
    c, h, r = d["comparison"], d["history"], ramp["run"]
    edges, K = np.array(d["interval_edges"]), d["n_intervals"]
    k = np.arange(K)
    sq = c["square"]
    square = ((k >= sq["start"] - 1) & (k < sq["start"] - 1 + sq["length"])) / sq["length"]
    method = {"lbfgs": "L-BFGS", "adam": "Adam"}
    runs = {f"{name.replace('_adam', '')} ({method[v['method']]})": v for name, v in d["runs"].items()
            if "rho_c" in v}
    runs["rampa (Adam)"] = r
    colors = dict(zip(runs, (COL["forward"], COL["vanalbada"], COL["minmod"], COL["reg"])))
    t = np.array(h["t"])
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.0))

    ax = axes[0, 0]
    _pulso_steps(ax, edges, K * square, color=COL["vanleer"], lw=2,
                label=f"mejor cuadrado (inicio {sq['start']}, duración {sq['length']})")
    for name, v in runs.items():
        _pulso_steps(ax, edges, K * np.array(v["fractions"]), color=colors[name], label=name,
                    lw=1.6 if "L-BFGS" not in name else 1.0)
    ax.set_xlabel("tiempo, $t$")
    ax.set_ylabel(r"potencia, $P(t)\,/\,(E_\mathrm{tot}/T_p)$")
    ax.set_title("Potencia de calentamiento al final de cada ejecución")
    ax.set_xlim(0.05, 0.35)
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    ax = axes[0, 1]
    for name, v in runs.items():
        ax.plot(np.arange(len(v["rho_c"])), v["rho_c"], color=colors[name],
                label=f"{name}: {v['rho_c_final']:.3f}")
    ax.axhline(sq["rho_c"], color=COL["vanleer"], lw=1, label=f"mejor cuadrado: {sq['rho_c']:.3f}")
    ax.set_xlabel("iteración")
    ax.set_ylabel(r"densidad central final, $\rho_c(T)$")
    ax.set_title("Historia de la optimización")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[0, 2]
    for name, v in runs.items():
        ax.plot(np.arange(len(v["s_c"])), v["s_c"], color=colors[name], label=f"{name}: {v['s_c_final']:.4f}")
    ax.axhline(sq["s_c"], color=COL["vanleer"], lw=1, label=f"mejor cuadrado: {sq['s_c']:.4f}")
    ax.set_xlabel("iteración")
    ax.set_ylabel(r"entropía central final, $p/\rho^{\gamma}$ en $T$")
    ax.set_title("Entropía central a lo largo de la optimización")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 0]
    best_name = f"{d['best'].replace('_adam', '')} ({method[d['runs'][d['best']]['method']]})"
    ax.plot(t, h["rho_c_cuadrado"], color=COL["vanleer"], label="mejor cuadrado")
    ax.plot(t, h["rho_c_optimo"], color=colors[best_name], label=best_name)
    ax.plot(ramp["history"]["t"], ramp["history"]["rho_c"], color=colors["rampa (Adam)"], label="rampa (Adam)")
    ax.axvline(d["t_end"], color=COL["exacta"], ls=":", lw=1)
    ax.set_xlabel("tiempo, $t$")
    ax.set_ylabel(r"densidad central, $\rho_c$")
    ax.set_title("Densidad media en $|x - 0{,}5| < 0{,}02$")
    ax.set_xlim(0.3, d["t_end"] * 1.01)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 1]
    ax.plot(t, h["s_c_cuadrado"], color=COL["vanleer"], label="mejor cuadrado")
    ax.plot(t, h["s_c_optimo"], color=colors[best_name], label=best_name)
    ax.plot(ramp["history"]["t"], ramp["history"]["s_c"], color=colors["rampa (Adam)"], label="rampa (Adam)")
    ax.axvline(d["t_end"], color=COL["exacta"], ls=":", lw=1)
    ax.set_xlabel("tiempo, $t$")
    ax.set_ylabel(r"entropía central, $p/\rho^{\gamma}$")
    ax.set_title("Entropía media en $|x - 0{,}5| < 0{,}02$")
    ax.set_xlim(0.3, d["t_end"] * 1.01)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 2]
    p_all = np.log10(np.concatenate([np.array(h["p_row_cuadrado"]), np.array(h["p_row_optimo"])]))
    im = ax.imshow(np.log10(np.array(ramp["history"]["p_row"])), origin="lower", aspect="auto",
                   extent=(0, 1, 0, d["t_end"]), cmap="magma", vmin=p_all.min(), vmax=p_all.max())
    fig.colorbar(im, ax=ax, label=r"presión, $\log_{10} p$")
    ax.axvline(0.5, color="w", ls=":", lw=0.8)
    ax.set_xlabel("$x$")
    ax.set_ylabel("tiempo, $t$")
    ax.set_title("Diagrama $x$–$t$ de la presión (rampa, Adam)")
    fig.suptitle(rf"Pulso fuerte con la partida rampa ($E_\mathrm{{tot}} = {d['e_tot']:g}$, $T_p = {d['t_pulse']:g}$, "
                 rf"$K = {K}$, 256 × 4, {d['nsteps']} pasos)")
    _save(fig, "pulso_fuerte_rampa.png")


def _no_compute():
    """Para las partes que solo dibujan (no hay nada que calcular)."""


def plot_esquema_muscl():
    """Figura 1 del informe: esquema explicativo de la reconstruccion MUSCL.
    No es un resultado del solver; la dibuja tools/esquema_muscl.py."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("esquema_muscl", ROOT / "tools" / "esquema_muscl.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.dibujar(OUT / "esquema_muscl.png")


def _no_plot():
    pass


# Partes por grupos. Cada parte: (calculo, dibujo, que genera en results/).
# Tiempos de la ejecucion completa del 2026-12-05 (portatil enchufado, CPU).
def compute_pulso_debil_512():
    """Decision 3: los 24 G_k del caso debil (toda la energia en un intervalo
    cada vez) con nx = 512 y el mismo CFL, frente a los de la malla de 256."""
    import jax

    from dcfd import drive

    nx = 512
    pr = drive.make_problem(PULSO_E_WEAK, nx=nx, nsteps=640 * nx // 256)
    K = pr["n_intervals"]
    summary_fn = jax.jit(lambda th: drive.summary(drive.simulate_history(pr, th)[1]))
    thetas = drive.theta_from_fractions(np.eye(K))
    res = _pulso_many(summary_fn, [(thetas[k],) for k in range(K)])
    single = {q: np.array([float(r[q]) for r in res]) for q in ("rho_c", "cfl_max", "rho_min", "p_min")}
    drive.check_physical(single, "pulso_debil_512, un intervalo")
    centers = (np.arange(K) + 0.5) * pr["steps_per_interval"] * pr["dt"]

    def block(G):
        G = np.asarray(G)
        order = np.argsort(G)[::-1]
        i = int(order[0])
        # maximo de la parabola por los tres G_k de alrededor (interpolacion entre
        # medias de intervalo, no el instante optimo de un pulso instantaneo)
        a2, a1, _ = np.polyfit(centers[i - 1:i + 2], G[i - 1:i + 2], 2)
        return dict(G=G.tolist(), argmax_interval=i + 1, second_interval=int(order[1]) + 1,
                    ratio_first_second=float(G[order[0]] / G[order[1]]), G_10_over_G_9=float(G[9] / G[8]),
                    parabola_peak=float(-a1 / (2.0 * a2)))

    old = _load("pulso_debil.json")
    out = dict(e_tot=PULSO_E_WEAK, n_intervals=K, interval_centers=centers.tolist(),
               nx512=dict(nx=nx, nsteps=pr["nsteps"], dt=pr["dt"], steps_per_interval=pr["steps_per_interval"],
                          cfl_max=float(single["cfl_max"].max()), **block(single["rho_c"] - 1.0)),
               nx256=dict(nx=old["nx"], nsteps=old["nsteps"], dt=old["dt"],
                          steps_per_interval=old["steps_per_interval"], **block(old["G"])))
    g5, g2 = np.array(out["nx512"]["G"]), np.array(out["nx256"]["G"])
    out["max_relative_difference_G"] = float(np.abs(g5 - g2).max() / g2.max())
    _dump("pulso_debil_512.json", out)
    for name in ("nx256", "nx512"):
        b = out[name]
        print(f"   {name}: {b['nsteps']} pasos; argmax de G_k en el intervalo {b['argmax_interval']}, segundo el "
              f"{b['second_interval']}; G_10 / G_9 = {b['G_10_over_G_9']:.4f}; maximo de la parabola por los "
              f"tres G_k de alrededor en t = {b['parabola_peak']:.4f}")
    print(f"   intervalos 8 a 12, nx = 256: {['%.4e' % v for v in g2[7:12]]}")
    print(f"   intervalos 8 a 12, nx = 512: {['%.4e' % v for v in g5[7:12]]}")
    print(f"   diferencia maxima entre mallas, relativa al mayor G_k: {out['max_relative_difference_G']:.2e}; "
          f"CFL maximo en 512: {out['nx512']['cfl_max']:.4f}")


PULSO_RESTART = dict(mix=0.01, budget_s=900.0)   # limite de 20 min con compilacion y diagnosticos


def compute_pulso_reinicio():
    """Decision 2 (opcional): L-BFGS reiniciado desde su punto final de G2.3
    mezclado con un 1 % de energia uniforme. Vuelve a subir?"""
    import time

    import jax

    from dcfd import drive

    t_start = time.perf_counter()
    pr, _ = _pulso_strong_problem()
    base = _load("pulso_fuerte.json")
    K = pr["n_intervals"]
    old = base["runs"]["cuadrado"]
    mix = PULSO_RESTART["mix"]
    start = (1.0 - mix) * np.asarray(old["fractions"]) + mix / K
    loss = drive.make_loss(pr, base["scale"])
    summary_fn = jax.jit(lambda th: drive.summary(drive.simulate_history(pr, th)[1]))
    r = _pulso_optimize(pr, loss, summary_fn, np.log(start), "lbfgs", PULSO_LBFGS["iters_per_start"],
                       PULSO_RESTART["budget_s"])
    r["start_fractions"] = start.tolist()
    r["shape"] = _pulso_shape(r["fractions"])
    drive.check_physical(dict(cfl_max=r["cfl_max_along"], rho_min=r["rho_min_along"],
                              p_min=min(r["p_min"])), "pulso_reinicio, a lo largo de la optimizacion")
    grad_fn = jax.jit(jax.grad(lambda p_k: drive.central_density_of_power(pr, p_k)))
    out = dict(e_tot=pr["e_tot"], settings=dict(PULSO_RESTART, **PULSO_LBFGS), rho_c_before=old["rho_c_final"],
               s_c_before=old["s_c_final"], run=r, simplex=_pulso_simplex_conditions(pr, grad_fn, r["fractions"]),
               max_fraction_difference={k: float(np.abs(np.array(v["fractions"]) - np.array(r["fractions"])).max())
                                        for k, v in base["runs"].items() if "fractions" in v},
               seconds=time.perf_counter() - t_start)
    _dump("pulso_reinicio.json", out)
    c = out["simplex"]
    print(f"   L-BFGS reiniciado: {r['iterations']} iteraciones, {r['evaluations']} evaluaciones, "
          f"{r['seconds'][-1]:.0f} s, parada: {r['stop']}; rho_c antes de mezclar {old['rho_c_final']:.4f}, "
          f"con la mezcla {r['rho_c'][0]:.4f}, final {r['rho_c_final']:.4f}; s_c {r['s_c_final']:.4f}; CFL maximo "
          f"final {r['cfl_max_final']:.3f}, en el camino {r['cfl_max_along']:.3f}; rho minima en el camino "
          f"{r['rho_min_along']:.4f}")
    print(f"   forma: {r['shape']}")
    print(f"   simplex: activos {c['active']}; apagados por encima de lambda: {c['inactive_above_multiplier']} "
          f"(mayor exceso {c['max_inactive_excess_over_multiplier']:+.1%} en el {c['max_inactive_interval']}); "
          f"dispersion entre activos {c['active_spread_over_multiplier']:.1e} de lambda; optimo del simplex: "
          f"{c['is_simplex_optimum']}")
    print(f"   distancia maxima de fracciones a los otros puntos: {out['max_fraction_difference']}")


# --------------------------------------------------------------------- cierre
# Grupo `cierre` (2026-12-08): no se ejecuta por defecto ni con el grupo `pulso`.
PULSO_SLSQP = dict(maxiter=200, ftol=1e-10, cut_s=3600.0,     # corte de 1b (unico uso del reloj en 1b)
                  part_s=5400.0, margin_s=240.0,              # limite de la parte; 1d usa lo que sobre
                  weak_cut_s=1200.0, weak_min_fraction=0.99, weak_min_gain=5.682e-3)


def _pulso_power_tools(pr):
    """Funciones compiladas del problema `pr`, en funcion de la potencia por
    intervalo: (rho_c, d rho_c / d P_k) con checkpointing, y el resumen de la
    simulacion con diagnosticos."""
    import jax

    from dcfd import drive

    vg = jax.jit(jax.value_and_grad(lambda p_k: drive.central_density_of_power(pr, p_k)))
    summary = jax.jit(lambda p_k: drive.summary(drive.simulate_history_of_power(
        pr, drive.power_steps_from_interval_power(pr, p_k))[1]))
    return vg, summary


def _pulso_slsqp_run(pr, tools, f0, scale, cut_s):
    """SLSQP desde f0, con los diagnosticos de cada evaluacion, y las medidas
    del punto final (1c): CFL maximo, rho y p minimas y condiciones del simplex."""
    from dcfd import drive

    vg, summary = tools
    diag = lambda f: _pulso_summary_dict(summary(drive.interval_power(pr, f)))
    r = drive.maximize_on_simplex(pr, f0, scale, maxiter=PULSO_SLSQP["maxiter"], ftol=PULSO_SLSQP["ftol"],
                                  time_limit=cut_s, value_and_grad_power=vg,
                                  diagnostics=lambda f: {k: v for k, v in diag(f).items() if k != "rho_c"})
    f = np.asarray(r["fractions"])
    s = diag(f)
    r["start_fractions"] = np.asarray(f0).tolist()
    r["final"] = dict(summary=s, physical=bool(drive.check_physical(s, "pulso_slsqp, punto final")),
                      cfl_ok=bool(s["cfl_max"] <= drive.CFL_WARNING),
                      sum_minus_1=float(f.sum() - 1.0), min_fraction=float(f.min()),
                      n_exact_zeros=int((f == 0.0).sum()), shape=_pulso_shape(f),
                      simplex=_pulso_simplex_conditions(pr, lambda p_k: vg(p_k)[1], f))
    ev = r["evaluations"]
    ok = [i for i, e in enumerate(ev) if abs(sum(e["fractions"]) - 1.0) < 1e-9 and min(e["fractions"]) >= 0.0
          and np.isfinite(e["rho_c"])]
    r["best_evaluation"] = max(ok, key=lambda i: ev[i]["rho_c"]) if ok else None
    r["cfl_max_along"] = float(max(e["cfl_max"] for e in ev)) if ev else None
    r["rho_min_along"] = float(min(e["rho_min"] for e in ev)) if ev else None
    return r


def _pulso_slsqp_print(name, r):
    s, c, ev = r["final"]["summary"], r["final"]["simplex"], r["evaluations"]
    best = "-" if r["best_evaluation"] is None else f"{ev[r['best_evaluation']]['rho_c']:.6f} (evaluacion {r['best_evaluation'] + 1})"
    print(f"   {name}: {r['n_iterations']} iteraciones, {r['n_evaluations']} evaluaciones, {r['seconds']:.0f} s; "
          f"cortado por tiempo: {r['cut']}; estado {r['status']} ({r['message']})")
    print(f"      rho_c {ev[0]['rho_c']:.6f} -> {s['rho_c']:.6f}; mejor evaluacion admisible {best}; s_c {s['s_c']:.4f}; "
          f"CFL maximo {s['cfl_max']:.3f} (en el camino {r['cfl_max_along']:.3f}); rho minima {s['rho_min']:.4f}, "
          f"p minima {s['p_min']:.4f}; suma - 1 = {r['final']['sum_minus_1']:.1e}, ceros exactos "
          f"{r['final']['n_exact_zeros']}")
    print(f"      simplex: activos {c['active']}; lambda = {c['multiplier']:.5f}; dispersion entre activos "
          f"{c['active_spread_over_multiplier']:.1e} de lambda; apagados por encima de lambda: "
          f"{c['inactive_above_multiplier']} (mayor exceso {c['max_inactive_excess_over_multiplier']:+.1e} de lambda, "
          f"intervalo {c['max_inactive_interval']}); optimo del simplex (1e-6): {c['is_simplex_optimum']}")


def compute_pulso_slsqp():
    """Cierre, punto 1: maximo de rho_c(T) sobre las fracciones de energia
    (simplex, sin softmax) con SLSQP. a) prueba en el caso debil; b) y c) caso
    fuerte desde el punto de Adam; d) desde uniforme, si sobra tiempo."""
    import time

    from dcfd import drive

    t_start = time.perf_counter()
    cfg = PULSO_SLSQP
    # a) caso debil desde el reparto uniforme
    pr_w = drive.make_problem(PULSO_E_WEAK)
    Kw = pr_w["n_intervals"]
    weak = _pulso_slsqp_run(pr_w, _pulso_power_tools(pr_w), np.full(Kw, 1.0 / Kw), drive.uniform_scale(pr_w),
                           cfg["weak_cut_s"])
    fw = np.asarray(weak["fractions"])
    weak["ok"] = bool(fw[9] > cfg["weak_min_fraction"]
                      and weak["final"]["summary"]["rho_c"] - 1.0 >= cfg["weak_min_gain"])
    out = dict(settings=cfg, weak=weak)
    _pulso_slsqp_print("a) caso debil desde uniforme", weak)
    print(f"      fraccion del intervalo 10: {fw[9]:.6f}; rho_c - 1 = {weak['final']['summary']['rho_c'] - 1.0:.6e}; "
          f"prueba superada: {weak['ok']}", flush=True)
    if not weak["ok"]:
        _dump("pulso_slsqp.json", out)
        sys.exit("pulso_slsqp: la prueba del caso debil falla; no se lanza el caso fuerte")

    # b) y c) caso fuerte desde el punto de Adam
    pr, row = _pulso_strong_problem()
    K = pr["n_intervals"]
    base = _load("pulso_fuerte.json")
    ref = _load("pulso_simplex.json")["points"]["cuadrado_adam"]
    scale = drive.uniform_scale(pr)
    tools = _pulso_power_tools(pr)
    out.update(e_tot=pr["e_tot"], nsteps=pr["nsteps"], n_intervals=K, t_pulse=pr["t_pulse"], t_end=pr["t_end"],
               scale=scale, interval_edges=(np.arange(K + 1) * pr["steps_per_interval"] * pr["dt"]).tolist(),
               reference=dict(adam_fractions=base["runs"]["cuadrado_adam"]["fractions"],
                              adam_rho_c=base["runs"]["cuadrado_adam"]["rho_c_final"],
                              adam_s_c=base["runs"]["cuadrado_adam"]["s_c_final"],
                              adam_d_rho_c_d_power=ref["d_rho_c_d_power"], adam_multiplier=ref["multiplier"],
                              square_fractions=base["runs"]["cuadrado"]["start_fractions"],
                              square_rho_c=base["runs"]["cuadrado"]["rho_c"][0]),
               runs={})
    r = _pulso_slsqp_run(pr, tools, base["runs"]["cuadrado_adam"]["fractions"], scale, cfg["cut_s"])
    r["max_fraction_difference_to_adam"] = float(np.abs(np.asarray(r["fractions"])
                                                        - np.asarray(out["reference"]["adam_fractions"])).max())
    out["runs"]["adam"] = r
    _dump("pulso_slsqp.json", out)
    _pulso_slsqp_print("b) caso fuerte desde el punto de Adam", r)
    print(f"      distancia maxima de fracciones al punto de Adam: {r['max_fraction_difference_to_adam']:.4f}",
          flush=True)

    # d) desde uniforme, con el tiempo que quede del limite de la parte
    left = cfg["part_s"] - cfg["margin_s"] - (time.perf_counter() - t_start)
    if left > 300.0:
        r2 = _pulso_slsqp_run(pr, tools, np.full(K, 1.0 / K), scale, left)
        r2["time_available_s"] = left
        r2["max_fraction_difference_to_adam"] = float(np.abs(np.asarray(r2["fractions"])
                                                             - np.asarray(out["reference"]["adam_fractions"])).max())
        r2["max_fraction_difference_to_run_adam"] = float(np.abs(np.asarray(r2["fractions"])
                                                                 - np.asarray(r["fractions"])).max())
        out["runs"]["uniforme"] = r2
        _pulso_slsqp_print(f"d) caso fuerte desde uniforme (tiempo disponible {left:.0f} s)", r2)
        print(f"      distancia maxima de fracciones al punto de b): {r2['max_fraction_difference_to_run_adam']:.4f}")
    else:
        out["uniforme_skipped"] = f"quedaban {left:.0f} s del limite de la parte"
        print(f"   d) no se lanza: {out['uniforme_skipped']}")
    out["seconds"] = time.perf_counter() - t_start
    _dump("pulso_slsqp.json", out)


def plot_pulso_slsqp():
    d = _load("pulso_slsqp.json")
    if "runs" not in d:
        print("   pulso_slsqp.json no tiene el caso fuerte: no se dibuja")
        return
    ref, K, edges = d["reference"], d["n_intervals"], np.array(d["interval_edges"])
    names = {"adam": "SLSQP desde el punto de Adam", "uniforme": "SLSQP desde uniforme"}
    colors = {"adam": COL["vanalbada"], "uniforme": COL["reg"]}
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6))

    ax = axes[0]   # potencia en unidades de la potencia media del pulso, E_tot / T_p
    _pulso_steps(ax, edges, K * np.array(ref["square_fractions"]), color=COL["vanleer"], lw=1.2,
                label=f"mejor cuadrado: {ref['square_rho_c']:.4f}")
    _pulso_steps(ax, edges, K * np.array(ref["adam_fractions"]), color=COL["forward"],
                label=f"Adam (211 iteraciones): {ref['adam_rho_c']:.4f}")
    for name, r in d["runs"].items():   # las dos pueden coincidir: la primera, mas gruesa
        _pulso_steps(ax, edges, K * np.array(r["fractions"]), color=colors[name], lw=3.0 if name == "adam" else 1.2,
                    label=f"{names[name]}: {r['final']['summary']['rho_c']:.4f}")
    ax.set_xlabel("tiempo, $t$")
    ax.set_ylabel(r"potencia, $P(t)\,/\,(E_\mathrm{tot}/T_p)$")
    ax.set_title(r"Potencia de calentamiento y $\rho_c(T)$")
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    ax = axes[1]
    lo = ref["square_rho_c"]
    for name, r in d["runs"].items():
        rho = np.array([e["rho_c"] for e in r["evaluations"]])
        n = np.arange(1, len(rho) + 1)
        ax.plot(n, rho, ".", color=colors[name], ms=3, alpha=0.5)
        ax.plot(n, np.maximum.accumulate(rho), "-", color=colors[name],
                label=f"{names[name]} ({r['n_iterations']} iteraciones, {r['n_evaluations']} evaluaciones"
                      f"{', cortado por tiempo' if r['cut'] else ''})")
    ax.axhline(ref["adam_rho_c"], color=COL["forward"], lw=1, label="Adam")
    ax.axhline(ref["square_rho_c"], color=COL["vanleer"], lw=1, label="mejor cuadrado")
    ax.set_ylim(lo - 0.05, None)
    ax.set_xlabel("evaluación (puntos: cada una; línea: mejor hasta ese momento)")
    ax.set_ylabel(r"densidad central final, $\rho_c(T)$")
    ax.set_title("Historia de SLSQP")
    ax.legend(frameon=False, fontsize=7, loc="lower right")

    ax = axes[2]
    k = np.arange(1, K + 1)
    ax.plot(k, ref["adam_d_rho_c_d_power"], "o-", color=COL["forward"], ms=3, label="Adam")
    for name, r in d["runs"].items():
        c = r["final"]["simplex"]
        dd = np.array(c["d_rho_c_d_power"])
        act = np.array(c["active"]) - 1
        ms = 8 if name == "adam" else 4
        ax.plot(k, dd, "-", color=colors[name], lw=1)
        ax.plot(k[act], dd[act], "o", color=colors[name], ms=ms,
                label=f"{names[name]} (relleno: activos; dispersión {c['active_spread_over_multiplier']:.1e} $\\lambda$)")
        off = np.setdiff1d(np.arange(K), act)
        ax.plot(k[off], dd[off], "o", color=colors[name], ms=ms, mfc="w")
        ax.axhline(c["multiplier"], color=colors[name], ls=":", lw=1)
    ax.set_xlabel("intervalo $k$")
    ax.set_ylabel(r"$\partial\rho_c/\partial P_k$")
    ax.set_title("Derivadas por intervalo en el punto final (punteado: $\\lambda$)")
    ax.legend(frameon=False, fontsize=7, loc="center")
    fig.suptitle(rf"Pulso fuerte en el símplex, sin softmax ($E_\mathrm{{tot}} = {d['e_tot']:g}$, $K = {K}$, "
                 rf"256 × 4, {d['nsteps']} pasos)")
    _save(fig, "pulso_slsqp.png")


# Malla del caso fuerte. Referencia: script independiente en NumPy (numpy_reference
# mas la fuente), dado en las instrucciones.
PULSO_MESH_NX = (256, 512, 1024)
PULSO_MESH_T_EXT = 0.6
PULSO_MESH_NUMPY = {"cuadrado": {256: 2.4633203786, 512: 2.4764937849, 1024: 2.4881582074},
                   "adam": {256: 2.5919407476, 512: 2.6129091122, 1024: 2.6188488198}}


def compute_pulso_malla():
    """Cierre, punto 2: los pulsos ya encontrados, evaluados SIN optimizar con
    nx = 256, 512 y 1024 (mismo CFL de partida, misma fuente, misma ventana), y
    el maximo de rho_c en el tiempo siguiendo sin fuente hasta t = 0.6."""
    import time

    import jax
    import jax.numpy as jnp

    from dcfd import drive

    t_start = time.perf_counter()
    pr0, _ = _pulso_strong_problem()
    runs = _load("pulso_fuerte.json")["runs"]
    pulses = {"cuadrado": runs["cuadrado"]["start_fractions"], "adam": runs["cuadrado_adam"]["fractions"]}
    if _path("pulso_slsqp.json").exists() and "runs" in _load("pulso_slsqp.json"):
        pulses["slsqp"] = _load("pulso_slsqp.json")["runs"]["adam"]["fractions"]
    out = dict(e_tot=pr0["e_tot"], t_end=pr0["t_end"], t_extended=PULSO_MESH_T_EXT, n_intervals=pr0["n_intervals"],
               fractions=pulses, numpy_reference={k: {str(n): v for n, v in d.items()}
                                                  for k, d in PULSO_MESH_NUMPY.items()}, rows=[])
    for nx in PULSO_MESH_NX:
        m = nx // 256
        pr = drive.make_problem(pr0["e_tot"], nx=nx, nsteps=pr0["nsteps"] * m, t_pulse=pr0["t_pulse"],
                                n_intervals=pr0["n_intervals"])
        n_ext = int(round(PULSO_MESH_T_EXT / pr["dt"]))
        hist = jax.jit(lambda power: drive.simulate_history_of_power(pr, power)[1])
        t = (np.arange(n_ext) + 1) * pr["dt"]
        for name, f in pulses.items():
            t0 = time.perf_counter()
            power = jnp.concatenate([drive.power_steps_from_interval_power(pr, drive.interval_power(pr, f)),
                                     jnp.zeros(n_ext - pr["nsteps"])])
            h = {k: np.asarray(v) for k, v in hist(power).items()}
            n, i = pr["nsteps"], int(np.argmax(h["rho_c"]))
            a2, a1, a0 = np.polyfit(t[i - 1:i + 2] - t[i], h["rho_c"][i - 1:i + 2], 2) if 0 < i < n_ext - 1 \
                else (np.nan, np.nan, np.nan)
            ref = PULSO_MESH_NUMPY.get(name, {}).get(nx)
            s = dict(cfl_max=float(h["cfl"][:n].max()), rho_min=float(h["rho_min"][:n].min()),
                     p_min=float(h["p_min"][:n].min()))
            r = dict(pulse=name, nx=nx, nsteps=n, nsteps_extended=n_ext, dt=pr["dt"],
                     cells_in_window=int(np.count_nonzero(np.asarray(pr["mask"]))),
                     rho_c=float(h["rho_c"][n - 1]), s_c=float(h["s_c"][n - 1]), **s,
                     cfl_max_extended=float(h["cfl"].max()), physical=bool(drive.check_physical(s, f"pulso_malla {name} {nx}")),
                     rho_c_max=float(h["rho_c"][i]), t_rho_c_max=float(t[i]), max_at_end_of_run=bool(i == n_ext - 1),
                     rho_c_max_parabola=float(a0 - a1 ** 2 / (4.0 * a2)), t_rho_c_max_parabola=float(t[i] - a1 / (2.0 * a2)),
                     s_c_at_max=float(h["s_c"][i]), numpy_reference=ref,
                     difference_to_numpy=None if ref is None else float(h["rho_c"][n - 1] - ref),
                     seconds=time.perf_counter() - t0)
            out["rows"].append(r)
            print(f"   {name:9s} nx = {nx:4d}: rho_c(T) = {r['rho_c']:.10f}"
                  + ("" if ref is None else f" (NumPy {ref:.10f}, dif. {r['difference_to_numpy']:+.1e})")
                  + f"; s_c {r['s_c']:.4f}; CFL maximo {r['cfl_max']:.3f}; maximo en el tiempo {r['rho_c_max']:.6f} "
                    f"en t = {r['t_rho_c_max']:.5f} (parabola {r['t_rho_c_max_parabola']:.5f}); {r['seconds']:.0f} s",
                  flush=True)
    for name in pulses:   # cambio con la malla y ventaja sobre el cuadrado en cada malla
        v = [next(r["rho_c"] for r in out["rows"] if r["pulse"] == name and r["nx"] == nx) for nx in PULSO_MESH_NX]
        out.setdefault("differences", {})[name] = dict(d_256_512=v[1] - v[0], d_512_1024=v[2] - v[1],
                                                       ratio=(v[1] - v[0]) / (v[2] - v[1]))
    sq = {r["nx"]: r["rho_c"] for r in out["rows"] if r["pulse"] == "cuadrado"}
    out["gain_over_square"] = {name: {str(r["nx"]): r["rho_c"] / sq[r["nx"]] - 1.0 for r in out["rows"]
                                      if r["pulse"] == name} for name in pulses if name != "cuadrado"}
    out["max_difference_to_numpy"] = max(abs(r["difference_to_numpy"]) for r in out["rows"]
                                         if r["difference_to_numpy"] is not None)
    out["seconds"] = time.perf_counter() - t_start
    _dump("pulso_malla.json", out)
    print(f"   diferencias 256->512 y 512->1024: { {k: (round(v['d_256_512'], 5), round(v['d_512_1024'], 5)) for k, v in out['differences'].items()} }")
    print(f"   ventaja sobre el cuadrado por malla: { {k: {n: round(x, 5) for n, x in v.items()} for k, v in out['gain_over_square'].items()} }")
    print(f"   mayor diferencia con el script de NumPy: {out['max_difference_to_numpy']:.1e} (cota de las instrucciones 1e-8)")


# Rampa lisa de 3 parametros (t0, t1, p) como referencia del caso fuerte.
PULSO_SMOOTH_RAMP = dict(reference=(0.0, 0.3006, 4.427), reference_rho_c_numpy=2.5045, evaluations=100, p_max=20.0,
                        starts={"referencia": (0.0, 0.3006, 4.427), "lineal": (0.0, 0.45, 1.0),
                                "cuadrado": (0.2375, 0.30, 0.5)},
                        simplex_steps=(0.02, 0.02, 0.5))


def compute_pulso_rampa_lisa():
    """Cierre, punto 3: familia de rampas P(t) ~ (t - t0)^p en [t0, t1], en el
    caso fuerte (malla de 256). a) el punto dado en las instrucciones; b) Nelder-Mead
    desde tres partidas, 100 simulaciones directas cada una; los pulsos con CFL
    maximo > 0.4 se descartan (se les da el peor valor posible)."""
    import time

    from scipy.optimize import minimize

    from dcfd import drive

    t_start = time.perf_counter()
    cfg = PULSO_SMOOTH_RAMP
    pr, _ = _pulso_strong_problem()
    _, summary = _pulso_power_tools(pr)
    T_p = pr["t_pulse"]

    def evaluate(x):
        t0, t1, p = (float(v) for v in x)
        row = dict(t0=t0, t1=t1, p=p, valid=bool(0.0 <= t0 and t1 <= T_p and t1 - t0 > 1e-6 and 0.0 <= p <= cfg["p_max"]))
        if row["valid"]:
            f = drive.ramp_fractions(pr, t0, t1, p)
            row.update(_pulso_summary_dict(summary(drive.interval_power(pr, f))), fractions=f.tolist())
            row["admissible"] = bool(np.isfinite(row["rho_c"]) and row["cfl_max"] <= drive.CFL_WARNING
                                     and row["rho_min"] > 0.0 and row["p_min"] > 0.0)
        else:
            row["admissible"] = False
        return row

    ref = evaluate(cfg["reference"])
    out = dict(e_tot=pr["e_tot"], nx=pr["nx"], nsteps=pr["nsteps"], n_intervals=pr["n_intervals"], t_pulse=T_p,
               settings={k: v for k, v in cfg.items()}, reference=ref,
               reference_difference_to_numpy=ref["rho_c"] - cfg["reference_rho_c_numpy"], runs={})
    print(f"   a) t0 = {ref['t0']}, t1 = {ref['t1']}, p = {ref['p']}: rho_c = {ref['rho_c']:.6f} (NumPy: "
          f"{cfg['reference_rho_c_numpy']}); s_c {ref['s_c']:.4f}; CFL maximo {ref['cfl_max']:.3f}", flush=True)

    class _Done(Exception):
        pass

    for name, x0 in cfg["starts"].items():
        rows = []

        def fun(x):
            if len(rows) >= cfg["evaluations"]:
                raise _Done
            rows.append(evaluate(x))
            return -rows[-1]["rho_c"] if rows[-1]["admissible"] else 0.0   # rho_c > 1 siempre: 0 es el peor valor

        x0 = np.array(x0)
        steps = np.array(cfg["simplex_steps"]) * np.array([1.0, -1.0 if x0[1] + cfg["simplex_steps"][1] > T_p else 1.0, 1.0])
        simplex = np.vstack([x0] + [x0 + steps[i] * np.eye(3)[i] for i in range(3)])
        stop = "100 evaluaciones"
        try:
            res = minimize(fun, x0, method="Nelder-Mead", bounds=[(0.0, T_p), (0.0, T_p), (0.0, cfg["p_max"])],
                           options=dict(initial_simplex=simplex, maxfev=10 * cfg["evaluations"], xatol=1e-10, fatol=1e-13))
            stop = f"Nelder-Mead paro antes: {res.message}"
        except _Done:
            pass
        ok = [i for i, r in enumerate(rows) if r["admissible"]]
        best = max(ok, key=lambda i: rows[i]["rho_c"])
        best_so_far = np.maximum.accumulate([r["rho_c"] if r["admissible"] else -np.inf for r in rows]).tolist()
        out["runs"][name] = dict(start=list(map(float, x0)), initial_simplex=simplex.tolist(), stop=stop,
                                 n_evaluations=len(rows), n_discarded_cfl=int(sum(r["valid"] and not r["admissible"] for r in rows)),
                                 n_invalid=int(sum(not r["valid"] for r in rows)), best_index=best, best=rows[best],
                                 best_so_far=best_so_far, evaluations=rows)
        b = rows[best]
        print(f"   b) partida {name} {tuple(map(float, x0))}: {len(rows)} evaluaciones ({stop}); descartadas por CFL "
              f"{out['runs'][name]['n_discarded_cfl']}, no validas {out['runs'][name]['n_invalid']}; rho_c "
              f"{rows[0]['rho_c']:.4f} -> {b['rho_c']:.6f} en t0 = {b['t0']:.4f}, t1 = {b['t1']:.4f}, p = {b['p']:.3f} "
              f"(evaluacion {best + 1}); s_c {b['s_c']:.4f}; CFL {b['cfl_max']:.3f}", flush=True)
    name = max(out["runs"], key=lambda k: out["runs"][k]["best"]["rho_c"])
    out["best_run"] = name
    out["best"] = dict(out["runs"][name]["best"], shape=_pulso_shape(out["runs"][name]["best"]["fractions"]))
    base = _load("pulso_fuerte.json")["runs"]
    out["comparison"] = dict(square_rho_c=base["cuadrado"]["rho_c"][0], adam_rho_c=base["cuadrado_adam"]["rho_c_final"],
                             best_over_square=out["best"]["rho_c"] / base["cuadrado"]["rho_c"][0] - 1.0,
                             best_over_adam=out["best"]["rho_c"] / base["cuadrado_adam"]["rho_c_final"] - 1.0)
    out["seconds"] = time.perf_counter() - t_start
    _dump("pulso_rampa_lisa.json", out)
    b = out["best"]
    print(f"   mejor rampa (partida {name}): t0 = {b['t0']:.5f}, t1 = {b['t1']:.5f}, p = {b['p']:.4f}; rho_c = "
          f"{b['rho_c']:.6f}, s_c {b['s_c']:.4f}, CFL {b['cfl_max']:.3f}; frente al mejor cuadrado "
          f"{out['comparison']['best_over_square']:+.2%}, frente al punto de Adam {out['comparison']['best_over_adam']:+.2%}")


COST_MESH_NS = (16, 32, 64)
COST_MESH_STEPS = 128


def compute_cost_malla():
    """Cierre, punto 4 (base, no de la ampliacion): tiempo y memoria de forward, grad y
    grad_ckpt con 128 pasos en mallas 16, 32 y 64 (estado suave, gamma = 1.4),
    un proceso por medida. Contrasta si el cociente gradiente / simulacion baja
    en mallas pequenas."""
    from dcfd.cost import run_matrix
    from dcfd.solver import STEP_STORAGE_IN_STATES, split_steps

    if not _cost_measurable("cost_malla"):
        return
    rows = []
    for n in COST_MESH_NS:
        print(f"   malla {n} x {n}")
        rows += run_matrix(n=n, steps=(COST_MESH_STEPS,))
    table = []
    for n in COST_MESH_NS:
        r = {x["mode"]: x for x in rows if x["n"] == n}
        state_mb = 4 * n * n * 8 / 2 ** 20
        table.append(dict(
            n=n, state_mb=state_mb, step_tape_mb_estimate=STEP_STORAGE_IN_STATES * state_mb,
            full_tape_mb_estimate=STEP_STORAGE_IN_STATES * state_mb * COST_MESH_STEPS,
            t_forward=r["forward"]["t_run"], t_grad=r["grad"]["t_run"], t_grad_ckpt=r["grad_ckpt"]["t_run"],
            grad_over_forward=r["grad"]["t_run"] / r["forward"]["t_run"],
            ckpt_over_forward=r["grad_ckpt"]["t_run"] / r["forward"]["t_run"],
            grad_over_ckpt=r["grad"]["t_run"] / r["grad_ckpt"]["t_run"],
            forward_us_per_cell_step=1e6 * r["forward"]["t_run"] / (n * n * COST_MESH_STEPS),
            grad_us_per_cell_step=1e6 * r["grad"]["t_run"] / (n * n * COST_MESH_STEPS),
            ckpt_us_per_cell_step=1e6 * r["grad_ckpt"]["t_run"] / (n * n * COST_MESH_STEPS),
            added_mb={m: r[m]["peak_mb"] - r[m]["base_mb"] for m in r},
            run_spread={m: (max(r[m]["runs"]) - min(r[m]["runs"])) / r[m]["t_run"] for m in r}))
    old = {x["mode"]: x for x in _load("cost.json") if x["n"] == 64 and x["nsteps"] == COST_MESH_STEPS}
    out = dict(nsteps=COST_MESH_STEPS, n_inner_default=split_steps(COST_MESH_STEPS, None)[1],
               on_ac_power=sorted({str(x["on_ac_power"]) for x in rows}), rows=rows, table=table,
               reference_cost_json=dict(grad_over_forward=old["grad"]["t_run"] / old["forward"]["t_run"],
                                        ckpt_over_forward=old["grad_ckpt"]["t_run"] / old["forward"]["t_run"]))
    _dump("cost_malla.json", out)
    print(f"   enchufado en todas las medidas: {out['on_ac_power']}; tramo por defecto: {out['n_inner_default']} paso(s)")
    print("      n   forward (s)  grad (s)  ckpt (s)  grad/fwd  ckpt/fwd  grad/ckpt  mem. grad (MB)  mem. ckpt (MB)  "
          "us/celda/paso fwd, grad, ckpt")
    for t in table:
        print(f"   {t['n']:4d}   {t['t_forward']:.5f}    {t['t_grad']:.5f}  {t['t_grad_ckpt']:.5f}   {t['grad_over_forward']:6.2f}    "
              f"{t['ckpt_over_forward']:6.2f}    {t['grad_over_ckpt']:5.2f}     {t['added_mb']['grad']:8.1f}        "
              f"{t['added_mb']['grad_ckpt']:8.1f}        {t['forward_us_per_cell_step']:.3f}, "
              f"{t['grad_us_per_cell_step']:.3f}, {t['ckpt_us_per_cell_step']:.3f}")
    print(f"   referencia de cost.json (64 x 64, 128 pasos): grad/fwd {out['reference_cost_json']['grad_over_forward']:.2f}, "
          f"ckpt/fwd {out['reference_cost_json']['ckpt_over_forward']:.2f}")


GROUPS = {
    "validacion": "validacion del solver (paso 1)",
    "gradiente": "gradiente con jax.grad frente a diferencias finitas (paso 2)",
    "coste": "memoria y tiempo del gradiente, checkpointing (paso 3); solo Linux",
    "optimizacion": "optimizacion con el gradiente (paso 4)",
    "pulso": "pulso de calentamiento que comprime el centro (src/dcfd/drive.py)",
    "cierre": "cierre de la ampliacion (2026-12-08); no se calcula por defecto ni con el grupo pulso",
}
PARTS = {
    # --- validacion
    "sod": ("validacion", compute_sod, plot_sod, "sod.json, sod.png"),
    "convergence": ("validacion", compute_convergence, plot_convergence,
                    "convergence_<limitador>.txt, convergence.png"),
    "pulse": ("validacion", compute_pulse, plot_pulse, "pulse.png"),
    "toro123": ("validacion", compute_toro123, _no_plot, "toro123.json"),
    "esquema_muscl": ("validacion", _no_compute, plot_esquema_muscl,
                      "esquema_muscl.png (esquema explicativo, figura 1 del informe; tools/esquema_muscl.py)"),
    # --- gradiente
    "gradcheck": ("gradiente", compute_gradcheck, plot_gradcheck,
                  "gradcheck.json, gradcheck.txt, gradcheck.png"),
    "gradcheck_limiters": ("gradiente", compute_gradcheck_limiters, plot_gradcheck_limiters,
                           "gradcheck_limiters.json"),
    "gradcheck_eps": ("gradiente", compute_gradcheck_eps, plot_gradcheck_eps, "gradcheck_eps.json"),
    "gradcheck_long": ("gradiente", compute_gradcheck_long, plot_gradcheck_long, "gradcheck_long.json"),
    # --- coste
    "cost": ("coste", compute_cost, plot_cost, "cost.json, cost.png"),
    "cost_segment": ("coste", compute_cost_segment, _no_plot, "cost_segment.json"),
    # --- optimizacion (opt_hessian necesita opt_field.json: va despues de opt_field)
    "opt_params": ("optimizacion", compute_opt_params, plot_opt_params,
                   "opt_params.json, opt_multistart.json, opt_params.png"),
    "opt_field": ("optimizacion", compute_opt_field, plot_opt_field,
                  "opt_field.json, opt_cost.json, opt_field.png, opt_field_reg.png"),
    "opt_hessian": ("optimizacion", compute_opt_hessian, plot_opt_hessian, "opt_hessian.json"),
    "opt_lbfgs": ("optimizacion", compute_opt_lbfgs, _no_plot, "opt_lbfgs.json"),
    "cfl_history": ("optimizacion", compute_cfl_history, _no_plot, "cfl_history.json"),
    # --- pulso
    "pulso_grad": ("pulso", compute_pulso_grad, _no_plot, "pulso_grad.json"),
    "pulso_medidas": ("pulso", compute_pulso_medidas, _no_plot, "pulso_medidas.json"),
    "pulso_debil": ("pulso", compute_pulso_debil, plot_pulso_debil, "pulso_debil.json, pulso_debil.png"),
    "pulso_barrido": ("pulso", compute_pulso_barrido, _no_plot, "pulso_barrido.json"),
    "pulso_grad_fuerte": ("pulso", compute_pulso_grad_fuerte, _no_plot,
                         "pulso_grad.json (necesita pulso_barrido.json)"),
    "pulso_fuerte": ("pulso", compute_pulso_fuerte, plot_pulso_fuerte,
                    "pulso_fuerte.json, pulso_fuerte.png (necesita pulso_barrido.json)"),
    "pulso_simplex": ("pulso", compute_pulso_simplex, _no_plot, "pulso_simplex.json (necesita pulso_fuerte.json)"),
    "pulso_rampa": ("pulso", compute_pulso_rampa, plot_pulso_rampa,
                   "pulso_fuerte_rampa.json, pulso_fuerte_rampa.png (necesita pulso_fuerte.json)"),
    "pulso_refino": ("pulso", compute_pulso_refino, _no_plot, "pulso_refino.json"),
    "pulso_debil_512": ("pulso", compute_pulso_debil_512, _no_plot, "pulso_debil_512.json (necesita pulso_debil.json)"),
    "pulso_reinicio": ("pulso", compute_pulso_reinicio, _no_plot, "pulso_reinicio.json (necesita pulso_fuerte.json)"),
    # --- cierre (solo por nombre: "run_all.py pulso_slsqp" o "run_all.py cierre")
    "pulso_slsqp": ("cierre", compute_pulso_slsqp, plot_pulso_slsqp,
                   "pulso_slsqp.json, pulso_slsqp.png (necesita pulso_barrido.json, pulso_fuerte.json, pulso_simplex.json)"),
    "pulso_malla": ("cierre", compute_pulso_malla, _no_plot,
                   "pulso_malla.json (necesita pulso_fuerte.json; usa pulso_slsqp.json si existe)"),
    "pulso_rampa_lisa": ("cierre", compute_pulso_rampa_lisa, _no_plot, "pulso_rampa_lisa.json (necesita pulso_fuerte.json)"),
    "cost_malla": ("cierre", compute_cost_malla, _no_plot, "cost_malla.json (solo Linux; necesita cost.json)"),
}


def _expand(names):
    """Cambia cada nombre de grupo por sus partes, en el orden de PARTS."""
    out = []
    for name in names:
        out += [p for p, v in PARTS.items() if v[0] == name] if name in GROUPS else [name]
    return out


def _list_parts():
    for group, text in GROUPS.items():
        print(f"{group}: {text}")
        for name, (g, _, _, files) in PARTS.items():
            if g == group:
                print(f"    {name:20s} {files}")


def _run(names, redraw_only=(), plots_only=False):
    """Calcula y dibuja las partes de `names`; las de `redraw_only` solo se
    redibujan desde results/ y, si falta su fichero, se avisa y se sigue."""
    import time

    t_start = time.perf_counter()
    for name in names:
        group, compute, plot, _ = PARTS[name]
        t0 = time.perf_counter()
        if name in redraw_only:
            if plot is _no_plot:
                continue
            try:
                print("dibujando", name, "(sin recalcular)", flush=True)
                plot()
            except FileNotFoundError as e:
                print(f"   AVISO: falta {e.filename}; se calcula con 'python run_all.py {name}'. Se sigue.",
                      flush=True)
            continue
        if not plots_only:
            print(f"calculando {name} ({group})", flush=True)
            compute()
        print("dibujando", name, flush=True)
        plot()
        print(f"   {name}: {time.perf_counter() - t0:.0f} s", flush=True)
    print(f"resultados y figuras en {OUT} ({time.perf_counter() - t_start:.0f} s en total)")


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--lista" in args:
        _list_parts()
        sys.exit(0)
    for a in args:
        if a.startswith("--sufijo="):
            SUFFIX = a.split("=", 1)[1]
    asked = _expand([a for a in args if not a.startswith("--")])
    unknown = [n for n in asked if n not in PARTS]
    if unknown:
        sys.exit(f"partes desconocidas: {unknown}; disponibles: {list(PARTS)}; "
                 f"grupos: {list(GROUPS)}")
    # sin nombres: se calcula la base y el grupo pulso solo se redibuja desde results/
    # (su calculo, unas 2 h 50 min, se pide con "run_all.py pulso")
    # el grupo cierre tampoco se calcula sin pedirlo: solo se redibuja
    _run(asked or list(PARTS),
         redraw_only=() if asked else {n for n, v in PARTS.items() if v[0] in ("pulso", "cierre")},
         plots_only="--solo-figuras" in args)
