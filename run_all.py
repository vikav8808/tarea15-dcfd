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


def _load(name):
    return json.loads((OUT / name).read_text())


def _dump(name, data):
    (OUT / name).write_text(json.dumps(data, indent=1))


def _plain_log_xticks(ax, values):
    """Eje x logaritmico con una etiqueta por valor medido, sin etiquetas
    intermedias (que son las que se pisaban)."""
    ax.set_xticks(list(values))
    ax.set_xticklabels([str(int(v)) for v in values])
    ax.xaxis.set_minor_formatter(NullFormatter())


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------------ Sod
def compute_sod():
    pass  # rapido: se calcula al dibujar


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


# ----------------------------------------------------------------------- giro
# Pulso de calentamiento que comprime el centro (src/dcfd/drive.py), 256 x 4.
# E_tot del caso debil: 1.1814e-3 da una sobrepresion maxima del 1 % en todo el
# dominio con toda la energia en un intervalo; se redondea a dos cifras y se congela.
GIRO_E_WEAK = 1.2e-3
GIRO_HS = tuple(float(h) for h in 10.0 ** np.arange(-1.0, -8.25, -0.5))   # 1e-1 ... 1e-8


def _giro_gradient_table(e_tot, thetas, **problem_kw):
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
        for h in sorted(set(GIRO_HS) | set(H_REQUIREMENT), reverse=True):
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


def _giro_print_gradient(name, r):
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


def compute_giro_grad():
    """G1.2: gradiente respecto a theta frente a diferencias finitas, caso debil."""
    thetas = {"uniforme": np.zeros(24), "aleatorio": np.random.default_rng(0).normal(size=24)}
    out = _load("giro_grad.json") if (OUT / "giro_grad.json").exists() else {}
    out["debil"] = _giro_gradient_table(GIRO_E_WEAK, thetas)
    _dump("giro_grad.json", out)
    _giro_print_gradient("caso debil", out["debil"])


def _no_plot():
    pass


# Partes por grupos. Cada parte: (calculo, dibujo, que genera en results/).
# Tiempos de la ejecucion completa del 2026-12-05 (portatil enchufado, CPU).
GROUPS = {
    "validacion": "validacion del solver (paso 1)",
    "gradiente": "gradiente con jax.grad frente a diferencias finitas (paso 2)",
    "coste": "memoria y tiempo del gradiente, checkpointing (paso 3); solo Linux",
    "optimizacion": "optimizacion con el gradiente (paso 4)",
    "giro": "giro: pulso de calentamiento que comprime el centro (src/dcfd/drive.py)",
}
PARTS = {
    # --- validacion
    "sod": ("validacion", compute_sod, plot_sod, "sod.png"),
    "convergence": ("validacion", compute_convergence, plot_convergence,
                    "convergence_<limitador>.txt, convergence.png"),
    "pulse": ("validacion", compute_pulse, plot_pulse, "pulse.png"),
    "toro123": ("validacion", compute_toro123, _no_plot, "toro123.json"),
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
    # --- giro
    "giro_grad": ("giro", compute_giro_grad, _no_plot, "giro_grad.json"),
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


if __name__ == "__main__":
    import time

    args = sys.argv[1:]
    if "--lista" in args:
        _list_parts()
        sys.exit(0)
    plots_only = "--solo-figuras" in args
    names = _expand([a for a in args if not a.startswith("--")]) or list(PARTS)
    unknown = [n for n in names if n not in PARTS]
    if unknown:
        sys.exit(f"partes desconocidas: {unknown}; disponibles: {list(PARTS)}; "
                 f"grupos: {list(GROUPS)}")
    t_start = time.perf_counter()
    for name in names:
        group, compute, plot, _ = PARTS[name]
        t0 = time.perf_counter()
        if not plots_only:
            print(f"calculando {name} ({group})", flush=True)
            compute()
        print("dibujando", name, flush=True)
        plot()
        print(f"   {name}: {time.perf_counter() - t0:.0f} s", flush=True)
    print(f"resultados y figuras en {OUT} ({time.perf_counter() - t_start:.0f} s en total)")
