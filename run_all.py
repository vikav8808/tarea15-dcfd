"""Regenera todas las figuras del informe:  python run_all.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import dcfd  # noqa: F401
from dcfd import cases
from dcfd.solver import simulate_jit, time_grid

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)


def fig_sod():
    x, Wn, We, _ = cases.run_sod(200)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, num, ex, name in zip(axes, Wn, We, (r"$\rho$", "$u$", "$p$")):
        ax.plot(x, ex, "k-", lw=1, label="exacta")
        ax.plot(x, num, "o", ms=2.5, label="MUSCL-HLLC, N=200")
        ax.set_xlabel("x")
        ax.set_title(name)
    axes[0].legend(frameon=False)
    fig.suptitle("Tubo de Sod, t = 0.2")
    fig.tight_layout()
    fig.savefig(OUT / "sod.png", dpi=200)
    plt.close(fig)


def fig_convergence():
    ns = np.array([16, 32, 64, 128])
    fig, ax = plt.subplots(figsize=(4.5, 3.6))
    for lim in ("vanleer", "minmod"):
        e = [cases.run_density_wave(int(n), limiter=lim) for n in ns]
        ax.loglog(ns, e, "o-", label=lim)
        np.savetxt(OUT / f"convergence_{lim}.txt", np.c_[ns, e], header="N  error_L1_rho")
    ax.loglog(ns, 2.0 * ns**-2.0, "k--", lw=1, label=r"$N^{-2}$")
    ax.set_xlabel("N (celdas por lado)")
    ax.set_ylabel(r"error $L_1$ en $\rho$")
    ax.set_title("Onda de densidad suave, t = 1")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "convergence.png", dpi=200)
    plt.close(fig)


def fig_pulse():
    n = 128
    U0, d = cases.pressure_pulse(n)
    dt, nsteps = time_grid(U0, 0.2, d, d, cfl=0.3)
    U = simulate_jit(U0, dt, nsteps, d, d)
    fig, ax = plt.subplots(figsize=(4.4, 3.6))
    im = ax.imshow(np.asarray(U[0]).T, origin="lower", extent=(0, 1, 0, 1), cmap="viridis")
    fig.colorbar(im, ax=ax, label=r"$\rho$")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Pulso de presion 2D, t = 0.2")
    fig.tight_layout()
    fig.savefig(OUT / "pulse.png", dpi=200)
    plt.close(fig)


def fig_gradcheck():
    """Error relativo AD vs diferencias finitas centradas en funcion de h
    (direccion aleatoria, esquema split) y error del gradiente completo."""
    from dcfd.gradcheck import (build_problem, full_gradient_error,
                                gradient_check, random_direction)

    titles = {"smooth": "Estado suave", "rest": "Gas en reposo + pulso"}
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    lines = ["# estado limitador h df_centrada error_relativo  (ad en la cabecera de cada bloque)"]
    for ax, state in zip(axes, ("smooth", "rest")):
        for lim in ("vanalbada", "vanleer", "minmod"):
            loss, U0 = build_problem(state, 16, 0.1, lim, scheme="split")
            v = random_direction(U0.shape, 0)
            ad, table = gradient_check(loss, U0, v)
            ax.loglog(table[:, 0], np.maximum(table[:, 2], 1e-16), "o-", ms=3, label=lim)
            lines.append(f"# {state} {lim} ad={ad:.12e} mejor_error={table[:, 2].min():.2e}")
            lines += [f"{state} {lim} {h:.3e} {fd:.12e} {err:.3e}" for h, fd, err in table]
        ax.axhline(1e-6, color="k", ls="--", lw=1)
        ax.set_xlabel("h")
        ax.set_title(titles[state])
    axes[0].set_ylabel("error relativo de la derivada direccional")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "gradcheck.png", dpi=200)
    plt.close(fig)
    for scheme in ("split", "unsplit"):
        loss, U0 = build_problem("smooth", 16, 0.1, "vanalbada", scheme=scheme)
        err, g = full_gradient_error(loss, U0)
        lines.append(f"# gradiente_completo smooth vanalbada {scheme} "
                     f"norma={np.linalg.norm(g):.6e} error_relativo={err:.2e}")
    (OUT / "gradcheck.txt").write_text("\n".join(lines) + "\n")


def fig_cost():
    """Memoria y tiempo del gradiente con y sin checkpointing (malla 64^2).
    Tarda unos minutos: lanza un proceso nuevo por cada medida."""
    import json

    from dcfd.cost import MODES, run_matrix

    data = run_matrix(n=64, steps=(32, 64, 128, 256))
    (OUT / "cost.json").write_text(json.dumps(data, indent=1))
    labels = {"forward": "simulacion", "grad": "gradiente",
              "grad_ckpt": "gradiente + checkpointing"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for mode in MODES:
        rows = [r for r in data if r["mode"] == mode]
        steps = [r["nsteps"] for r in rows]
        a1.loglog(steps, [r["peak_mb"] for r in rows], "o-", label=labels[mode])
        a2.loglog(steps, [r["t_run"] for r in rows], "o-", label=labels[mode])
    a1.set_ylabel("pico de memoria del proceso (MB)")
    a2.set_ylabel("tiempo por llamada, sin compilar (s)")
    for ax in (a1, a2):
        ax.set_xlabel("numero de pasos de tiempo")
    a1.legend(frameon=False)
    fig.suptitle("Coste del gradiente, malla 64 x 64")
    fig.tight_layout()
    fig.savefig(OUT / "cost.png", dpi=200)
    plt.close(fig)


def fig_opt_params():
    """Problema A: recuperar los 4 parametros del pulso. Tarda ~10 min
    (la mayor parte, las 8 partidas en paralelo con vmap)."""
    import json

    from dcfd import optimize as opt

    lr, iters = 0.02, 400
    names = ("amplitud", "$x_0$", "$y_0$", "anchura")
    out = dict(lr=lr, iters=iters, phys_true=list(opt.PHYS_TRUE),
               phys_start=list(opt.PHYS_START), tol=opt.TOL_CONVERGED, runs={})
    for lim in ("vanalbada", "vanleer"):
        P = opt.make_problem_a(limiter=lim)
        g, table = opt.gradient_table(P["loss"], P["theta_ref"])
        r = opt.solve_a(P, P["theta_ref"], lr=lr, iters=iters)
        err = np.abs(r["theta_hist"] - np.asarray(P["theta_true"])).max(axis=1)
        inside = err < opt.TOL_CONVERGED
        out["runs"][lim] = dict(
            n=P["n"], nsteps=P["nsteps"], dt=P["dt"],
            gradcheck=[list(map(float, row)) for row in table], grad_ad=g.tolist(),
            loss=r["loss"].tolist(), theta_hist=r["theta_hist"].tolist(),
            phys_final=np.asarray(opt.to_phys(r["theta"])).tolist(),
            scaled_error_final=float(err[-1]),
            converged=bool(opt.converged(r["theta"], P["theta_true"])),
            # primera iteracion a partir de la cual el error no vuelve a pasar del 1 %
            iter_within_tol=int(len(err) - np.argmin(inside[::-1])) if inside[-1] else None,
            cfl_final=opt.final_cfl(P, r["theta"]))
    (OUT / "opt_params.json").write_text(json.dumps(out, indent=1))

    seeds = list(range(8))
    P = opt.make_problem_a(checkpoint=True)
    starts = opt.sample_starts(seeds)
    m = opt.solve_a_multistart(P, starts, lr=lr, iters=iters)
    ok = opt.converged(m["theta"], P["theta_true"])
    multi = dict(lr=lr, iters=iters, seeds=seeds, box=[list(b) for b in opt.BOX],
                 n_converged=int(ok.sum()), converged=ok.tolist(),
                 phys_start=np.asarray(opt.to_phys(starts)).tolist(),
                 phys_final=np.asarray(opt.to_phys(m["theta"])).tolist(),
                 scaled_error_final=np.abs(m["theta"] - np.asarray(P["theta_true"])).max(axis=1).tolist(),
                 cfl_final=[opt.final_cfl(P, t) for t in m["theta"]],
                 loss=m["loss"].tolist(), theta_hist=m["theta_hist"].tolist())
    (OUT / "opt_multistart.json").write_text(json.dumps(multi, indent=1))

    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13.5, 3.9))
    it = np.arange(iters + 1)
    floor = 1e-20  # la perdida llega a redondeo: se recorta para la escala log
    for lim, style in (("vanalbada", "-"), ("vanleer", "--")):
        a1.semilogy(it, np.maximum(out["runs"][lim]["loss"], floor), style, label=lim)
    a1.set_xlabel("iteracion de Adam")
    a1.set_ylabel("perdida normalizada (1 en la partida)")
    a1.set_title("Perdida, partida del enunciado")
    a1.legend(frameon=False)
    hist = np.asarray(opt.to_phys(np.asarray(out["runs"]["vanalbada"]["theta_hist"])))
    for k, name in enumerate(names):
        a2.plot(it, hist[:, k] / opt.PHYS_TRUE[k], label=name)
    a2.axhline(1.0, color="k", lw=0.8, ls=":")
    a2.set_xlabel("iteracion de Adam")
    a2.set_ylabel("parametro / valor verdadero")
    a2.set_title("Historial de parametros (van Albada)")
    a2.legend(frameon=False, ncol=2)
    for k, seed in enumerate(seeds):
        e = np.abs(m["theta_hist"][k] - np.asarray(P["theta_true"])).max(axis=1)
        a3.semilogy(it, np.maximum(e, 1e-12), lw=1, label=f"semilla {seed}")
    a3.axhline(opt.TOL_CONVERGED, color="k", lw=0.8, ls="--")
    a3.set_xlabel("iteracion de Adam")
    a3.set_ylabel("error maximo de los parametros escalados")
    a3.set_title(f"8 partidas (vmap): convergen {int(ok.sum())} de 8")
    a3.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "opt_params.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    for f in (fig_sod, fig_convergence, fig_pulse, fig_gradcheck, fig_cost,
              fig_opt_params):
        print("generando", f.__name__)
        f()
    print("figuras en", OUT)
