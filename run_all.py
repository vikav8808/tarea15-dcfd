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


if __name__ == "__main__":
    for f in (fig_sod, fig_convergence, fig_pulse, fig_gradcheck, fig_cost):
        print("generando", f.__name__)
        f()
    print("figuras en", OUT)
