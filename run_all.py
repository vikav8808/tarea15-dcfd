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


if __name__ == "__main__":
    for f in (fig_sod, fig_convergence, fig_pulse):
        print("generando", f.__name__)
        f()
    print("figuras en", OUT)
