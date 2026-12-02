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
from dcfd.solver import cfl_number, simulate_jit, time_grid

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


def fig_opt_field():
    """Problema B: recuperar la densidad inicial completa (1024 incognitas).
    Tambien mide el coste del gradiente en A y en B y, aparte, una unica
    ejecucion con penalizacion de suavidad. Adam con paso decreciente (coseno);
    las dos ejecuciones se repiten con paso constante para comparar. Tarda ~9 min."""
    import json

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

    # por que la perdida y el error de la densidad no bajan a la vez
    modes = [(1, 0), (4, 0), (8, 0), (12, 0), (16, 0), (1, 1), (8, 8), (12, 12), (16, 16)]
    w, V = opt.hessian_spectrum(P)
    eq = (np.log(r["rho"]) - np.log(rho_true)).ravel()
    c2 = (V.T @ eq) ** 2
    low = w < 1e-4
    k_min, E_min = opt.error_spectrum(V[:, 0].reshape(P["n"], P["n"]))
    out = dict(
        n=P["n"], nsteps=P["nsteps"], dt=P["dt"], lr=lr, iters=iters,
        schedule="cosine_decay_schedule(lr, iters)",
        rho_true=rho_true.tolist(), main=summary(r),
        regularized=dict(weight=weight, **summary(rr)),
        constant_lr=dict(main=summary(rc), regularized=dict(weight=weight, **summary(rrc))),
        mode_sensitivity=[dict(kx=kx, ky=ky, loss_per_energy=v)
                          for (kx, ky), v in zip(modes, opt.mode_sensitivity(P, modes))],
        hessian=dict(eig_max=float(w[-1]), eig_min=float(w[0]), cond=float(w[-1] / w[0]),
                     n_eig_below_1em4=int(low.sum()),
                     error_fraction_in_eig_below_1em4=float(c2[low].sum() / c2.sum()),
                     least_visible_fraction_k_ge_8=float(E_min[8:].sum() / E_min.sum()),
                     quadratic_model_loss=float(eq @ (V * w) @ V.T @ eq)),
        cfl_final=float(cfl_number(P["final_state"](np.log(r["rho"])), P["dt"], P["d"], P["d"])))
    (OUT / "opt_field.json").write_text(json.dumps(out, indent=1))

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
    (OUT / "opt_cost.json").write_text(json.dumps(cost, indent=1))

    it = np.arange(iters + 1)
    ext = (0, 1, 0, 1)
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.7))
    ax = axes[0]
    ax.semilogy(it, r["misfit"], label="perdida (estado final)")
    ax.semilogy(it, r["err_l2"], label=r"error $L_2$ relativo de $\rho_0$")
    ax.set_xlabel("iteracion de Adam")
    ax.set_title("Perdida y error de la densidad inicial")
    ax.legend(frameon=False, fontsize=8)
    vmin, vmax = rho_true.min(), rho_true.max()
    for ax, field, title in ((axes[1], rho_true, r"$\rho_0$ verdadera"),
                             (axes[2], r["rho"], r"$\rho_0$ recuperada")):
        im = ax.imshow(field.T, origin="lower", extent=ext, vmin=vmin, vmax=vmax, cmap="viridis")
        fig.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title(title)
    diff = r["rho"] - rho_true
    lim = np.abs(diff).max()
    im = axes[3].imshow(diff.T, origin="lower", extent=ext, vmin=-lim, vmax=lim, cmap="RdBu_r")
    fig.colorbar(im, ax=axes[3], fraction=0.046)
    axes[3].set_title("recuperada - verdadera")
    for ax in axes[1:]:
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.tight_layout()
    fig.savefig(OUT / "opt_field.png", dpi=200)
    plt.close(fig)

    # figura aparte: una unica ejecucion con penalizacion de suavidad
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.7))
    for ax, key, title in ((axes[0], "misfit", "Perdida (estado final)"),
                           (axes[1], "err_l2", r"Error $L_2$ relativo de $\rho_0$")):
        ax.semilogy(it, rc[key], ":", color="C0", lw=1, label="sin regularizar, paso constante")
        ax.semilogy(it, rrc[key], ":", color="C1", lw=1, label="suavidad, paso constante")
        ax.semilogy(it, r[key], color="C0", label="sin regularizar, paso coseno")
        ax.semilogy(it, rr[key], color="C1", label=f"suavidad (peso {weight}), paso coseno")
        ax.set_xlabel("iteracion de Adam")
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=7)
    for ax, res, title in ((axes[2], r, "error, sin regularizar"),
                           (axes[3], rr, "error, con suavidad")):
        im = ax.imshow((res["rho"] - rho_true).T, origin="lower", extent=ext,
                       vmin=-lim, vmax=lim, cmap="RdBu_r")
        fig.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.tight_layout()
    fig.savefig(OUT / "opt_field_reg.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    for f in (fig_sod, fig_convergence, fig_pulse, fig_gradcheck, fig_cost,
              fig_opt_params, fig_opt_field):
        print("generando", f.__name__)
        f()
    print("figuras en", OUT)
