"""Coste en memoria y tiempo del gradiente (entregable de la Tarea 15).

La memoria se mide como pico de memoria residente del proceso (ru_maxrss).
Ese valor es un maximo historico, asi que CADA configuracion se mide en un
proceso nuevo:   python -m dcfd.cost <modo> <n> <nsteps>
Modos: forward (solo simular), grad (jax.grad), grad_ckpt (con checkpointing).
Se separa el tiempo de compilacion (primera llamada) del de ejecucion.
"""
import json
import os
import resource
import subprocess
import sys
import time

MODES = ("forward", "grad", "grad_ckpt")
KW = dict(limiter="vanalbada", scheme="split")


def _peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # Linux: kB


def measure(mode, n, nsteps, repeats=3):
    import jax

    import dcfd  # noqa: F401
    from dcfd import cases
    from dcfd.gradcheck import make_loss
    from dcfd.solver import cfl_number

    U0, d = cases.smooth_state(n)
    dt = 0.3 / float(cfl_number(U0, 1.0, d, d))
    base_mb = _peak_mb()  # memoria antes de compilar nada (import de JAX)
    loss = make_loss(U0, dt, nsteps, d, d, checkpoint=(mode == "grad_ckpt"), **KW)
    f = loss if mode == "forward" else jax.jit(jax.grad(loss))

    t0 = time.perf_counter()
    jax.block_until_ready(f(U0))
    t_first = time.perf_counter() - t0
    runs = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        jax.block_until_ready(f(U0))
        runs.append(time.perf_counter() - t0)
    t_run = sorted(runs)[len(runs) // 2]
    return dict(mode=mode, n=n, nsteps=nsteps, t_run=t_run,
                t_compile=max(t_first - t_run, 0.0), runs=runs,
                peak_mb=_peak_mb(), base_mb=base_mb)


def run_matrix(n=64, steps=(32, 64, 128, 256), modes=MODES):
    """Lanza un proceso por configuracion y devuelve la lista de resultados."""
    src = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    out = []
    for nsteps in steps:
        for mode in modes:
            r = subprocess.run(
                [sys.executable, "-m", "dcfd.cost", mode, str(n), str(nsteps)],
                env=env, capture_output=True, text=True, check=True)
            out.append(json.loads(r.stdout.strip().splitlines()[-1]))
            print("  ", out[-1]["mode"], nsteps, "pasos:",
                  f"{out[-1]['t_run']:.3f} s, pico {out[-1]['peak_mb']:.0f} MB")
    return out


if __name__ == "__main__":
    print(json.dumps(measure(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))))
