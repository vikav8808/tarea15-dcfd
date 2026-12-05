"""Coste en memoria y tiempo del gradiente (entregable de la Tarea 15).

La memoria se mide como pico de memoria residente del proceso: campo VmHWM de
/proc/self/status (solo Linux). Es un maximo historico, asi que CADA
configuracion se mide en un proceso nuevo:  python -m dcfd.cost <modo> <n> <nsteps>
Modos: forward (solo simular), grad (jax.grad), grad_ckpt (con checkpointing).
Se separa el tiempo de compilacion (primera llamada) del de ejecucion.

OJO: NO usar resource.getrusage(...).ru_maxrss. En Linux ese valor se hereda
del proceso padre a traves de fork/exec: un hijo recien lanzado ya "tiene" el
pico del padre. La primera version lo usaba y la "memoria base" de las doce
medidas era, identica al byte, la de run_all.py. VmHWM pertenece al espacio de
memoria del propio proceso y no se hereda.

Se dan cuatro valores, en MB:
  base_mb      VmHWM tras importar JAX y construir el estado inicial, antes de
               compilar nada.
  peak_mb      VmHWM al final: pico de todo el proceso, compilacion incluida.
  run_peak_mb  pico solo durante las llamadas ya compiladas. Tras la primera
               llamada (que compila) se reinicia VmHWM escribiendo "5" en
               /proc/self/clear_refs; None si el sistema no lo permite.
  rss_before_runs_mb  memoria residente (VmRSS) justo antes de esas llamadas.
"""
import json
import os
import subprocess
import sys
import time

MODES = ("forward", "grad", "grad_ckpt")
KW = dict(limiter="vanalbada", scheme="split")


def memory_available():
    """True si la memoria se puede medir aqui: hace falta /proc/self/status
    (Linux). Fuera de Linux, run_all.py y el notebook avisan y se saltan la
    medida en vez de fallar."""
    return sys.platform.startswith("linux") and os.path.exists("/proc/self/status")


def _status_mb(field):
    """Campo de /proc/self/status en MB (el fichero lo da en kB)."""
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(field + ":"):
                return int(line.split()[1]) / 1024.0
    raise RuntimeError(f"/proc/self/status no tiene el campo {field}")


def _peak_mb():
    """Pico de memoria residente de ESTE proceso (no se hereda del padre)."""
    return _status_mb("VmHWM")


def _reset_peak():
    """Reinicia VmHWM al valor actual de la memoria residente. Devuelve False
    si el sistema no lo permite."""
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
        return True
    except OSError:
        return False


def _on_ac_power():
    """True/False segun el equipo este enchufado o con bateria; None si no se
    puede saber. Con bateria los TIEMPOS salen mas lentos y dispersos (la
    memoria no cambia), asi que se guarda junto a cada medida."""
    import glob

    for d in glob.glob("/sys/class/power_supply/*"):
        try:
            with open(d + "/type") as f:
                if f.read().strip() != "Mains":
                    continue
            with open(d + "/online") as f:
                return f.read().strip() == "1"
        except OSError:
            pass
    return None


def measure(mode, n, nsteps, repeats=3, n_inner=None):
    import jax

    import dcfd  # noqa: F401
    from dcfd import cases
    from dcfd.gradcheck import make_loss
    from dcfd.solver import cfl_number

    U0, d = cases.smooth_state(n)
    dt = 0.3 / float(cfl_number(U0, 1.0, d, d))
    base_mb = _peak_mb()  # memoria antes de compilar nada (import de JAX)
    loss = make_loss(U0, dt, nsteps, d, d, checkpoint=(mode == "grad_ckpt"),
                     n_inner=n_inner, **KW)
    f = loss if mode == "forward" else jax.jit(jax.grad(loss))

    t0 = time.perf_counter()
    jax.block_until_ready(f(U0))
    t_first = time.perf_counter() - t0
    first_peak_mb = _peak_mb()        # pico hasta aqui: compilacion + primera llamada
    could_reset = _reset_peak()       # a partir de aqui, pico solo de la ejecucion
    rss_before_runs_mb = _status_mb("VmRSS")
    runs = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        jax.block_until_ready(f(U0))
        runs.append(time.perf_counter() - t0)
    t_run = sorted(runs)[len(runs) // 2]
    return dict(mode=mode, n=n, nsteps=nsteps, n_inner=n_inner, t_run=t_run,
                t_compile=max(t_first - t_run, 0.0), runs=runs,
                base_mb=base_mb, peak_mb=max(first_peak_mb, _peak_mb()),
                run_peak_mb=_peak_mb() if could_reset else None,
                rss_before_runs_mb=rss_before_runs_mb,
                on_ac_power=_on_ac_power())


def run_one(mode, n, nsteps, n_inner=None):
    """Una medida en un proceso nuevo (el pico de memoria es por proceso)."""
    src = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    args = [sys.executable, "-m", "dcfd.cost", mode, str(n), str(nsteps)]
    if n_inner is not None:
        args.append(str(n_inner))
    r = subprocess.run(args, env=env, capture_output=True, text=True, check=True)
    return json.loads(r.stdout.strip().splitlines()[-1])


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
                  f"{out[-1]['t_run']:.3f} s, pico {out[-1]['peak_mb']:.0f} MB "
                  f"(base {out[-1]['base_mb']:.0f} MB)")
    return out


if __name__ == "__main__":
    print(json.dumps(measure(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]),
                             n_inner=int(sys.argv[4]) if len(sys.argv) > 4 else None)))
