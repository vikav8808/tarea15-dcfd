"""Notebook de entrega autocontenido (tools/build_notebook.py): comprobaciones
rapidas de lo que genera. La ejecucion completa en una carpeta vacia fuera del
repositorio la hace el propio script (tarda unos minutos y no va en pytest)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import build_notebook as bn  # noqa: E402


def _cells(nb, kind):
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == kind]


def test_modules_are_embedded_unchanged():
    code = _cells(bn.build(), "code")
    for name, _ in bn.MODULES:
        head = f"%%writefile {bn.SRC_DIR}/dcfd/{name}\n"
        cell = [c for c in code if c.startswith(head)]
        assert len(cell) == 1, name
        assert cell[0][len(head):] == (ROOT / "src" / "dcfd" / name).read_text()


def test_every_dcfd_module_imported_by_the_notebook_is_embedded():
    """Los modulos que importa el notebook (y los que importan ellos) estan en MODULES."""
    import re

    embedded = {name[:-3] for name, _ in bn.MODULES}
    used = set()
    for text in _cells(json.loads(bn.SOURCE.read_text()), "code"):
        for line in re.findall(r"^from dcfd import (.+)$", text, flags=re.M):
            used |= {w.split(" as ")[0].strip() for w in line.split(",")}
    for name in sorted(embedded - {"__init__"}):
        source = (ROOT / "src" / "dcfd" / f"{name}.py").read_text()
        used |= set(re.findall(r"^from \.(\w+) import", source, flags=re.M))
        for line in re.findall(r"^from \. import (.+)$", source, flags=re.M):
            used |= {w.strip() for w in line.split(",")}
    assert used and used <= embedded, used - embedded


def test_results_are_embedded_and_round_trip():
    nb = bn.build()
    data = [c for c in _cells(nb, "code") if "RESULTS_BLOB" in c]
    assert len(data) == 1
    blob = data[0].split('RESULTS_BLOB = """')[1].split('"""')[0]
    files = bn.decode_results(blob.replace("\n", ""))
    assert sorted(files) == sorted(bn.RESULT_FILES)
    for name, text in files.items():
        assert text == (ROOT / "results" / name).read_text()
    # todos los results/*.json que lee el notebook estan incrustados
    import re

    source = bn.SOURCE.read_text()
    read = set(re.findall(r'RESULTS / \\?"([a-z_0-9]+\.json)', source))
    read |= set(re.findall(r'pulso_json\(\\?"([a-z_0-9]+\.json)', source))   # los de la ampliacion (seccion 7)
    assert read and read <= set(bn.RESULT_FILES), read - set(bn.RESULT_FILES)
    assert {n for n in bn.RESULT_FILES if n.startswith("pulso_")} <= read   # y no sobra ninguno de la ampliacion


def test_notebook_does_not_depend_on_the_repository():
    nb = bn.build()
    code = "\n".join(c for c in _cells(nb, "code") if not c.startswith("%%writefile"))
    assert 'ROOT / "src"' not in code and 'ROOT / "results"' not in code
    assert "Path.cwd().parent" not in code
    assert all(c.get("outputs", []) == [] for c in nb["cells"] if c["cell_type"] == "code")
    first = "".join(nb["cells"][0]["source"])
    assert "Métodos Numéricos Avanzados" in first and "CFD con LLMs" in first
    about = "".join(nb["cells"][1]["source"])
    assert bn.REPO_URL in about and "tests/" in about and "run_all.py" in about
    assert "claude_log.md" in about


# ------------------------------------------------- numeros del texto del notebook
def _load(name):
    return json.loads((ROOT / "results" / name).read_text())


def _markdown(start=None, end=None):
    """Texto de las celdas de texto del notebook de origen, sin saltos de linea;
    con `start` y `end`, solo desde la celda que empieza por `start` hasta la
    anterior a la que empieza por `end`."""
    out, inside = [], start is None
    for c in json.loads(bn.SOURCE.read_text())["cells"]:
        text = "".join(c["source"])
        if c["cell_type"] != "markdown":
            continue
        if start is not None and text.startswith(start):
            inside = True
        if end is not None and text.startswith(end):
            inside = False
        if inside:
            out.append(text)
    assert out, (start, end)
    return " ".join(" ".join(out).split())


def _dec(x, nd):
    """Numero con coma decimal, tal como va fuera de las formulas: 5,1"""
    return f"{x:.{nd}f}".replace(".", ",")


def _tex(x, nd):
    """Numero con coma decimal dentro de una formula: 2{,}5952"""
    return f"{x:.{nd}f}".replace(".", "{,}")


def _sci(x, nd=1):
    """Notacion cientifica dentro de una formula: 5{,}8\\cdot10^{-6}"""
    m, e = f"{x:.{nd}e}".split("e")
    return f"{m.replace('.', '{,}')}\\cdot10^{{{int(e)}}}"


def _check(text, snippets):
    missing = [s for s in snippets if s not in text]
    assert not missing, missing


def test_pulso_section_numbers_come_from_results():
    """Cada numero del texto de la seccion 7 (la ampliacion) sale de results/*.json.
    Las tablas de esa seccion las construye el propio notebook con los JSON."""
    text = _markdown("## 7. Ampliación", "## 8. Conclusiones")
    fu, sl, ra = _load("pulso_fuerte.json"), _load("pulso_slsqp.json"), _load("pulso_rampa_lisa.json")
    sx, ma, gr, me, de = (_load(f"pulso_{n}.json") for n in ("simplex", "malla", "grad", "medidas", "debil"))
    sq, adam = fu["comparison"]["square"], fu["runs"]["cuadrado_adam"]
    a, u = sl["runs"]["adam"], sl["runs"]["uniforme"]
    fin, cond = a["final"]["summary"], a["final"]["simplex"]
    rho = fin["rho_c"]
    assert (sq["start"], sq["length"]) == (20, 5) and adam["iterations"] == 211
    assert a["status"] == u["status"] == 0 and not a["cut"] and not u["cut"]
    assert (sl["n_intervals"], sl["nsteps"], sl["e_tot"], sl["t_pulse"]) == (36, 2480, 0.8, 0.45)
    # 7.1 y 7.2
    _check(text, [
        f"(${_tex(sl['scale'], 4)}$)",
        f"$\\rho_c(T) = {_tex(rho, 4)}$: un {_dec(100 * (rho / sq['rho_c'] - 1), 1)} % más que el mejor cuadrado",
        f"un {_dec(100 * (rho / ra['best']['rho_c'] - 1), 1)} % más que la mejor rampa lisa",
        f"un {_dec(100 * (rho / adam['rho_c_final'] - 1), 2)} % más que el punto de Adam",
        f"($s_c = {_tex(fin['s_c'], 3)}$ frente a ${_tex(sq['s_c'], 3)}$)",
        f"mejora al cuadrado un {_dec(100 * (ra['best']['rho_c'] / sq['rho_c'] - 1), 1)} %",
        f"en {a['n_evaluations']} evaluaciones desde el punto de Adam y en {u['n_evaluations']} desde",
        f"(fracciones a ${_sci(u['max_fraction_difference_to_run_adam'])}$)",
        f"el CFL máximo es {_dec(fin['cfl_max'], 3)} y la densidad mínima {_dec(fin['rho_min'], 3)}",
    ])
    assert adam["rho_c"][-1] > adam["rho_c"][-2] and adam["stop"] != "convergencia"   # "aun subia"
    # 7.4: condiciones del simplex
    ca, cu, cad = cond, u["final"]["simplex"], sx["points"]["cuadrado_adam"]
    assert ca["n_inactive_above_multiplier"] == cu["n_inactive_above_multiplier"] == 0
    assert not ca["is_simplex_optimum"] and not cu["is_simplex_optimum"]
    _check(text, [
        f"difieren un {_dec(100 * cad['active_spread_over_multiplier'], 1)} % de",
        f"a ${_sci(ca['active_spread_over_multiplier'])}$ y ${_sci(cu['active_spread_over_multiplier'])}$ de",
    ])
    # 7.5: malla
    by = {(r["pulse"], r["nx"]): r["rho_c"] for r in ma["rows"]}
    nxs = (256, 512, 1024)
    gain = {p: [100 * (by[p, n] / by["cuadrado", n] - 1) for n in nxs] for p in ("adam", "slsqp")}
    rise = {p: 100 * (by[p, 1024] / by[p, 256] - 1) for p in ("adam", "slsqp")}
    assert _dec(rise["adam"], 1) == _dec(rise["slsqp"], 1) == "1,0"
    diff = [by["slsqp", n] - by["adam", n] for n in nxs]
    tmax = {r["pulse"]: r["rho_c_max"] for r in ma["rows"] if r["nx"] == 1024}
    assert tmax["adam"] > tmax["slsqp"]
    _check(text, [
        f"({_dec(by['cuadrado', 256], 4)} en la malla de 256, frente a {_dec(sq['rho_c'], 4)} del cuadrado exacto",
        f"sube {_dec(by['cuadrado', 512] - by['cuadrado', 256], 4)} al pasar de 256 a 512 celdas y "
        f"{_dec(by['cuadrado', 1024] - by['cuadrado', 512], 4)} al pasar a 1024",
        "suben un 1,0 % entre 256 y 1024",
        f"entre un {_dec(min(gain['adam']), 1)} % y un {_dec(max(gain['adam']), 1)} % con el pulso de Adam y entre "
        f"un {_dec(min(gain['slsqp']), 1)} % y un {_dec(max(gain['slsqp']), 1)} % con el de SLSQP",
        f"{_dec(diff[0], 4)}, {_dec(diff[1], 4)} y {_dec(diff[2], 4)} en $\\rho_c(T)$ (un "
        f"{_dec(100 * diff[0] / by['adam', 256], 2)} % en la malla de 256)",
        f"coinciden a ${_sci(ma['max_difference_to_numpy'])}$",
    ])
    # 7.6: caso debil
    w = sl["weak"]
    assert de["G_argmax_interval"] == 10 and de["G_second_interval"] == 9 and de["adam"]["max_interval"] == 10
    assert (de["e_tot"], de["t_pulse"], de["n_intervals"], de["nsteps"], de["squares"]["n"]) == (1.2e-3, 0.3, 24, 640, 300)
    assert w["n_evaluations"] == 4 and w["fractions"][9] > 1.0 - 1e-12 and de["adam"]["iters"] == 500
    _check(text, [
        f"menos de un {_dec(100 * de['squares']['max_deviation_from_linear'], 2)} % de la mayor",
        f"$\\rho_c(T) - 1 = {_sci(w['final']['summary']['rho_c'] - 1.0, 2)}$",
        f"(el reparto uniforme da ${_sci(de['uniform_rho_c_minus_1'], 2)}$)",
        f"deja el {_dec(100 * de['adam']['max_fraction'], 1)} % en ese intervalo",
        f"es {_dec(de['G_ratio_first_second'], 3)} veces mayor",
    ])
    # 7.7: gradiente
    pu = gr["debil"]["points"]["uniforme"]
    e = pu["requirement_errors"]
    assert min(e) > 1e-6 and (min(pu["h_below_1e6"]), max(pu["h_below_1e6"])) == (1e-5, 1e-3)
    assert 750 < 1.0 / gr["debil"]["scale"] < 850                      # "unas 800 veces"
    fr_w = [v["rel_diff_norm"] for v in me["forward_vs_reverse"].values()]
    fr_s = [p["forward_vs_reverse"] for p in gr["fuerte"]["points"].values()]
    below = {k: sorted(p["h_below_1e6"]) for k, p in gr["fuerte"]["points"].items()}
    assert below == {"uniforme": [1e-6, 1e-5], "cuadrado": [1e-6, 1e-5, 1e-4]}
    assert sorted(gr["fuerte"]["hs"]) == [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
    _check(text, [
        f"el error es ${_sci(e[0])}$, ${_sci(e[1])}$ y ${_sci(e[2])}$",
        f"divide por ${_sci(gr['debil']['scale'], 2)}$",
        f"es ${_sci(pu['loss_noise_sigma'])}$ ({_dec(pu['rho_c_noise_in_eps'], 1)} $",
        f"(${_sci(fr_w[0])}$ y ${_sci(fr_w[1])}$ en el caso débil; ${_sci(fr_s[0])}$ y ${_sci(fr_s[1])}$ en el fuerte)",
    ])
    # 7.8: limitaciones
    d = [1.0 - cond["d_rho_c_d_power"][k - 1] / cond["multiplier"] for k in (14, 15, 16, 19)]
    assert all(k not in cond["active"] for k in (14, 15, 16, 19))
    _check(text, [
        f"entre un {_dec(100 * min(d), 2)} % y un {_dec(100 * max(d), 2)} % por debajo de",
        f"SLSQP sobre Adam ({_dec(100 * (rho / adam['rho_c_final'] - 1), 2)} %) es menor que el efecto de la malla (1,0 %)",
        f"baja a {_dec(u['evaluations'][0]['rho_min'], 3)} y con el pulso de SLSQP a {_dec(fin['rho_min'], 3)}",
        f"fue {_dec(fin['cfl_max'], 3)} en el punto final y {_dec(u['cfl_max_along'], 3)} a lo largo",
    ])
    # resumen y conclusiones repiten los mismos numeros
    for part in (_markdown("## Resumen", "## Índice"), _markdown("## 8. Conclusiones", "## 9. Referencias")):
        _check(part, [f"$\\rho_c(T) = {_tex(rho, 4)}$: un {_dec(100 * (rho / sq['rho_c'] - 1), 1)} % más que el mejor"])
    _check(_markdown("## 8. Conclusiones", "## 9. Referencias"), [
        f"un {_dec(100 * (rho / ra['best']['rho_c'] - 1), 1)} % más que la mejor rampa lisa",
        f"a ${_sci(ca['active_spread_over_multiplier'])}$ de",
        f"(entre un {_dec(min(gain['slsqp']), 1)} % y un {_dec(max(gain['slsqp']), 1)} %)",
    ])


def test_review_corrections_come_from_results():
    """Numeros de las correcciones de la revision (2026-12-08), contra results/*.json."""
    text = _markdown()
    # 5.4: tabla de limitadores
    lim = _load("gradcheck_limiters.json")["states"]
    _check(text, [f"| suave | van Leer | ${_sci(lim['smooth']['vanleer']['requirement_errors'][0])}$ |",
                  f"| reposo | minmod | ${_tex(lim['rest']['minmod']['requirement_errors'][0], 3)}$ | "
                  f"${_tex(lim['rest']['minmod']['requirement_errors'][1], 3)}$ |"])
    # 5.1: sobreoscilacion de la velocidad en Sod
    over = {(r["n"], r["limiter"]): r["overshoot"]["u"] for r in _load("sod.json")["rows"]}
    fine = [v for (n, _), v in over.items() if n in (200, 400)]
    others = sorted(over[100, k] for k in ("minmod", "vanalbada"))
    _check(text, [f"${_sci(over[100, 'vanleer'])}$ con van Leer y de ${_sci(others[0])}$–${_sci(others[1])}$ con minmod",
                  f"entre ${_sci(min(fine))}$ y ${_sci(max(fine))}$"])
    assert _load("sod.json")["cfl"] == 0.2 and "Este caso usa CFL 0,2" in text and "Este caso usa CFL 0,4" in text
    # 5.4: caso largo
    j = {c["t_end"]: (c["jump_ratio_rho"], c["jump_ratio_p"], c["nsteps"]) for c in _load("gradcheck_long.json")["cases"]}
    assert [j[t][2] for t in (0.25, 0.5, 0.75)] == [96, 191, 287]
    _check(text, [f"se divide por {_dec(j[0.25][0], 2)} (densidad) y {_dec(j[0.25][1], 2)} (presión)",
                  f"ya se divide por {_dec(j[0.5][1], 2)}, no por 2 (el de densidad, por {_dec(j[0.5][0], 2)})",
                  f"por {_dec(j[0.75][0], 2)} y {_dec(j[0.75][1], 2)}"])
    # 6.1: coste con tramos de 2 o mas pasos y medida por mallas
    cost = {(r["mode"], r["nsteps"]): r["t_run"] for r in _load("cost.json")}
    seg = [(r["nsteps"], r["n_inner"], r["t_run"] / cost["forward", r["nsteps"]]) for r in _load("cost_segment.json")]
    long_seg = [q for _, m, q in seg if m >= 2]
    default = [cost["grad_ckpt", n] / cost["forward", n] for n in (512, 1024, 2048)]
    one, two = (next(q for n, m, q in seg if (n, m) == (256, k)) for k in (1, 2))
    _check(text, [f"{_dec(min(default), 1)}–{_dec(max(default), 1)} con el tramo por defecto",
                  f"entre {_dec(min(long_seg), 1)} y {_dec(max(long_seg), 1)} en el barrido de tramos",
                  f"{_dec(one, 1)} con tramo 1 y {_dec(two, 1)} con tramo 2"])
    t = _load("cost_malla.json")["table"]
    assert [r["n"] for r in t] == [16, 32, 64] and _load("cost_malla.json")["nsteps"] == 128
    _check(text, ["vale " + ", ".join(_dec(r["grad_over_forward"], 1) for r in t[:2]) + f" y {_dec(t[2]['grad_over_forward'], 1)}",
                  "checkpointing " + ", ".join(_dec(r["ckpt_over_forward"], 1) for r in t[:2])
                  + f" y {_dec(t[2]['ckpt_over_forward'], 1)}"])
    # 6.3: Adam con paso constante y signos al azar
    field, lb = _load("opt_field.json"), {r["run"]: r for r in _load("opt_lbfgs.json")["cost"]}
    const = field["constant_lr"]["main"]
    lbfgs = lb["L-BFGS, 1000 iteraciones"]["err_l2"]
    _check(text, [f"| 1000 | 1000 | – | – | ${_sci(const['misfit_final'])}$ | ${_sci(const['err_l2_final'])}$ |",
                  f"un error {lb['Adam (coseno)']['err_l2'] / lbfgs:.0f} veces menor que Adam con paso coseno",
                  f"el factor es {const['err_l2_final'] / lbfgs:.0f}:"])
    scan = _load("opt_hessian.json")["quadratic_scan"]
    r01, r03 = ([row[scan["scales"].index(s)] for row in scan["ratio_random_signs"]] for s in (0.1, 0.3))
    assert max(abs(x - 1.0) for x in r01) < 0.06 and sum(abs(x - 1.0) > 0.1 for x in r03) == 2
    _check(text, ["dan " + ", ".join(_dec(x, 2) for x in r01[:2]) + f" y {_dec(r01[2], 2)}",
                  "dan " + ", ".join(_dec(x, 2) for x in r03[:2]) + f" y {_dec(r03[2], 2)}"])
    # limitaciones: Toro 123
    runs = _load("toro123.json")["runs"]
    assert len(runs) == 18 and all(r["first_unphysical"] is None for r in runs)
    base = [r for r in runs if r["cfl"] == 0.2 and r["scheme"] == "split"]
    assert len(base) == 9 and {r["n"] for r in base} == {100, 200, 400}
    other_cfl = [r for r in runs if r["cfl"] != 0.2]
    unsplit = [r for r in runs if r["scheme"] == "unsplit"]
    assert len(other_cfl) == 6 and {(r["n"], r["cfl"], r["scheme"]) for r in other_cfl} == {(100, 0.1, "split"), (100, 0.4, "split")}
    assert len(unsplit) == 3 and {(r["n"], r["cfl"]) for r in unsplit} == {(100, 0.2)}
    _check(text, ["con 100, 200 y 400 celdas a CFL 0,2 (9), y solo con 100 celdas, CFL 0,1 y 0,4 (6) y el esquema sin "
                  "separación dimensional a CFL 0,2 (3)",
                  f"(densidad mínima ${_sci(min(r['rho_min'] for r in runs))}$, presión mínima "
                  f"${_sci(min(r['p_min'] for r in runs))}$)"])


def test_van_albada_minimum_quoted_in_the_notebook():
    """Con b = 1 el limitador usado tiene el minimo -0,21 en a = -0,41 y vuelve a ser positivo para a < -1."""
    import numpy as np

    sys.path.insert(0, str(ROOT / "src"))
    import dcfd  # noqa: F401
    from dcfd import euler

    a = np.linspace(-2.5, 3.0, 551)
    s = np.asarray(euler.LIMITERS["vanalbada"](a, np.ones_like(a)))
    i = int(np.argmin(s))
    assert np.all(s[a < -1.0 - 1e-9] > 0.0) and np.all(s[(a > -1.0 + 1e-9) & (a < -1e-9)] < 0.0)
    text = _markdown()
    quote = f"mínimo ${_tex(s[i], 2)}$ en $a = {_tex(a[i], 2)}$"
    assert quote == "mínimo $-0{,}21$ en $a = -0{,}41$" and text.count(quote) == 3


def test_pulso_figures_are_embedded_unchanged():
    """Las figuras de la ampliacion van como adjuntos de las celdas de texto, identicas a las de results/."""
    import base64

    for nb in (json.loads(bn.SOURCE.read_text()), bn.build()):
        found = {}
        for c in nb["cells"]:
            for name, data in c.get("attachments", {}).items():
                assert f"(attachment:{name})" in "".join(c["source"])
                found[name] = base64.b64decode(data["image/png"])
        assert sorted(found) == sorted(bn.RESULT_FIGURES)
        for name, data in found.items():
            assert data == (ROOT / "results" / name).read_bytes(), name


def test_pulso_section_does_not_simulate():
    """La seccion 7 solo lee results/: ninguna de sus celdas de codigo llama al solver ni a drive,
    salvo para mostrar el codigo fuente."""
    cells = json.loads(bn.SOURCE.read_text())["cells"]
    texts = ["".join(c["source"]) for c in cells]
    i0 = next(i for i, t in enumerate(texts) if t.startswith("## 7. Ampliación"))
    i1 = next(i for i, t in enumerate(texts) if t.startswith("## 8. Conclusiones"))
    code = [t for c, t in zip(cells[i0:i1], texts[i0:i1]) if c["cell_type"] == "code"]
    assert len(code) == 5
    for t in code:
        calls = t.replace("inspect.getsource(drive.simulate_driven)", "")
        assert "drive." not in calls and "solver." not in calls and "jax." not in calls and "opt." not in calls


def test_number_of_tests_quoted_in_the_notebook_and_readme():
    """El numero de tests que dan el notebook (dos sitios), el README y CLAUDE.md es el real."""
    import os
    import re
    import subprocess

    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q"], cwd=ROOT, env=env,
                         capture_output=True, text=True).stdout
    n = int(re.search(r"(\d+) tests collected", out).group(1))
    text = _markdown()
    assert f"contiene además {n} tests de `pytest`" in text
    assert f"tests de `pytest` ({n} en total)" in text
    assert f"# {n} tests" in (ROOT / "README.md").read_text()
    assert f"pytest ({n} tests" in (ROOT / "CLAUDE.md").read_text()
