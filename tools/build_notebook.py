"""Genera el notebook de entrega autocontenido a partir de notebooks/tarea15.ipynb.

    python tools/build_notebook.py            genera, ejecuta en una carpeta vacia
                                              fuera del repositorio y guarda el
                                              resultado ejecutado en
                                              notebooks/tarea15_entrega.ipynb y su
                                              copia de lectura en
                                              notebooks/tarea15_entrega.html
    python tools/build_notebook.py --sin-ejecutar   solo genera (sin salidas)

El notebook de entrega no depende de src/ ni de results/:
- el codigo de los modulos de src/dcfd que usa el notebook va al principio, una
  celda `%%writefile` por modulo (el codigo se lee en la celda y, al ejecutarla,
  se escribe en la carpeta `_dcfd_src/dcfd/` junto al notebook), cada una con
  una explicacion breve;
- los numeros de la configuracion completa (results/*.json que lee el notebook)
  van incrustados en una celda de datos, con fecha y commit, que los escribe en
  `_dcfd_results/`;
- las dos figuras de la ampliacion (RESULT_FIGURES) ya van incrustadas en el notebook de
  origen como adjuntos de sus celdas de texto y se copian tal cual;
- la celda de imports cambia solo las rutas (ROOT, RESULTS).
El resultado no se edita a mano: se vuelve a generar con este script.
"""
import base64
import copy
import datetime
import json
import shutil
import subprocess
import sys
import tempfile
import textwrap
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "notebooks" / "tarea15.ipynb"
TARGET = ROOT / "notebooks" / "tarea15_entrega.ipynb"
HTML_TARGET = TARGET.with_suffix(".html")   # copia de lectura, junto al notebook
RELEASE_TAG = "entrega-v1"                  # etiqueta del repositorio que lleva esta entrega
REPO_URL = "https://github.com/vikav8808/tarea15-dcfd"
SRC_DIR, RESULTS_DIR = "_dcfd_src", "_dcfd_results"

# modulos que usa el notebook, en orden de dependencia, con su explicacion
MODULES = [
    ("__init__.py", "Paquete `dcfd`. Al importarlo se activa la precisión doble de JAX "
                    "(`jax_enable_x64`), necesaria para verificar el gradiente a $10^{-6}$."),
    ("euler.py", "Física: conversión entre variables conservadas y primitivas, velocidad del "
                 "sonido, limitadores de pendiente (minmod, van Leer, van Albada) y flujo "
                 "numérico HLLC con las velocidades de onda de Davis."),
    ("solver.py", "Solver de volúmenes finitos: reconstrucción MUSCL, flujo HLLC, integración "
                  "SSP-RK2, esquema con separación dimensional de Strang (`split`) o sin ella "
                  "(`unsplit`), bucle temporal con `lax.scan`, versión por lotes con `vmap` y "
                  "versión con *checkpointing* (`simulate_checkpointed`). Paso de tiempo y "
                  "número de pasos fijos."),
    ("numpy_reference.py", "Solver gemelo en NumPy puro, sin JAX. Solo sirve de referencia: "
                           "el solver de JAX debe dar lo mismo a redondeo."),
    ("exact_riemann.py", "Solución exacta del problema de Riemann (NumPy y SciPy). Solo "
                         "referencia para el tubo de Sod."),
    ("cases.py", "Condiciones iniciales y casos de validación: tubo de Sod, onda de densidad "
                 "suave, pulso de presión, pulso periódico y estado suave genérico."),
    ("gradcheck.py", "Funcional de coste, gradiente con `jax.grad` y verificación con "
                     "diferencias finitas centradas: tabla del error por $h$ y los $h$ en los "
                     "que se exige el requisito (`H_REQUIREMENT`)."),
    ("cost.py", "Medida del coste del gradiente: tiempo y pico de memoria residente (`VmHWM`), "
                "con un proceso nuevo por medida. La memoria solo se puede medir en Linux."),
    ("optimize.py", "Optimización: problema A (4 parámetros del pulso periódico) y problema B "
                    "(campo inicial de densidad completo) con Adam (Optax) dentro de "
                    "`lax.scan`, L-BFGS, espectro del hessiano y coste del gradiente."),
    ("drive.py", "La ampliación (sección 7): fuente de calentamiento $P(t)\\,g(x)$ en la ecuación de la "
                 "energía, simulación con la fuente (`simulate_driven`), pérdida, diagnósticos, "
                 "familia de rampas y optimización con SLSQP sobre el símplex. La sección 7 solo "
                 "muestra su código y sus resultados guardados: no lo ejecuta."),
]
# resultados de la configuracion completa que lee el notebook
RESULT_FILES = ["gradcheck.json", "cost.json", "opt_params.json", "opt_multistart.json",
                "opt_field.json", "opt_hessian.json", "opt_cost.json",
                # la ampliacion (seccion 7): solo se leen, no se recalculan
                "pulso_fuerte.json", "pulso_slsqp.json", "pulso_rampa_lisa.json", "pulso_simplex.json",
                "pulso_malla.json", "pulso_grad.json", "pulso_medidas.json"]
# figuras de la ampliacion: van incrustadas en las celdas de texto de notebooks/tarea15.ipynb
# como adjuntos (attachment:<nombre>), copia exacta de results/<nombre>
RESULT_FIGURES = ["pulso_fuerte.png", "pulso_slsqp.png"]

OLD_PATHS = '''# raiz del repositorio: este notebook vive en <repo>/notebooks
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
RESULTS = ROOT / "results"  # resultados de `python run_all.py` (configuracion completa)
'''
NEW_PATHS = f'''# notebook autocontenido: el codigo de dcfd y los resultados de la configuracion
# completa se han escrito mas arriba en dos carpetas junto al notebook
sys.path.insert(0, str(Path.cwd() / "{SRC_DIR}"))
RESULTS = Path.cwd() / "{RESULTS_DIR}"  # numeros de `python run_all.py`, incrustados en este notebook
'''
IMPORTS_HEADING = "## 1. Imports y configuración"


def _git(*args):
    """Salida de un comando de git; cadena vacia si no hay repositorio."""
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _cell(kind, text, **metadata):
    cell = dict(cell_type=kind, metadata=metadata, source=text.splitlines(keepends=True))
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    return cell


def encode_results(files):
    """Diccionario nombre -> texto del fichero, comprimido (zlib) y en base64."""
    payload = json.dumps({name: (ROOT / "results" / name).read_text() for name in files})
    return base64.b64encode(zlib.compress(payload.encode(), 9)).decode()


def decode_results(blob):
    return json.loads(zlib.decompress(base64.b64decode(blob)).decode())


def build():
    """Devuelve el notebook de entrega (sin ejecutar) como diccionario."""
    nb = json.loads(SOURCE.read_text())
    commit = _git("rev-parse", "--short", "HEAD") or "desconocido"
    dirty = bool(_git("status", "--porcelain", "--", "src", "results", "notebooks/tarea15.ipynb"))
    stamp = datetime.date.today().isoformat()
    origin = f"commit `{commit}`" + (" más cambios sin guardar" if dirty else "")

    cells = copy.deepcopy(nb["cells"])
    for c in cells:   # se entrega ejecutado: las salidas se generan al ejecutar
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None

    # --- cabecera y cita del repositorio
    assert "".join(cells[0]["source"]).startswith("# Tarea 15"), "la celda 0 ya no es la cabecera"
    header = _cell("markdown", textwrap.dedent(f"""\
        # Tarea 15: CFD diferenciable con JAX y gradientes automáticos en un solver de Euler 2D

        Nombre: Viktoria Kvartyuk Nyunina

        **Trabajo:** «CFD con LLMs» (prof. Pedro Velarde)
        **Asignatura:** Métodos Numéricos Avanzados (Máster en Ciencia y Tecnología Nuclear, Universidad Politécnica de Madrid)
        **Fecha:** diciembre de 2026 (entrega: 9 de diciembre de 2026)"""))
    about = _cell("markdown", textwrap.dedent(f"""\
        **Sobre este notebook.** Es autocontenido: incluye el código del solver y los números de
        la configuración completa, y se ejecuta sin ningún otro fichero (Restart & Run All;
        unos 4 minutos con `QUICK = True`). La sección 7 (la ampliación) no se recalcula: muestra
        resultados y figuras ya calculados, incrustados aquí. Se genera de forma automática
        (`tools/build_notebook.py`, {stamp}, {origin}) a partir del repositorio del trabajo,
        <{REPO_URL}> (etiqueta `{RELEASE_TAG}`), donde están además:

        - `tests/`: los tests de `pytest` (soluciones exactas, conservación, orden de
          convergencia, JAX = NumPy, gradiente frente a diferencias finitas, optimización);
        - `run_all.py`: el programa que genera todos los resultados y figuras de la
          configuración completa (`results/`), incluidos los de la ampliación (grupos `pulso` y `cierre`);
        - `report/claude_log.md`: el registro de los errores y respuestas engañosas de Claude
          durante el trabajo, con cómo se detectó y se corrigió cada uno."""))

    # --- codigo de los modulos
    code = [_cell("markdown", textwrap.dedent(f"""\
        ## 0. Código del solver (paquete `dcfd`)

        Las celdas siguientes contienen, sin cambios, el código de los módulos del paquete
        `dcfd` del repositorio (`src/dcfd`) que usa este notebook. Cada celda empieza por
        `%%writefile`: al ejecutarla, su contenido se escribe en la carpeta `{SRC_DIR}/dcfd/`,
        junto al notebook, y el resto del notebook lo importa desde ahí como un paquete normal
        (hace falta que sea un paquete importable porque la medida de memoria lanza cada
        configuración en un proceso nuevo). Para leer el trabajo se puede saltar a la
        [sección 1](#1.-Imports-y-configuración); la sección 4 explica la implementación."""))]
    code.append(_cell("code", "import os\n\n"
                              f'os.makedirs("{SRC_DIR}/dcfd", exist_ok=True)\n'
                              f'os.makedirs("{RESULTS_DIR}", exist_ok=True)\n'))
    for name, text in MODULES:
        source = (ROOT / "src" / "dcfd" / name).read_text()
        code.append(_cell("markdown", f"**`dcfd/{name}`** — {text}"))
        code.append(_cell("code", f"%%writefile {SRC_DIR}/dcfd/{name}\n{source}"))

    # --- datos de la configuracion completa
    blob = encode_results(RESULT_FILES)
    lines = "\n".join(textwrap.wrap(blob, 100))
    code.append(_cell("markdown", textwrap.dedent(f"""\
        **Datos de la configuración completa.** La celda siguiente contiene, comprimidos, los
        ficheros de resultados que genera `python run_all.py` en el repositorio
        ({", ".join(f"`{n}`" for n in RESULT_FILES)}), tal como estaban el {stamp} en el
        {origin}. Al ejecutarla se escriben en `{RESULTS_DIR}/`. Con `QUICK = True` el
        notebook muestra esos números junto a los que calcula en vivo en mallas reducidas.""")))
    code.append(_cell("code", textwrap.dedent(f"""\
        # Generado por tools/build_notebook.py el {stamp} ({origin.replace('`', '')}). No editar a mano.
        # Contenido: results/*.json de la configuracion completa, json -> zlib -> base64.
        import base64, json, zlib
        from pathlib import Path

        RESULTS_BLOB = \"\"\"
        """) + lines + textwrap.dedent(f"""
        \"\"\"
        for _name, _text in json.loads(zlib.decompress(base64.b64decode(RESULTS_BLOB))).items():
            Path("{RESULTS_DIR}", _name).write_text(_text)
            print(f"{RESULTS_DIR}/{{_name}}: {{len(_text) / 1024:.0f}} kB")
        del RESULTS_BLOB
        """), jupyter=dict(source_hidden=True)))

    # --- celda de imports: solo cambian las rutas
    out = [header, about]
    replaced_paths = replaced_text = False
    for c in cells[1:]:
        text = "".join(c["source"])
        if c["cell_type"] == "markdown" and text.startswith(IMPORTS_HEADING):
            out += code   # el codigo va justo antes de la seccion 1 (despues del resumen y el indice)
            c["source"] = (IMPORTS_HEADING + "\n\n"
                "Una sola celda con todos los imports. El código del solver es el paquete `dcfd` "
                f"escrito por las celdas de la sección 0 en `{SRC_DIR}/`. Al importar `dcfd` se "
                "activa `jax_enable_x64`; aquí se repite de forma explícita porque la "
                "verificación del gradiente ($<10^{-6}$) no es alcanzable en precisión simple. "
                "Se fija la ejecución en CPU para que los tiempos medidos sean comparables con "
                "los del informe.").splitlines(keepends=True)
            replaced_text = True
        if c["cell_type"] == "code" and OLD_PATHS in text:
            c["source"] = text.replace(OLD_PATHS, NEW_PATHS).splitlines(keepends=True)
            replaced_paths = True
        out.append(c)
    assert replaced_paths and replaced_text, "no se han encontrado las celdas de imports esperadas"
    # el indice gana una entrada para la seccion 0
    for c in out:
        text = "".join(c["source"])
        if c["cell_type"] == "markdown" and text.startswith("## Índice"):
            first = "1. [Imports y configuración]"
            assert first in text
            c["source"] = text.replace(
                first, "0. [Código del solver](#0.-Código-del-solver-(paquete-dcfd))\n" + first
            ).splitlines(keepends=True)
    for c in out:
        c.pop("id", None)
    nb["cells"] = out
    nb["nbformat_minor"] = 4   # sin identificadores de celda: el resultado es reproducible
    return nb


def execute_outside_repo(nb):
    """Ejecuta el notebook con nbconvert en una carpeta vacia fuera del
    repositorio y devuelve (texto del notebook ejecutado, segundos)."""
    import os
    import time

    with tempfile.TemporaryDirectory(prefix="tarea15_entrega_") as tmp:
        tmp = Path(tmp)
        assert ROOT not in tmp.resolve().parents and not any(tmp.iterdir())
        (tmp / TARGET.name).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}   # sin src/ ni ROS
        t0 = time.perf_counter()
        subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook",
                        "--execute", "--inplace", "--ExecutePreprocessor.timeout=-1",
                        TARGET.name], cwd=tmp, env=env, check=True)
        seconds = time.perf_counter() - t0
        print("ficheros creados al ejecutar:", sorted(p.name for p in tmp.iterdir()))
        return (tmp / TARGET.name).read_text(), seconds


def export_html():
    """Exporta el notebook ejecutado a HTML (nbconvert), junto al notebook."""
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "html",
                    "--output", HTML_TARGET.name, TARGET.name], cwd=TARGET.parent, check=True)


if __name__ == "__main__":
    notebook = build()
    if "--sin-ejecutar" in sys.argv[1:]:
        TARGET.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")
        print(f"{TARGET} generado sin ejecutar")
    else:
        executed, seconds = execute_outside_repo(notebook)
        TARGET.write_text(executed)
        export_html()
        errors = [o for c in json.loads(executed)["cells"] for o in c.get("outputs", [])
                  if o.get("output_type") == "error"]
        print(f"{TARGET}: ejecutado fuera del repositorio en {seconds:.0f} s, "
              f"{len(errors)} errores, {TARGET.stat().st_size / 1e6:.2f} MB; "
              f"HTML en {HTML_TARGET.name}, {HTML_TARGET.stat().st_size / 1e6:.2f} MB")
        sys.exit(1 if errors else 0)
