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

    read = set(re.findall(r'RESULTS / \\?"([a-z_0-9]+\.json)', bn.SOURCE.read_text()))
    assert read and read <= set(bn.RESULT_FILES), read - set(bn.RESULT_FILES)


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
