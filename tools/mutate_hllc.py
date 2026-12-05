"""Prueba de mutacion del flujo HLLC.

Copia src/ y tests/ a un directorio temporal, introduce UN error en hllc_flux
(solo en la version JAX, y tambien en JAX y en el gemelo NumPy a la vez) y
ejecuta los tests: una mutacion que no hace fallar ningun test es un hueco de
la bateria. No toca el repositorio.

    python tools/mutate_hllc.py                      (tests de fisica, ~10 min)
    python tools/mutate_hllc.py tests/test_euler.py  (solo los del flujo, ~15 s)
"""
import json, os, re, shutil, subprocess, sys, tempfile

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = tempfile.mkdtemp(prefix="mutate_hllc_")
PY = sys.executable
MUT={
 "M1 signo de (pR - pL) en S*": [("euler.py","pr - pl + ul * ql","pl - pr + ul * ql"),("numpy_reference.py","pr - pl + ul * ql","pl - pr + ul * ql")],
 "M2 min -> max en SL": [("euler.py","SL = jnp.minimum(","SL = jnp.maximum("),("numpy_reference.py","SL, SR = np.minimum(","SL, SR = np.maximum(")],
 "M3 sin termino p/q en la energia estrella": [("euler.py","(Ss - u) * (Ss + p / q)","(Ss - u) * (Ss)"),("numpy_reference.py","(Ss - u) * (Ss + p / q)","(Ss - u) * (Ss)")],
 "M4 FsL y FsR intercambiados": [("euler.py","jnp.where(Ss >= 0.0, FsL, jnp.where(SR > 0.0, FsR, FR))","jnp.where(Ss >= 0.0, FsR, jnp.where(SR > 0.0, FsL, FR))"),("numpy_reference.py","(WL, SL, ql, Ss >= 0.0),\n        (WR, SR, qr, Ss < 0.0),","(WL, SL, ql, Ss < 0.0),\n        (WR, SR, qr, Ss >= 0.0),")],
}
TESTS=sys.argv[1:] or ["tests/test_euler.py","tests/test_solver.py","tests/test_task9_solver.py"]
out={}
for name,edits in MUT.items():
    for scope,eds in (("solo JAX",edits[:1]),("JAX y NumPy",edits)):
        d=os.path.join(S,"mutant"); shutil.rmtree(d,ignore_errors=True); os.makedirs(d)
        for sub in ("src","tests"): shutil.copytree(os.path.join(SRC,sub),os.path.join(d,sub),ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(os.path.join(SRC,"pyproject.toml"),d)
        for f,old,new in eds:
            p=os.path.join(d,"src/dcfd",f); t=open(p).read(); assert t.count(old)==1,(f,old); open(p,"w").write(t.replace(old,new))
        env={k:v for k,v in os.environ.items() if k!="PYTHONPATH"}; env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"]="1"
        r=subprocess.run([PY,"-m","pytest","-q","--tb=no","-rf","-p","no:cacheprovider"]+TESTS,cwd=d,env=env,capture_output=True,text=True)
        failed=sorted(set(re.findall(r"FAILED (\S+)",r.stdout)))
        last=r.stdout.strip().splitlines()[-1]
        out[f"{name} | {scope}"]=failed
        print(f"{name} | {scope}: {last}",flush=True)
        for f in failed: print("     ",f,flush=True)
print(json.dumps(out, indent=1))
shutil.rmtree(S, ignore_errors=True)
