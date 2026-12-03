"""Medida de memoria de dcfd.cost: debe ser la del propio proceso."""
import subprocess
import sys

import pytest

from dcfd import cost

linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"),
                                reason="VmHWM solo existe en /proc de Linux")

CHILD = """
import resource
from dcfd import cost
print(cost._peak_mb(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
"""


@linux_only
def test_peak_is_at_least_current_rss():
    assert cost._peak_mb() >= cost._status_mb("VmRSS") > 0.0


@linux_only
def test_peak_memory_is_not_inherited_from_parent():
    """Regresion del fallo de ru_maxrss: un hijo lanzado por un padre que ocupa
    mucha memoria NO debe ver esa memoria en su pico. El hijo solo importa
    dcfd (JAX, ~275 MB); el padre reserva 1,5 GB antes de lanzarlo."""
    import os

    ballast = bytearray(1500 * 1024 * 1024)  # 1,5 GB tocados (ceros escritos)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    out = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True,
                         text=True, check=True).stdout.split()
    child_hwm, child_maxrss = float(out[-2]), float(out[-1])
    assert len(ballast) > 0
    print(f"hijo: VmHWM = {child_hwm:.0f} MB, ru_maxrss = {child_maxrss:.0f} MB (padre con 1500 MB)")
    assert child_hwm < 800.0, f"el pico del hijo ({child_hwm:.0f} MB) incluye memoria del padre"


@linux_only
def test_reset_peak_brings_peak_down_to_current_rss():
    block = bytearray(300 * 1024 * 1024)
    high = cost._peak_mb()
    del block
    if not cost._reset_peak():
        pytest.skip("el sistema no permite escribir en /proc/self/clear_refs")
    assert cost._peak_mb() < high - 200.0
    assert cost._peak_mb() >= cost._status_mb("VmRSS") - 1.0
