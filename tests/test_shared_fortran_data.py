"""Every GFSDynamicalCore of a process shares one set of Fortran arrays: deleting one core must
not free them while another still steps with them."""
import subprocess
import sys

import pytest

SETUP = """
import faulthandler, gc
from datetime import timedelta
import climt
from sympl._core.tracers import reset_packers
from gfs_dynamical_core import GFSDynamicalCore
from gfs_dynamical_core import component

freed = []
real_shut_down = component._gfs_dynamics.shut_down_model
def shut_down():
    freed.append(True)
    real_shut_down()
component._gfs_dynamics.shut_down_model = shut_down
faulthandler.enable()

def core():
    return GFSDynamicalCore([])

def start(dycore):
    state = climt.get_default_state([dycore], grid_state=climt.get_grid(nx=32, ny=16, nz=10))
    state['eastward_wind'].values[:] = 5.
    step(dycore, state)
    return state

def step(dycore, state):
    state.update(dycore(state, timedelta(minutes=10))[1])

def collect():
    reset_packers()     # sympl's registry of tracer packers keeps every core alive
    gc.collect()
"""

CASES = {
    # the reported crash
    "older core deleted": """
old = core(); start(old)
new = core(); state = start(new)
del old; collect()
assert not freed
step(new, state)
""",
    "newer core deleted": """
old = core(); state = start(old)
new = core(); start(new)
del new; collect()
assert not freed
step(old, state)
""",
    "core that never stepped deleted": """
used = core(); state = start(used)
unused = core()
del unused; collect()
assert not freed
step(used, state)
""",
    "last core deleted, then a new one": """
first = core(); start(first)
second = core(); start(second)
del first, second; collect()
assert len(freed) == 1
third = core(); state = start(third)
step(third, state)
""",
}


@pytest.mark.parametrize("case", CASES)
def test_shared_data_outlives_every_core_that_uses_it(case):
    """In a process of its own: a failure is a segmentation fault."""
    result = subprocess.run([sys.executable, "-c", SETUP + CASES[case] + "print('done')"],
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0 and "done" in result.stdout, result.stderr[-2000:]
