"""The model top's pressure comes from the grid, not from a sympl constant."""
import numpy as np
import pytest
import sympl

from gfs_dynamical_core._property_utils import GFSError, top_of_model_pressure


@pytest.mark.parametrize("p_top", [20.0, 500.0])
def test_top_pressure_is_the_top_a_coordinate(p_top):
    climt = pytest.importorskip("climt")
    grid = climt.get_grid(nz=10, p_toa_in_Pa=p_top)
    a = grid["atmosphere_hybrid_sigma_pressure_a_coordinate_on_interface_levels"].values
    b = grid["atmosphere_hybrid_sigma_pressure_b_coordinate_on_interface_levels"].values
    assert top_of_model_pressure(a, b) == p_top


def test_importing_gfs_sets_no_constant():
    import gfs_dynamical_core  # noqa: F401
    assert "top_of_model_pressure" not in sympl.get_constants_string()


def test_nonzero_top_b_is_refused():
    with pytest.raises(GFSError, match="b coordinate"):
        top_of_model_pressure(np.array([0.0, 20.0]), np.array([1.0, 0.1]))
