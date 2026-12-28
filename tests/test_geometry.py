import numpy as np
import pytest

from airfoil_optimizer import Airfoil, cosine_spacing, naca4


def test_cosine_spacing_is_denser_at_the_edges():
    x = cosine_spacing(51)
    steps = np.diff(x)
    assert x[0] == 0
    assert x[-1] == pytest.approx(1)
    assert steps[0] < steps[25] / 10
    np.testing.assert_allclose(steps, steps[::-1])


def test_coordinates_follow_xfoil_order():
    path = naca4("0012", n_points=11).coordinates()
    assert path.shape == (21, 2)  # the leading edge is not repeated
    assert path[0, 0] == pytest.approx(1)
    assert path[0, 1] > 0
    np.testing.assert_allclose(path[10], [0, 0], atol=1e-12)
    assert path[-1, 1] < 0


def test_crossed_surfaces_are_detected():
    good = naca4("0012")
    swapped = Airfoil("bad", good.x_lower, good.y_lower, good.x_upper, good.y_upper)
    assert not good.surfaces_cross()
    assert swapped.surfaces_cross()


def test_saved_file_can_be_read_back(tmp_path):
    airfoil = naca4("2412")
    path = tmp_path / "airfoil.dat"
    airfoil.save_dat(path)
    assert path.read_text(encoding="utf-8").splitlines()[0] == "NACA 2412"
    np.testing.assert_allclose(np.loadtxt(path, skiprows=1), airfoil.coordinates(), atol=1e-6)


def test_bad_coordinates_are_rejected():
    x = np.array([0.0, 1.0])
    with pytest.raises(ValueError, match="same length"):
        Airfoil("bad", x, np.zeros(3), x, x)
    with pytest.raises(ValueError, match="finite"):
        Airfoil("bad", x, np.array([0.0, np.nan]), x, x)
