import numpy as np
import pytest

from airfoil_optimizer import naca4


def test_naca0012_matches_published_ordinates():
    # Abbott and von Doenhoff, Theory of Wing Sections: x and half thickness, in % of chord.
    x = np.array([5, 10, 20, 30, 40, 50, 60, 80, 90, 100]) / 100
    y = np.array([3.555, 4.683, 5.737, 6.002, 5.803, 5.294, 4.563, 2.623, 1.448, 0.126]) / 100
    airfoil = naca4("0012", n_points=2001)
    np.testing.assert_allclose(np.interp(x, airfoil.x_upper, airfoil.y_upper), y, atol=1e-5)


def test_symmetric_airfoil_has_mirrored_surfaces():
    airfoil = naca4("0015")
    np.testing.assert_allclose(airfoil.y_upper, -airfoil.y_lower)
    assert airfoil.max_thickness() == pytest.approx(0.15, abs=1e-4)


def test_naca2412_has_the_requested_camber():
    airfoil = naca4("2412", n_points=2001)
    # The midpoint of each pair of points lies on the camber line.
    x = (airfoil.x_upper + airfoil.x_lower) / 2
    camber = (airfoil.y_upper + airfoil.y_lower) / 2
    assert camber.max() == pytest.approx(0.02, abs=1e-6)
    assert x[np.argmax(camber)] == pytest.approx(0.4, abs=1e-3)


def test_naca2412_matches_published_ordinates():
    # UIUC airfoil database, in % of chord. That table is rounded: it differs from the
    # equations by up to 0.018% of the chord, so the limit here is 0.02%.
    x = np.array([5, 10, 20, 30, 40, 50, 60, 80, 90]) / 100
    upper = np.array([4.13, 5.63, 7.26, 7.88, 7.80, 7.24, 6.36, 3.75, 2.08]) / 100
    lower = np.array([-3.01, -3.75, -4.23, -4.12, -3.80, -3.34, -2.76, -1.50, -0.82]) / 100
    airfoil = naca4("2412", n_points=2001)
    np.testing.assert_allclose(np.interp(x, airfoil.x_upper, airfoil.y_upper), upper, atol=2e-4)
    np.testing.assert_allclose(np.interp(x, airfoil.x_lower, airfoil.y_lower), lower, atol=2e-4)


def test_thickness_is_perpendicular_to_the_camber_line():
    # Camber moves and rotates each pair of points, but must not change their distance.
    flat, curved = naca4("0012"), naca4("4412")
    distance = np.hypot(curved.x_upper - curved.x_lower, curved.y_upper - curved.y_lower)
    np.testing.assert_allclose(distance, flat.y_upper - flat.y_lower, atol=1e-12)


def test_trailing_edge_can_be_closed():
    opened, closed = naca4("0012"), naca4("0012", closed_trailing_edge=True)
    assert opened.y_upper[-1] == pytest.approx(0.00126)
    assert closed.y_upper[-1] == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("code", ["", "012", "00120", "24a2", "2400", "2012", "0412"])
def test_invalid_codes_are_rejected(code):
    with pytest.raises(ValueError):
        naca4(code)
