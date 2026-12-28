from dataclasses import astuple, replace

import numpy as np
import pytest

from airfoil_optimizer import Airfoil, ParsecParameters, cosine_spacing, fit_parsec, naca4
from airfoil_optimizer.parsec import evaluate_surface

EXAMPLE = ParsecParameters(
    radius_upper=0.015,
    x_upper=0.35,
    z_upper=0.08,
    curvature_upper=-0.6,
    radius_lower=0.009,
    x_lower=0.28,
    z_lower=-0.045,
    curvature_lower=0.5,
    z_trailing_edge=0.001,
    trailing_edge_gap=0.002,
    trailing_edge_angle=-0.08,
    wedge_angle=0.25,
)


def test_surfaces_meet_every_condition():
    p = EXAMPLE
    h = 1e-4
    cases = [
        (0.015, p.x_upper, p.z_upper, p.curvature_upper, 0.002, p.trailing_edge_angle - 0.125),
        (0.009, p.x_lower, p.z_lower, p.curvature_lower, 0.000, p.trailing_edge_angle + 0.125),
    ]
    for a, (radius, crest, height, curvature, end, angle) in zip(
        p.coefficients(), cases, strict=True
    ):
        # Derivatives are measured on the curve, independently of the solved equations.
        before, at, after = evaluate_surface(a, np.array([crest - h, crest, crest + h]))
        assert at == pytest.approx(height)
        assert (after - before) / (2 * h) == pytest.approx(0, abs=1e-6)
        assert (after - 2 * at + before) / h**2 == pytest.approx(curvature, rel=1e-4)
        last, finish, beyond = evaluate_surface(a, np.array([1 - h, 1, 1 + h]))
        assert finish == pytest.approx(end, abs=1e-12)
        assert (beyond - last) / (2 * h) == pytest.approx(np.tan(angle), abs=1e-6)
        # Near the nose the curve is a parabola with z^2 = 2 r x.
        assert evaluate_surface(a, np.array(1e-10)) ** 2 / 2e-10 == pytest.approx(radius, rel=1e-4)


def test_fit_recovers_known_parameters():
    fit = fit_parsec(EXAMPLE.to_airfoil())
    np.testing.assert_allclose(astuple(fit.parameters), astuple(EXAMPLE), atol=1e-8)
    assert fit.max_error < 1e-12


@pytest.mark.parametrize(
    ("code", "limit"), [("0012", 1e-4), ("0015", 1e-4), ("2412", 3e-4), ("4415", 1e-3)]
)
def test_fit_is_close_to_naca_airfoils(code, limit):
    airfoil = naca4(code)
    fit = fit_parsec(airfoil)
    rebuilt = fit.parameters.to_airfoil()
    assert fit.rms_error < limit
    assert not rebuilt.surfaces_cross()
    assert rebuilt.max_thickness() == pytest.approx(airfoil.max_thickness(), abs=1e-3)


def test_symmetric_airfoil_gives_symmetric_parameters():
    p = fit_parsec(naca4("0012")).parameters
    assert p.x_upper == pytest.approx(p.x_lower, abs=1e-5)
    assert p.z_upper == pytest.approx(-p.z_lower, abs=1e-6)
    assert p.trailing_edge_angle == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize(
    "change", [{"radius_upper": 0}, {"radius_lower": -1}, {"x_upper": 0}, {"x_lower": 1}]
)
def test_impossible_parameters_are_rejected(change):
    with pytest.raises(ValueError):
        replace(EXAMPLE, **change).coefficients()


def test_shapes_without_a_crest_are_rejected():
    x = cosine_spacing(51)
    ramp = Airfoil("ramp", x, np.sqrt(x), x, -np.sqrt(x))
    with pytest.raises(ValueError, match="crest"):
        fit_parsec(ramp)
