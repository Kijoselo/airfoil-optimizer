from types import SimpleNamespace

import numpy as np
import pytest

from airfoil_optimizer import XfoilError, find_xfoil, naca4, optimize, optimize_drag


@pytest.fixture
def fake_drag(monkeypatch, tmp_path):
    """Replace XFOIL with a known drag function. NaN means that XFOIL did not converge."""
    program = tmp_path / "xfoil"
    program.touch()
    monkeypatch.setenv("XFOIL_PATH", str(program))
    analyzed = []

    def install(function):
        def run(shape, lifts, reynolds, **_):
            analyzed.append((shape, lifts, reynolds))
            drag = np.array([function(shape, lift) for lift in lifts])
            moment = np.array([-lift * shape.y_upper.max() for lift in lifts])
            return SimpleNamespace(cd=drag, cm=moment, converged=np.isfinite(drag))

        monkeypatch.setattr(optimize, "run_xfoil_at_lift", run)
        return analyzed

    return install


def thickness_drag(shape, lift=0.5):
    """Thinner is better, so the thickness limit decides where the search ends."""
    return 0.05 * shape.max_thickness()


def test_search_stops_at_the_thickness_limit(fake_drag):
    analyzed = fake_drag(thickness_drag)
    airfoil = naca4("2412")
    result = optimize_drag(airfoil, 0.5, 1e6, generations=40, population=40)
    limit = airfoil.max_thickness()
    assert limit <= result.best.max_thickness() < 1.005 * limit
    # Shapes that are too thin are rejected before running XFOIL.
    assert all(shape.max_thickness() >= limit for shape, _, _ in analyzed)
    assert result.evaluations == 41 * 40 == len(analyzed) + result.not_analyzed
    assert analyzed[0][1:] == ([0.5], 1e6)


def test_result_describes_the_best_shape(fake_drag):
    fake_drag(thickness_drag)
    result = optimize_drag(naca4("2412"), 0.5, 1e6, generations=5, population=20)
    assert result.drag == pytest.approx(thickness_drag(result.best))
    assert result.drag == result.history[-1]
    assert len(result.history) == 6
    assert np.all(np.diff(result.history) <= 0)
    rebuilt = result.parameters.to_airfoil()
    np.testing.assert_array_equal(rebuilt.y_upper, result.best.y_upper)
    fitted = optimize.fit_parsec(result.original).parameters
    assert result.parameters.trailing_edge_gap == fitted.trailing_edge_gap
    assert result.parameters.z_trailing_edge == fitted.z_trailing_edge


def test_shapes_without_solution_never_win(fake_drag):
    # The best shapes by this function are exactly the ones that fail.
    fake_drag(lambda s, lift: np.nan if s.max_thickness() < 0.125 else thickness_drag(s))
    result = optimize_drag(naca4("2412"), 0.5, 1e6, generations=15, population=30)
    assert result.not_converged > 0
    assert result.best.max_thickness() >= 0.125


def test_crossed_shapes_are_rejected_before_xfoil(fake_drag):
    analyzed = fake_drag(thickness_drag)
    # With such a wide range, many shapes are thick enough but cross near the trailing edge.
    result = optimize_drag(naca4("2412"), 0.5, 1e6, margin=0.95, generations=3, population=60)
    assert result.not_analyzed > 0
    assert not any(shape.surfaces_cross() for shape, _, _ in analyzed)


def test_score_is_the_mean_over_all_lifts(fake_drag):
    analyzed = fake_drag(lambda s, lift: lift * thickness_drag(s))
    result = optimize_drag(naca4("2412"), [0.2, 0.4, 0.9], 1e6, generations=3, population=20)
    assert analyzed[0][1] == [0.2, 0.4, 0.9]
    assert result.drag == pytest.approx(0.5 * thickness_drag(result.best))


def test_shape_that_fails_at_one_lift_never_wins(fake_drag):
    def drag(shape, lift):
        fails = lift == 0.8 and shape.max_thickness() < 0.125
        return np.nan if fails else thickness_drag(shape)

    fake_drag(drag)
    result = optimize_drag(naca4("2412"), [0.2, 0.8], 1e6, generations=15, population=30)
    assert result.not_converged > 0
    assert result.best.max_thickness() >= 0.125


def test_moment_limit_applies_to_the_worst_lift(fake_drag):
    # More height is always better, but it also increases the moment.
    fake_drag(lambda s, lift: 0.02 - 0.1 * s.y_upper.max())
    options = {"generations": 40, "population": 40}
    free = optimize_drag(naca4("2412"), [0.2, 0.8], 1e6, **options)
    limited = optimize_drag(naca4("2412"), [0.2, 0.8], 1e6, moment_limit=0.07, **options)
    assert free.over_moment == 0 and 0.8 * free.best.y_upper.max() > 0.07
    assert 0.99 * 0.07 < 0.8 * limited.best.y_upper.max() <= 0.07
    assert limited.over_moment > 0
    with pytest.raises(RuntimeError, match="no valid shape"):
        optimize_drag(naca4("2412"), 0.5, 1e6, moment_limit=1e-6, generations=1, population=5)


def test_same_seed_gives_same_result_with_any_number_of_workers(fake_drag):
    fake_drag(thickness_drag)
    options = {"generations": 5, "population": 20}
    one = optimize_drag(naca4("2412"), 0.5, 1e6, seed=3, workers=1, **options)
    four = optimize_drag(naca4("2412"), 0.5, 1e6, seed=3, workers=4, **options)
    other = optimize_drag(naca4("2412"), 0.5, 1e6, seed=4, workers=4, **options)
    assert one.parameters == four.parameters != other.parameters


def test_parameters_stay_in_range_and_limits_are_reported(fake_drag):
    # A higher upper surface is always better, so it must end at its limit.
    fake_drag(lambda s, lift: 0.02 - 0.1 * s.y_upper.max())
    result = optimize_drag(naca4("2412"), 0.5, 1e6, margin=0.1, generations=40, population=40)
    start = optimize.fit_parsec(result.original).parameters
    assert "z_upper" in result.at_limit
    for name in optimize.FREE:
        ratio = getattr(result.parameters, name) / getattr(start, name)
        assert 0.9 - 1e-9 <= ratio <= 1.1 + 1e-9


def test_search_without_any_solution_is_an_error(fake_drag):
    fake_drag(lambda shape, lift: np.nan)
    with pytest.raises(RuntimeError, match="no valid shape"):
        optimize_drag(naca4("2412"), 0.5, 1e6, generations=1, population=5)


@pytest.mark.parametrize(
    "options", [{"margin": 0}, {"margin": 1}, {"generations": 0}, {"moment_limit": 0}]
)
def test_invalid_options_are_rejected(fake_drag, options):
    fake_drag(thickness_drag)
    with pytest.raises(ValueError):
        optimize_drag(naca4("2412"), 0.5, 1e6, **options)


try:
    find_xfoil()
    HAS_XFOIL = True
except XfoilError:
    HAS_XFOIL = False


@pytest.mark.skipif(not HAS_XFOIL, reason="XFOIL is not installed")
def test_real_search_beats_the_fit():
    result = optimize_drag(naca4("2412"), 0.5, 1e6, generations=3, population=20)
    drag = [
        optimize.run_xfoil_at_lift(shape, [0.5], 1e6).cd[0] for shape in (result.fit, result.best)
    ]
    assert drag[1] == pytest.approx(result.drag)
    assert drag[1] < 0.97 * drag[0]
    assert result.best.max_thickness() >= result.original.max_thickness()
