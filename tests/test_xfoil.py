import shutil
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from airfoil_optimizer import (
    Airfoil,
    XfoilError,
    find_xfoil,
    fit_parsec,
    naca4,
    run_xfoil,
    run_xfoil_at_lift,
    xfoil,
)

HEADER = """
       XFOIL         Version 6.99

   alpha    CL        CD       CDp       CM     Top_Xtr  Bot_Xtr
  ------ -------- --------- --------- -------- -------- --------
"""


def row(alpha, cd=0.007, cl=0.5):
    return f"{alpha:8.3f}   {cl:.4f}   {cd:.5f}   0.00200  -0.0500   0.4000   0.9000\n"


@pytest.fixture
def fake_xfoil(monkeypatch, tmp_path):
    """Replace the XFOIL process with a function that decides which angles converge."""
    program = tmp_path / "xfoil"
    program.touch()
    monkeypatch.setenv("XFOIL_PATH", str(program))
    calls = []

    def install(converges, hangs=False):
        def run(command, *, input, cwd, timeout, **_):
            angles = [float(x.split()[1]) for x in input.splitlines() if x.startswith("ALFA")]
            calls.append(angles)
            rows = "".join(row(a, cl=len(calls) / 10) for a in angles if converges(a, len(calls)))
            Path(cwd, "polar.txt").write_text(HEADER + rows)
            if hangs:
                raise subprocess.TimeoutExpired(command, timeout)

        # Replace it only inside our module: NumPy also uses subprocess.run.
        fake = SimpleNamespace(
            run=run, DEVNULL=subprocess.DEVNULL, TimeoutExpired=subprocess.TimeoutExpired
        )
        monkeypatch.setattr(xfoil, "subprocess", fake)
        return calls

    return install


def test_read_polar_ignores_invalid_rows():
    broken = "   3.000 ********   0.00700   0.00200  -0.0500   0.4000   0.9000\n"
    nan = "   4.000      NaN   0.00700   0.00200  -0.0500   0.4000   0.9000\n"
    cut = "   5.000   0.5000\n"
    text = HEADER + row(1) + row(2, cd=-0.001) + broken + nan + cut + row(6)
    assert list(xfoil._read_polar(text)) == [1.0, 6.0]
    assert xfoil._read_polar(HEADER) == {}


def test_results_keep_the_requested_order_and_mark_failures(fake_xfoil):
    calls = fake_xfoil(lambda angle, call: angle != 4)
    polar = run_xfoil(naca4("0012"), [4, -2, 0, 2, 2], 1e6)
    np.testing.assert_array_equal(polar.alpha, [4, -2, 0, 2, 2])
    np.testing.assert_array_equal(polar.converged, [False, True, True, True, True])
    assert np.isnan(polar.cd[0]) and not polar.timed_out
    values = [polar.cd, polar.cdp, polar.cm, polar.transition_upper, polar.transition_lower]
    assert [float(v[1]) for v in values] == [0.007, 0.002, -0.05, 0.4, 0.9]
    assert calls == [[0, 2, 4], [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4], [-2]]


def test_smaller_steps_can_recover_an_angle(fake_xfoil):
    calls = fake_xfoil(lambda angle, call: angle != -4 or call == 2)
    polar = run_xfoil(naca4("0012"), [-4, -2], 1e6)
    # -2 keeps its first solution (cl = 0.1); only -4 comes from the second run.
    np.testing.assert_array_equal(polar.cl, [0.2, 0.1])
    assert calls[1] == [0, -0.5, -1, -1.5, -2, -2.5, -3, -3.5, -4]


def test_angles_beyond_the_limit_are_not_retried(fake_xfoil):
    calls = fake_xfoil(lambda angle, call: angle < 1)
    run_xfoil(naca4("0012"), [0, 40], 1e6)
    assert calls == [[0, 40]]
    run_xfoil(naca4("0012"), [1, 40], 1e6)
    assert calls[1:] == [[1, 40], [0, 0.5, 1]]


def test_stopped_run_keeps_its_rows_and_is_not_repeated(fake_xfoil):
    calls = fake_xfoil(lambda angle, call: angle < 4, hangs=True)
    polar = run_xfoil(naca4("0012"), [2, 4], 1e6)
    assert polar.timed_out and len(calls) == 1
    np.testing.assert_array_equal(polar.converged, [True, False])


def test_run_without_results_table_is_an_error(fake_xfoil, monkeypatch):
    fake_xfoil(lambda angle, call: True)
    monkeypatch.setattr(xfoil.subprocess, "run", lambda *args, **kwargs: None)
    with pytest.raises(XfoilError, match="without starting"):
        run_xfoil(naca4("0012"), [0], 1e6)


@pytest.mark.parametrize(
    ("alphas", "options"),
    [
        ([], {}),
        ([np.nan], {}),
        ([0], {"reynolds": 0}),
        ([0], {"reynolds": np.nan}),
        ([0], {"mach": 1.0}),
    ],
)
def test_invalid_conditions_are_rejected(fake_xfoil, alphas, options):
    calls = fake_xfoil(lambda angle, call: True)
    with pytest.raises(ValueError):
        run_xfoil(naca4("0012"), alphas, **{"reynolds": 1e6, **options})
    assert not calls


def test_crossed_surfaces_never_reach_xfoil(fake_xfoil):
    calls = fake_xfoil(lambda angle, call: True)
    good = naca4("0012")
    crossed = Airfoil("bad", good.x_lower, good.y_lower, good.x_upper, good.y_upper)
    with pytest.raises(ValueError, match="cross"):
        run_xfoil(crossed, [0], 1e6)
    assert not calls


def test_fixed_lift_tries_a_second_start_and_keeps_order(monkeypatch, tmp_path):
    program = tmp_path / "xfoil"
    program.touch()
    scripts = []

    def run_once(path, airfoil, script, timeout):
        scripts.append(script)
        rows = {9.0: (0.1, 0.02, 0, 0, 0, 0)}  # the starting angle, which must be ignored
        for lift in [float(x.split()[1]) for x in script.splitlines() if x.startswith("CL")]:
            if lift == 0.4 or (lift == 0.8 and "ALFA" not in script):
                rows[10 * lift] = (lift, 0.007, 0.002, -0.05, 0.4, 0.9)
        return rows, False

    monkeypatch.setattr(xfoil, "_run_once", run_once)
    polar = run_xfoil_at_lift(naca4("0012"), [0.8, 1.2, 0.4], 1e6, executable=program)
    np.testing.assert_array_equal(polar.alpha, [8, np.nan, 4])
    np.testing.assert_array_equal(polar.converged, [True, False, True])
    # One process for all the lifts, then one for each lift that failed.
    assert len(scripts) == 3
    assert "ALFA 1.600\nCL 0.40000\nCL 0.80000\nCL 1.20000\n" in scripts[0]


def test_fixed_lift_stops_after_a_hang(monkeypatch, tmp_path):
    program = tmp_path / "xfoil"
    program.touch()
    calls = []
    monkeypatch.setattr(xfoil, "_run_once", lambda *args: calls.append(args) or ({}, True))
    polar = run_xfoil_at_lift(naca4("0012"), [0.2, 0.4], 1e6, executable=program)
    assert polar.timed_out and not polar.converged.any() and len(calls) == 1


def test_missing_program_has_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.delenv("XFOIL_PATH", raising=False)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(XfoilError, match="XFOIL_PATH"):
        find_xfoil()
    with pytest.raises(XfoilError, match="not found at"):
        find_xfoil(tmp_path / "nothing.exe")


# The tests below run the real program.
try:
    find_xfoil()
    HAS_XFOIL = True
except XfoilError:
    HAS_XFOIL = False
needs_xfoil = pytest.mark.skipif(not HAS_XFOIL, reason="XFOIL is not installed")


@needs_xfoil
def test_real_results_match_a_manual_xfoil_session():
    # Values from typing the same commands in XFOIL 6.99 by hand, without this package.
    polar = run_xfoil(naca4("2412"), [0, 4, 8], 1e6)
    np.testing.assert_allclose(polar.cl, [0.2411, 0.7168, 1.0881], atol=2e-3)
    np.testing.assert_allclose(polar.cd, [0.00563, 0.00701, 0.01254], atol=1e-4)


@needs_xfoil
def test_real_symmetric_airfoil_gives_symmetric_results():
    polar = run_xfoil(naca4("0012"), [-6, -3, 0, 3, 6], 1e6)
    np.testing.assert_allclose(polar.cl, -polar.cl[::-1], atol=2e-3)
    np.testing.assert_allclose(polar.cd, polar.cd[::-1], atol=1e-4)
    np.testing.assert_allclose(polar.transition_upper, polar.transition_lower[::-1], atol=5e-3)


@needs_xfoil
def test_real_conditions_reach_xfoil():
    def drag(**options):
        return run_xfoil(naca4("0012"), [2], **{"reynolds": 1e6, **options})

    base = drag()
    assert drag(reynolds=5e6).cd[0] < base.cd[0]
    assert drag(mach=0.5).cl[0] > 1.05 * base.cl[0]
    assert drag(n_crit=4).transition_upper[0] < base.transition_upper[0] - 0.02


@needs_xfoil
def test_real_failure_is_reported_as_nan():
    polar = run_xfoil(naca4("2412"), [4, 40], 1e6)
    np.testing.assert_array_equal(polar.converged, [True, False])


@needs_xfoil
def test_real_hang_is_stopped(monkeypatch):
    # Skip the geometry check on purpose, to send XFOIL a shape that blocks it.
    parameters = replace(fit_parsec(naca4("2412")).parameters, z_upper=-0.07)
    monkeypatch.setattr(Airfoil, "surfaces_cross", lambda self: False)
    start = time.perf_counter()
    polar = run_xfoil(parameters.to_airfoil(), [0, 4], 1e6, timeout=2)
    assert polar.timed_out and not polar.converged.any()
    assert time.perf_counter() - start < 15


@needs_xfoil
def test_real_fixed_lift_agrees_with_fixed_angle():
    at_lift = run_xfoil_at_lift(naca4("2412"), [0.5, 0.9], 1e6)
    at_angle = run_xfoil(naca4("2412"), at_lift.alpha, 1e6)
    np.testing.assert_allclose(at_lift.cl, [0.5, 0.9], atol=1e-4)
    np.testing.assert_allclose(at_angle.cl, [0.5, 0.9], atol=2e-3)
    np.testing.assert_allclose(at_angle.cd, at_lift.cd, atol=5e-5)
