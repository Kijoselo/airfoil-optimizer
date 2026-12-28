# Airfoil optimizer

A Python package that changes the shape of an airfoil to reduce its drag, using PARSEC to describe the shape and XFOIL to analyze it.

![NACA 2412 and two optimized airfoils, with their drag at each lift coefficient](docs/optimized_2412.png)

**Main result:** at a Reynolds number of 1 million, XFOIL predicts 4% to 11% less drag than the NACA 2412 at lift coefficients from 0.2 to 0.8. The new airfoil is not thinner and its pitching moment is not higher. In exchange, its maximum lift is 6% lower and [it is worse in some other conditions](#comparison-in-other-conditions).

## What it does

- Generates NACA 4-digit airfoils from their published equations.
- Fits any airfoil with PARSEC, a method that uses parameters such as nose radius, thickness and trailing-edge angle.
- Rebuilds an airfoil from those parameters, which is what an optimizer needs in order to try new shapes.
- Detects impossible shapes, where the two surfaces cross.
- Runs XFOIL and returns lift, drag, moment and transition for each angle of attack.
- Searches for the shape with the least drag at one or more fixed lifts, without losing thickness and with an optional limit on the pitching moment.
- Marks the angles where XFOIL finds no solution, and stops XFOIL if it hangs.

## Quick start

You need Python 3.10 or later.

```
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev,plot]"
```

On Linux or macOS, activate the environment with `source .venv/bin/activate`.

```python
from dataclasses import replace

from airfoil_optimizer import fit_parsec, naca4

fit = fit_parsec(naca4("2412"))
print(fit.rms_error)

# Raise the upper surface by 10% and save the new shape for XFOIL.
thicker = replace(fit.parameters, z_upper=1.1 * fit.parameters.z_upper)
thicker.to_airfoil("Modified 2412").save_dat("modified.dat")
```

To plot this fit, run `python examples/fit_naca.py 2412`.

![NACA 2412 and its PARSEC fit](docs/parsec_fit_2412.png)

## Run XFOIL

XFOIL is a separate program and is not included. Download it from the [official site](https://web.mit.edu/drela/Public/web/xfoil/) and set `XFOIL_PATH` to its location, or add it to the system `PATH`. In PowerShell:

```
$env:XFOIL_PATH = "C:\path\to\xfoil.exe"
```

```python
from airfoil_optimizer import naca4, run_xfoil

polar = run_xfoil(naca4("2412"), alphas=[0, 4, 8, 12], reynolds=1e6)
print(polar.cl / polar.cd)
print(polar.converged)
```

XFOIL reports success even when it fails, so the package reads the results table instead:

| Problem | Result |
|---|---|
| An angle does not converge | It is tried again in steps of 0.5°, up to 20°. If it still fails, its values are `NaN`. |
| XFOIL hangs | It is stopped after a time limit. Finished angles are kept and `timed_out` is `True`. |
| XFOIL gives zero or negative drag | The angle counts as failed. |
| The surfaces cross | `ValueError`, without starting XFOIL. |
| XFOIL is missing or cannot load the shape | `XfoilError`. |

In a test with 48 sweeps of four airfoils, the second try recovered 24 of the 44 angles that had failed.

## Optimize an airfoil

```python
from airfoil_optimizer import naca4, optimize_drag

result = optimize_drag(naca4("2412"), lifts=[0.2, 0.4, 0.6, 0.8], reynolds=1e6, moment_limit=0.054)
print(result.drag, result.best.max_thickness())
result.best.save_dat("optimized.dat")
```

The search uses differential evolution from SciPy to reduce the mean drag at the chosen lifts. It changes 10 of the 12 PARSEC parameters by up to 30%; the position and gap of the trailing edge stay fixed. Shapes that cross or are too thin are rejected before running XFOIL. A shape is also rejected if XFOIL fails at any of the lifts.

## Study: one point or several

`python examples/optimize_2412.py` optimizes the NACA 2412 in two ways and compares the results. Each search tries 3280 shapes, so it takes several minutes.

| | NACA 2412 | One point | Several points |
|---|---|---|---|
| Lifts used in the search | | 0.5 | 0.2, 0.4, 0.6, 0.8 |
| Moment limit | | none | 0.054, the highest of the NACA 2412 at those lifts |
| Maximum thickness | 12.0% | 12.1% | 13.2% |
| Drag change at lift 0.5 | | **-22%** | -7% |
| Drag change from lift 0.2 to 0.8 | | -23% to **+10%** | **-11% to -4%** |
| Highest moment from lift 0.2 to 0.8 | 0.058 | 0.106 | 0.053 |
| Maximum lift coefficient | 1.52 | 1.51 | 1.42 |

The one-point airfoil has more laminar flow: transition on the upper surface moves from 50% to 78% of the chord. However, it is worse at low lift and its pitching moment almost doubles. An aircraft would need more force from the tail, and the drag of that force is not included.

The other airfoil improves the whole range without more moment. Its mean drag is 7% lower, about the same as the one-point airfoil, so what it adds is consistency and a normal moment, not a lower mean.

### The cost of the moment limit

| Moment limit | Mean drag change at the four lifts |
|---|---|
| None | -16% |
| 0.070 | -12% |
| 0.054 | -7% |
| 0.053 | -7% and -8% (two random seeds) |

The stricter limit of 0.053 gave slightly better shapes than 0.054. This shows that the search gets close to the best shape but does not always reach it: differences of about 1% between searches mean nothing.

### Comparison in other conditions

Change from the NACA 2412. Except in the lift rows, it is the mean drag at the four lifts:

| Condition | One point | Several points |
|---|---|---|
| Lift coefficient 0.0 | +18% | -1% |
| Lift coefficient 0.3, not in the search | +4% | -7% |
| Lift coefficient 0.7, not in the search | -19% | -4% |
| Lift coefficient 1.0 | -17% | **+11%** |
| Reynolds number 0.3 million | +16% | **+10%** |
| Reynolds number 0.5 million | -1% | +1% |
| Reynolds number 3 million | -8% | -9% |
| Turbulent air (`n_crit` = 5) | -7% | -7% |
| Very turbulent air (`n_crit` = 3) | -4% | -6% |

- Neither airfoil suits a Reynolds number of 0.3 million.
- In turbulent air, the several-points airfoil still has less drag on average, but 4% more at a lift coefficient of 0.8. The one-point airfoil loses its gain at its own design lift of 0.5.
- Dirt or a rough surface was not tested. It could remove much of the gain, which depends on laminar flow.
- The gaps in the figure are points where XFOIL found no solution. Most disappear with a slightly different number of panels.

## Accuracy

Difference between each NACA airfoil and its PARSEC fit, as a percentage of the chord, using 101 points per surface:

| Airfoil | RMS error | Maximum error |
|---|---|---|
| NACA 0012 | 0.007% | 0.022% |
| NACA 0015 | 0.009% | 0.027% |
| NACA 2412 | 0.021% | 0.158% |
| NACA 4415 | 0.074% | 0.658% |

The largest errors in cambered airfoils are at the nose.

### Effect on the XFOIL results

The table shows how much lift and drag change when the PARSEC fit replaces the original airfoil. It covers angles from -4° to 12° and Reynolds numbers of 1 and 3 million; each cell shows the worse of the two Reynolds numbers.

| Airfoil | Mean change in CL | Maximum change in CL | Mean change in drag | Maximum change in drag |
|---|---|---|---|---|
| NACA 0012 | 0.001 | 0.004 | 0.6% | 2.1% |
| NACA 0015 | 0.002 | 0.004 | 0.5% | 1.2% |
| NACA 2412 | 0.003 | 0.010 | 1.2% | 3.0% |
| NACA 4415 | 0.009 | 0.022 | 2.9% | 5.5% |

Using 240 panels instead of 200 changes the mean drag by about 0.2% or less, so most of this comes from the shape. In the first three airfoils, the nose causes most of the drag change. In the NACA 4415, the rest of the surface matters as much as the nose.

This is why the optimizer returns three shapes: the original airfoil, its PARSEC fit and the result. Without the fit, part of an improvement could just be fit error.

To repeat the measurement, run `python examples/nose_error.py`. It takes about 15 seconds on a 24-thread computer.

### Why 12 parameters instead of 11

Classic PARSEC uses one nose radius for both surfaces. With that rule, the best possible RMS error for the NACA 2412 is 0.085%, and for the NACA 4415 it is 0.22%. Giving each surface its own radius makes the error 3 to 4 times smaller. It also turns the fit into a linear problem, which needs no starting guess.

## Tests

```
pytest
```

The tests compare the NACA 0012 and 2412 with published coordinates, measure slopes and curvatures on the finished curves, and check that a fit recovers known parameters.

The optimizer is tested with simple drag functions whose best shape is known. Simulated XFOIL failures are tested on any computer. The tests that run the real program are skipped if XFOIL is not installed, which is the case in GitHub Actions.

## Limitations

- PARSEC cannot describe points in front of `x = 0`, which some cambered airfoils have. The fit ignores them.
- Each surface needs one clear highest or lowest point.
- XFOIL results are not compared with wind tunnel data here. They are least reliable near and after stall.
- Near stall, a result can depend on the previous angles, because XFOIL starts from the last solution.

## Next steps

1. Add a small web interface.

## Author

José Antonio Parada Marín · [GitHub](https://github.com/Kijoselo)
