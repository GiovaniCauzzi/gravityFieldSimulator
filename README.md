# Gravity Field Simulator

A 2D N-body gravity simulator with an interactive Tkinter GUI. You can place any number of bodies with the mouse, choose their starting position and velocity, and watch them move under Newtonian gravity.

## Running

Requires Python 3.10+ with Tkinter (included in the standard Windows/macOS installers) and numpy.

```
pip install -r requirements.txt
python main.py
```

Run the physics tests with:

```
python -m unittest discover -s tests
```

## Built-in scenarios

| Scenario | What it shows |
|---|---|
| **Solar System** | Sun, 8 planets, Pluto and Halley's comet, starting from their real J2000 orbital elements (flattened to 2D). Units are AU, days and solar masses. |
| **Two Bodies: Binary Orbit** | Two stars (mass ratio 1 : 0.4) on eccentric orbits around their common center of mass. |
| **Three Bodies: Figure-Eight** | The Chenciner–Montgomery periodic solution: three equal masses on one figure-eight curve. |
| **Three Bodies: Pythagorean (chaos)** | Burrau's problem. Masses 3, 4 and 5 start at rest and go through chaotic close encounters. In the end the lightest body is ejected and 4+5 leave as a binary, which matches the published result. |
| **Three Bodies: Butterfly Effect** | Two copies of the Pythagorean problem that don't interact. One body in the hollow copy starts 0.0001 away. The two copies match for a while and then diverge completely. |
| **Three Bodies: Lagrange Triangle** | The equilateral rotating solution. It is exact, but for equal masses it is unstable, so it breaks up. |
| **Sandbox: Single Star** | A single star to build your own system around. Bodies merge when they collide. |

## Mouse and keyboard

| Action | Effect |
|---|---|
| Left-drag on empty space | Create a body at the press point. The drag sets its velocity, and a dashed line previews its future path. |
| Hold **Ctrl** while placing | Give the body a circular orbit around whichever body pulls on it hardest. The drag direction picks clockwise or counter-clockwise. |
| Left-drag a body | Move it. |
| Right-drag a body | Set its velocity. Hold Ctrl to make the orbit circular. |
| Right- or middle-drag on empty space | Pan. |
| Mouse wheel | Zoom around the cursor. |
| Space / F / Del / Esc | Play or pause / fit all bodies in view / delete the selected body / cancel a drag. |

Time is paused while you drag, so the preview and the result match exactly.

The side panel has three tabs:
- **Bodies:** settings for new bodies, the body list, and an editor for the selected body (name, mass, radius, position, velocity, colour, fixed in place). The editor also has *Circular orbit*, *Follow* and *Delete* buttons.
- **View:** toggles for trails, velocity vectors, names, the grid and the center-of-mass marker; trail length; velocity arrow scale; camera follow mode.
- **Physics:** integrator, accuracy, G, softening, merge on collision, zero momentum, energy and momentum diagnostics, and save/open of the state as JSON.

**Reset** returns to the state at t = 0. Changes you make before pressing Play become part of that starting state.

## Physics

* Direct-summation Newtonian gravity, with pairwise forces vectorised in numpy. Optional Plummer softening ε.
* **Adaptive global time step:** each step is η × the shortest time scale among all interacting pairs (the free-fall time √(r³/G(m₁+m₂)) and the crossing time r/|Δv|). Close encounters are resolved in fine detail, and quiet stretches go fast.
* **Integrators:**
  * Yoshida 4th order symplectic (the default)
  * Leapfrog / velocity Verlet (2nd order)
  * explicit Euler, included so you can watch energy drift
* **Collisions (optional):** bodies whose radii overlap merge, keeping total mass and momentum.
* **Fixed bodies** attract others but never move.
* The HUD shows the relative energy drift as a measure of accuracy.

## Project layout

```
main.py               entry point
gravsim/physics.py    N-body system, integrators, collisions, energy
gravsim/scenarios.py  built-in scenarios, Kepler-orbit helpers, JSON format
gravsim/app.py        Tkinter GUI
tests/test_physics.py physics checks
```
