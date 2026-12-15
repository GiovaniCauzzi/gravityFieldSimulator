# Gravity Field Simulator

A 2D N-body gravity simulator with an interactive Tkinter GUI. You can place any number of bodies with the mouse, choose their starting position and velocity, and watch them move under Newtonian gravity.

![Gravity assist: the probe passing behind the planet speeds up, the one passing in front slows down](docs/images/slingshot.gif)

*How a slingshot works. Top: as seen from the Sun, the probe that passes behind the planet leaves faster and the one that passes in front leaves slower. Bottom (hollow): the same flyby seen from the planet, where both probes keep their speed and are only turned.*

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
| **Gravity Assist: How a Slingshot Works** | A planet sweeps past two identical probes. The one passing behind it leaves faster (speed 1.4 → 1.9); the one passing in front leaves slower (1.4 → 0.4). A hollow copy below shows the same flyby from the planet's point of view: there both probes keep their speed and are only turned. |
| **Gravity Assist: Jupiter Flyby** | Two probes leave Earth aimed 0.1° apart and pass 600,000 km behind and in front of Jupiter (real mass). One gains enough speed to leave the Solar System, like Voyager; the other falls to 0.1 AU from the Sun. A hollow probe follows the orbit they would have kept without Jupiter. |
| **Hohmann Transfer: Earth to Mars** | The minimum-energy transfer: a 3 km/s burn puts a probe on an ellipse that touches Mars's orbit about 250 days later, launched when Mars is 44° ahead of Earth. |
| **Newton's Cannonball: Orbit Shapes** | Six shots fired horizontally from the same point at increasing speed: one falls back onto the planet, then two ellipses, a circle, a parabola (escape speed) and a hyperbola. |
| **Orbital Rendezvous: Slow Down to Catch Up** | Three chasers trail a space station. Speeding up makes a chaser fall further behind; braking by 3% drops it into a faster, lower orbit that meets the station after one lap. |
| **Lagrange Points: Trojan Asteroids** | The Sun, Jupiter and its five Lagrange points. Swarms of asteroids at L4 and L5 stay with Jupiter for centuries; bodies at L1 and L2 leave within a few orbits and L3 slowly drifts away. |
| **Two Bodies: Binary Orbit** | Two stars (mass ratio 1 : 0.4) on eccentric orbits around their common center of mass. |
| **Circumbinary Planets: Kepler-16** | A real planet that orbits two stars. Kepler-16b sits just outside the zone where the binary makes orbits unstable; a hypothetical planet inside that zone is soon ejected or swallowed by a star. |
| **Three Bodies: Figure-Eight** | The Chenciner–Montgomery periodic solution: three equal masses on one figure-eight curve. |
| **Three Bodies: Pythagorean (chaos)** | Burrau's problem. Masses 3, 4 and 5 start at rest and go through chaotic close encounters. In the end the lightest body is ejected and 4+5 leave as a binary, which matches the published result. |
| **Three Bodies: Butterfly Effect** | Two copies of the Pythagorean problem that don't interact. One body in the hollow copy starts 0.0001 away. The two copies match for a while and then diverge completely. |
| **Three Bodies: Lagrange Triangle** | The equilateral rotating solution. It is exact, but for equal masses it is unstable, so it breaks up. |
| **Galaxy Collision: Tidal Tails** | Two disc galaxies (a heavy core plus about 240 stars each) swing past each other, after Toomre & Toomre (1972). The one that spins with the encounter throws out a long tidal tail and a bridge of stars; the one that spins against it barely changes. |
| **Sandbox: Single Star** | A single star to build your own system around. Bodies merge when they collide. |

| | |
|---|---|
| ![Jupiter flyby](docs/images/jupiter-flyby.gif)<br>**Gravity Assist: Jupiter Flyby.** Probes aimed 0.1° apart: one escapes the Solar System, the other falls towards the Sun. | ![Hohmann transfer](docs/images/hohmann.gif)<br>**Hohmann Transfer.** The probe reaches Mars's orbit just as Mars arrives. |
| ![Newton's cannonball](docs/images/cannonball.gif)<br>**Newton's Cannonball.** One launch point, six speeds: crash, ellipses, circle, parabola, hyperbola. | ![Orbital rendezvous](docs/images/rendezvous.gif)<br>**Orbital Rendezvous.** The chaser that brakes is the one that catches the station. |
| ![Lagrange points](docs/images/lagrange.gif)<br>**Lagrange Points.** Trojan swarms ride 60° ahead of and behind Jupiter for 40 years; L1–L3 drift away. | ![Kepler-16](docs/images/kepler16.gif)<br>**Kepler-16.** The real planet keeps its orbit around both stars; the one that is too close is thrown around. |
| ![Galaxy collision](docs/images/galaxies.gif)<br>**Galaxy Collision.** The galaxy spinning with the encounter loses a tidal tail; the other barely changes. | |

## Mouse and keyboard

![The simulator window with the Solar System scenario and the side panel](docs/images/app.png)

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

Click a body to see its name and current speed in the top-left corner. Scenarios in AU and days show the speed in km/s.

The side panel has three tabs:
- **Bodies:** settings for new bodies, the body list, and an editor for the selected body (name, mass, radius, position, velocity, colour, fixed in place). The editor also has *Circular orbit*, *Follow* and *Delete* buttons.
- **View:** toggles for trails, velocity vectors, names, the grid and the center-of-mass marker; trail length; velocity arrow scale; camera follow mode.
- **Physics:** integrator, accuracy, G, softening, merge on collision, zero momentum, energy and momentum diagnostics, and save/open of the state as JSON.

**Reset** returns to the state at t = 0. Changes you make before pressing Play become part of that starting state.

## Physics

* Direct-summation Newtonian gravity, with pairwise forces vectorised in numpy. Optional Plummer softening ε.
* **Test particles:** bodies with zero mass feel gravity but exert none, so they cost almost nothing. The probes, asteroid swarms and galaxy stars in the scenarios are test particles; hundreds of them run in real time.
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
tests/test_physics.py   physics checks
tests/test_scenarios.py checks that each scenario does what its description says
docs/images/          screenshots and animations used in this README
```
