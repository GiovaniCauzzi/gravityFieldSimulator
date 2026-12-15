"""Checks that the demonstration scenarios do what their descriptions promise.

Run with:  python -m unittest discover -s tests
"""

import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gravsim import scenarios as S  # noqa: E402
from gravsim.physics import NBodySystem  # noqa: E402


def build(sc):
    s = NBodySystem(sc.G, sc.softening)
    s.integrator = sc.integrator
    s.eta = sc.eta
    s.dt_max = sc.dt_max
    s.merge_collisions = sc.merge
    for b in sc.bodies:
        s.add_body(b)
    return s


def bodies(s):
    return {b.name: b for b in s.body_list()}


def speed(b, ref=None):
    vx, vy = b.vx, b.vy
    if ref is not None:
        vx, vy = vx - ref.vx, vy - ref.vy
    return math.hypot(vx, vy)


def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def orbital_energy(b, center, mu):
    """Specific two-body energy of b around center (negative = bound)."""
    return 0.5 * speed(b, center) ** 2 - mu / dist(b, center)


def closest_approach(s, name, other, duration):
    """Run for ``duration`` and return (closest distance, time) between two bodies."""
    names = [b.name for b in s.meta]
    i, j = names.index(name), names.index(other)
    best = (math.inf, 0.0)
    end = s.time + duration
    while s.time < end:
        s.step(end - s.time)
        d = float(np.hypot(*(s.pos[i] - s.pos[j])))
        if d < best[0]:
            best = (d, s.time)
    return best


class TestAllScenarios(unittest.TestCase):
    def test_every_scenario_runs(self):
        names = set()
        for make in S.SCENARIOS:
            sc = make()
            self.assertNotIn(sc.name, names)
            names.add(sc.name)
            if sc.select:
                self.assertIn(sc.select, [b.name for b in sc.bodies], sc.name)
            s = build(sc)
            s.advance(sc.speed * 0.5)          # half a second of playback
            self.assertTrue(np.isfinite(s.pos).all(), sc.name)

    def test_roundtrip_keeps_display_options(self):
        sc = S.galaxy_collision()
        again = S.scenario_from_dict(S.scenario_to_dict(sc))
        self.assertFalse(again.show_trails)
        self.assertFalse(again.bodies[-1].show_label)
        self.assertTrue(again.bodies[0].show_label)
        self.assertEqual(S.jupiter_flyby().select, "Behind Jupiter")


class TestGravityAssist(unittest.TestCase):
    def test_basics_behind_gains_in_front_loses(self):
        s = build(S.gravity_assist_basics())
        start = {n: speed(b) for n, b in bodies(s).items()}
        s.advance(14.0)
        b = bodies(s)
        self.assertAlmostEqual(start["Behind"], math.sqrt(2))
        self.assertGreater(speed(b["Behind"]), 1.85)
        self.assertLess(speed(b["In front"]), 0.45)
        # seen from the planet, both probes keep their speed (just turned)
        self.assertAlmostEqual(speed(b["Behind (planet view)"]),
                               speed(b["In front (planet view)"]), places=9)
        self.assertLess(speed(b["Behind (planet view)"]), 1.0)

    def test_jupiter_flyby(self):
        s = build(S.jupiter_flyby())
        d, t = closest_approach(s, "Behind Jupiter", "Jupiter", 700.0)
        self.assertAlmostEqual(d, 0.004, delta=0.0005)
        self.assertTrue(500 < t < 600, t)
        s = build(S.jupiter_flyby())
        d, _ = closest_approach(s, "In front of Jupiter", "Jupiter", 700.0)
        self.assertAlmostEqual(d, 0.004, delta=0.0005)
        b = bodies(s)
        mu = S.G_SOLAR
        # the probe behind Jupiter now escapes the Sun; the hollow copy is still bound
        self.assertGreater(orbital_energy(b["Behind Jupiter"], b["Sun"], mu), 0)
        self.assertLess(orbital_energy(b["Without Jupiter"], b["Sun (no Jupiter)"], mu), 0)
        # the one in front was slowed down and falls deep towards the Sun
        rmin = min(dist(b["In front of Jupiter"], b["Sun"]), 9.0)
        end = s.time + 900
        i = [x.name for x in s.meta].index("In front of Jupiter")
        while s.time < end:
            s.step(end - s.time)
            rmin = min(rmin, float(np.hypot(*(s.pos[i] - s.pos[0]))))
        self.assertLess(rmin, 0.2)

    def test_hohmann_meets_mars(self):
        s = build(S.hohmann_transfer())
        d, t = closest_approach(s, "Probe", "Mars", 330.0)
        self.assertLess(d, 0.001)            # within 150,000 km
        self.assertTrue(240 < t < 260, t)


class TestOrbitDemos(unittest.TestCase):
    def test_newtons_cannonball(self):
        s = build(S.newtons_cannonball())
        s.advance(20.0)
        b = bodies(s)
        self.assertNotIn("Too slow: falls back", b)          # hit the planet
        planet = b["Planet"]
        self.assertAlmostEqual(dist(b["Circle (v = 1)"], planet), 1.0, places=6)
        self.assertLess(orbital_energy(b["Ellipse (v = 0.85)"], planet, 1.0), 0)
        self.assertLess(orbital_energy(b["Ellipse (v = 1.2)"], planet, 1.0), 0)
        self.assertAlmostEqual(orbital_energy(b["Parabola: escapes (v = 1.41)"], planet, 1.0),
                               0.0, places=6)
        self.assertGreater(orbital_energy(b["Hyperbola (v = 1.7)"], planet, 1.0), 0)

    def test_rendezvous_braking_chaser_docks(self):
        s = build(S.orbital_rendezvous())
        s.advance(2 * math.pi * 11 / 12)
        b = bodies(s)
        self.assertLess(dist(b["Chaser: brakes"], b["Station"]), 1e-3)
        self.assertGreater(dist(b["Chaser: speeds up"], b["Station"]), 0.5)

    def test_lagrange_points(self):
        s = build(S.lagrange_points())
        start = bodies(s)
        s.advance(365.25 * 150)
        b = bodies(s)
        sun, jup = b["Sun"], b["Jupiter"]
        jup_angle = math.atan2(jup.y - sun.y, jup.x - sun.x)

        def lead(x):            # angle ahead of Jupiter, degrees
            a = math.degrees(math.atan2(x.y - sun.y, x.x - sun.x) - jup_angle)
            return (a + 180) % 360 - 180

        self.assertAlmostEqual(lead(b["L4"]), 60.0, delta=1.0)
        self.assertAlmostEqual(lead(b["L5"]), -60.0, delta=1.0)
        for name, x in b.items():
            if name.startswith("L4 asteroid"):
                self.assertTrue(20 < lead(x) < 140, (name, lead(x)))
            elif name.startswith("L5 asteroid"):
                self.assertTrue(-140 < lead(x) < -20, (name, lead(x)))
        # L2 has left; L3 has drifted from the far side of the Sun
        self.assertGreater(abs(dist(b["L2"], sun) - dist(start["L2"], start["Sun"])), 0.3)
        self.assertLess(abs(lead(b["L3"])), 170)

    def test_kepler16(self):
        s = build(S.kepler16())
        rmin, rmax = math.inf, 0.0
        end = 365.25 * 12
        while s.time < end:
            s.step(end - s.time)
            names = [x.name for x in s.meta]
            r = float(np.hypot(*s.pos[names.index("Kepler-16b")]))
            rmin, rmax = min(rmin, r), max(rmax, r)
        self.assertTrue(0.6 < rmin and rmax < 0.8, (rmin, rmax))
        b = bodies(s)
        # the planet that was too close is gone: swallowed by a star or flung away
        if "Too close" in b:
            self.assertGreater(math.hypot(b["Too close"].x, b["Too close"].y), 3.0)

    def test_galaxy_tidal_tails(self):
        s = build(S.galaxy_collision())
        s.advance(14.0)
        b = s.body_list()
        cores = {x.name.split(" (")[0]: x for x in b if x.mass > 0}

        def stripped(tag):
            stars = [x for x in b if x.name.startswith(tag + " star")]
            far = [x for x in stars if dist(x, cores[tag]) > 2.5]
            return len(far) / len(stars)

        self.assertGreater(stripped("Galaxy A"), 0.3)       # prograde: long tails
        self.assertLess(stripped("Galaxy B"), 0.05)         # retrograde: hardly touched


if __name__ == "__main__":
    unittest.main()
