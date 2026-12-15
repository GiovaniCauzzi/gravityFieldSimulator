"""Physics checks.  Run with:  python -m unittest discover -s tests"""

import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gravsim.physics import Body, NBodySystem  # noqa: E402
from gravsim import scenarios as S  # noqa: E402


def build(sc, **overrides):
    s = NBodySystem(sc.G, sc.softening)
    s.integrator = overrides.get("integrator", sc.integrator)
    s.eta = overrides.get("eta", sc.eta)
    s.dt_max = sc.dt_max
    s.merge_collisions = overrides.get("merge", sc.merge)
    for b in sc.bodies:
        s.add_body(b)
    return s


class TestOrbits(unittest.TestCase):
    def test_two_body_returns_after_one_period(self):
        sc = S.two_body()
        s = build(sc)
        p0 = s.pos.copy()
        s.advance(2 * math.pi * math.sqrt(1.0 / 1.4))   # a = 1, M = 1.4
        self.assertLess(np.abs(s.pos - p0).max(), 1e-5)

    def test_figure_eight_is_periodic(self):
        s = build(S.figure_eight())
        p0 = s.pos.copy()
        s.advance(6.32591398)
        self.assertLess(np.abs(s.pos - p0).max(), 1e-4)

    def test_solar_system_conserves_energy(self):
        s = build(S.solar_system())
        e0 = s.total_energy()
        s.advance(365.25 * 20)
        self.assertLess(abs((s.total_energy() - e0) / e0), 1e-6)
        earth = s.get_body(s.ids[3])
        sun = s.get_body(s.ids[0])
        self.assertEqual(earth.name, "Earth")
        r = math.hypot(earth.x - sun.x, earth.y - sun.y)
        self.assertTrue(0.98 < r < 1.02, r)

    def test_solar_system_year(self):
        """Earth comes back to (almost) the same spot after one sidereal year."""
        s = build(S.solar_system())
        i = s.index_of(s.ids[3])
        p0 = s.pos[i] - s.pos[0]
        s.advance(365.256)
        p1 = s.pos[i] - s.pos[0]
        self.assertLess(np.hypot(*(p1 - p0)), 0.01)

    def test_pythagorean_outcome(self):
        """Burrau's problem ends with the lightest body escaping from a 4-5 binary."""
        s = build(S.pythagorean())
        s.advance(80)
        b = {x.name: x for x in s.body_list()}
        # 4 and 5 are gravitationally bound (negative two-body energy)...
        r = math.hypot(b["4"].x - b["5"].x, b["4"].y - b["5"].y)
        v2 = (b["4"].vx - b["5"].vx) ** 2 + (b["4"].vy - b["5"].vy) ** 2
        self.assertLess(0.5 * v2 - 9.0 / r, 0.0)
        # ...while 3 is far away
        self.assertGreater(math.hypot(b["3"].x - b["4"].x, b["3"].y - b["4"].y), 20.0)

    def test_euler_drifts_more_than_yoshida(self):
        errs = {}
        for integ in ("euler", "yoshida4"):
            s = build(S.two_body(), integrator=integ)
            e0 = s.total_energy()
            s.advance(20)
            errs[integ] = abs((s.total_energy() - e0) / e0)
        self.assertGreater(errs["euler"], 100 * errs["yoshida4"])


class TestMechanics(unittest.TestCase):
    def test_momentum_conserved(self):
        s = build(S.pythagorean())
        s.advance(10)
        self.assertLess(np.abs(s.momentum()).max(), 1e-9)

    def test_merge_conserves_mass_and_momentum(self):
        s = NBodySystem()
        s.merge_collisions = True
        s.add_body(Body("a", 2.0, -1.0, 0.0, 1.0, 0.2, radius=0.2))
        s.add_body(Body("b", 1.0, 1.0, 0.0, -1.0, 0.1, radius=0.2))
        p0 = s.momentum().copy()
        s.advance(3.0)
        self.assertEqual(s.n, 1)
        self.assertAlmostEqual(float(s.mass[0]), 3.0)
        np.testing.assert_allclose(s.momentum(), p0, atol=1e-9)
        self.assertEqual(s.events[0], (s.ids[0], 2))

    def test_massless_bodies_feel_gravity_but_exert_none(self):
        s = NBodySystem()
        s.add_body(Body("star", 1.0, 0.0, 0.0))
        for k in range(20):
            s.add_body(Body(f"dust {k}", 0.0, 1.0 + 0.05 * k, 0.0, 0.0, 1.0))
        s.advance(0.5)
        np.testing.assert_array_equal(s.pos[0], (0.0, 0.0))      # nothing pulls the star
        self.assertTrue((s.vel[1:, 0] < 0).all())                 # the star pulls the dust
        _, pe = s.energy()
        self.assertEqual(pe, 0.0)

    def test_massless_bodies_still_merge(self):
        s = NBodySystem()
        s.merge_collisions = True
        s.add_body(Body("anchor", 1.0, 0.0, 5.0))
        s.add_body(Body("a", 0.0, -1.0, 0.0, 1.0, 0.0, radius=0.1))
        s.add_body(Body("b", 0.0, 1.0, 0.0, -1.0, 0.0, radius=0.1))
        s.advance(2.0)
        self.assertEqual(s.n, 2)
        self.assertEqual(s.events, [(2, 3)])

    def test_fixed_body_does_not_move(self):
        s = NBodySystem()
        s.add_body(Body("anchor", 1.0, 0.0, 0.0, fixed=True))
        s.add_body(Body("light", 1.0, 1.0, 0.0, 0.0, 1.0))
        s.advance(5.0)
        self.assertEqual(tuple(s.pos[0]), (0.0, 0.0))

    def test_groups_do_not_interact(self):
        s = build(S.chaos_twins())
        # remove the perturbation: both copies must then evolve identically
        s.update_body(s.ids[3], x=1.0)
        s.advance(20)
        np.testing.assert_allclose(s.pos[:3], s.pos[3:], atol=1e-12)

    def test_circular_velocity(self):
        s = NBodySystem()
        s.add_body(Body("star", 1.0, 0.0, 0.0))
        vx, vy = s.circular_velocity(2.0, 0.0, 0.0, 0)
        self.assertAlmostEqual(vx, 0.0)
        self.assertAlmostEqual(vy, math.sqrt(0.5))
        bid = s.add_body(Body("p", 0.0, 2.0, 0.0, vx, vy))
        s.advance(5.0)
        b = s.get_body(bid)
        self.assertAlmostEqual(math.hypot(b.x, b.y), 2.0, places=6)

    def test_scenario_roundtrip(self):
        sc = S.solar_system()
        again = S.scenario_from_dict(S.scenario_to_dict(sc))
        self.assertEqual(len(again.bodies), len(sc.bodies))
        self.assertEqual(again.bodies[3].name, "Earth")
        self.assertAlmostEqual(again.G, sc.G)


if __name__ == "__main__":
    unittest.main()
