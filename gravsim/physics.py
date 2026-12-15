"""N-body gravity physics.

Bodies interact through Newtonian gravity in 2D.  The state lives in numpy
arrays (positions, velocities, masses, ...) so that the pairwise forces can be
computed with vectorised operations.

Time integration uses an adaptive global time step: every step is a fraction
``eta`` of the shortest dynamical time scale among all interacting pairs
(free-fall time and crossing time).  Close encounters are therefore resolved
with small steps while quiet phases move fast.

Bodies with zero mass are test particles: they feel gravity but exert none.
Only bodies with mass act as sources, so the per-step cost is O(N * M) for N
bodies of which M have mass.  Hundreds of test particles around a few massive
bodies (asteroid swarms, galaxy discs) are therefore cheap.

Available integrators:

* ``yoshida4`` - 4th order symplectic (three leapfrog sub-steps), the default
* ``leapfrog`` - 2nd order symplectic kick-drift-kick (velocity Verlet)
* ``euler``    - 1st order explicit Euler; included to show energy drift
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np

INTEGRATORS = {
    "yoshida4": "Yoshida (4th order, symplectic)",
    "leapfrog": "Leapfrog / Verlet (2nd order)",
    "euler": "Euler (1st order, drifts!)",
}

_CBRT2 = 2.0 ** (1.0 / 3.0)
_YOSHIDA_W1 = 1.0 / (2.0 - _CBRT2)
_YOSHIDA_W0 = -_CBRT2 / (2.0 - _CBRT2)


@dataclass
class Body:
    """A point mass plus the metadata needed to display it."""

    name: str
    mass: float
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    radius: float = 0.0     # physical radius (world units), used for collisions
    size: float = 4.0       # minimum on-screen radius in pixels
    color: str = "#ffffff"
    fixed: bool = False     # pinned in place, but still attracts others
    group: int = 0          # bodies only interact with bodies of the same group
    show_label: bool = True  # draw the name next to the body
    id: int = 0             # assigned by NBodySystem


class NBodySystem:
    """A set of gravitating bodies and the integrator that moves them."""

    def __init__(self, G: float = 1.0, softening: float = 0.0):
        self.G = float(G)
        self.softening = float(softening)
        self.integrator = "yoshida4"
        self.eta = 0.03
        self.dt_max = 0.05
        self.merge_collisions = False
        self.time = 0.0
        # ``version`` changes on every edit; ``structure_version`` only when
        # bodies are added/removed/merged or their metadata changes.
        self.version = 0
        self.structure_version = 0
        # (survivor_id, absorbed_id) pairs produced by collisions
        self.events: list[tuple[int, int]] = []

        self._meta: list[Body] = []
        self.pos = np.zeros((0, 2))
        self.vel = np.zeros((0, 2))
        self.mass = np.zeros(0)
        self.radius = np.zeros(0)
        self._fixed = np.zeros(0, dtype=bool)
        self._index: dict[int, int] = {}
        self._next_id = 1
        self._structure_changed()   # builds the per-pair caches

    # ------------------------------------------------------------------
    # body management
    # ------------------------------------------------------------------
    @property
    def n(self) -> int:
        return len(self._meta)

    @property
    def ids(self) -> list[int]:
        return [b.id for b in self._meta]

    @property
    def meta(self) -> list[Body]:
        """Body metadata in array order (positions/velocities are stale)."""
        return self._meta

    def index_of(self, body_id) -> int | None:
        return self._index.get(body_id)

    def add_body(self, body: Body) -> int:
        b = replace(body)
        if b.id <= 0 or b.id in self._index:
            b.id = self._next_id
        self._next_id = max(self._next_id, b.id) + 1
        if b.fixed:
            b.vx = b.vy = 0.0
        self._meta.append(b)
        self.pos = np.vstack([self.pos, [[b.x, b.y]]])
        self.vel = np.vstack([self.vel, [[b.vx, b.vy]]])
        self.mass = np.append(self.mass, max(0.0, float(b.mass)))
        self.radius = np.append(self.radius, max(0.0, float(b.radius)))
        self._fixed = np.append(self._fixed, bool(b.fixed))
        self._structure_changed()
        return b.id

    def remove_body(self, body_id: int) -> None:
        i = self._index.get(body_id)
        if i is None:
            return
        self._delete_indices([i])
        self._structure_changed()

    def clear(self) -> None:
        self._delete_indices(list(range(self.n)))
        self.time = 0.0
        self._structure_changed()

    def set_bodies(self, bodies: list[Body]) -> None:
        """Replace all bodies (ids are kept when possible)."""
        self._delete_indices(list(range(self.n)))
        self._index = {}
        for b in bodies:
            self.add_body(b)
        self._structure_changed()

    def get_body(self, body_id: int) -> Body | None:
        i = self._index.get(body_id)
        if i is None:
            return None
        return self._snapshot_one(i)

    def body_list(self) -> list[Body]:
        """Copies of all bodies with their current position and velocity."""
        return [self._snapshot_one(i) for i in range(self.n)]

    def update_body(self, body_id: int, **changes) -> None:
        """Change any Body field (name, mass, x, y, vx, vy, color, ...)."""
        i = self._index.get(body_id)
        if i is None:
            return
        b = self._meta[i]
        structural = False
        for key, value in changes.items():
            if key == "x":
                self.pos[i, 0] = value
            elif key == "y":
                self.pos[i, 1] = value
            elif key == "vx":
                self.vel[i, 0] = value
            elif key == "vy":
                self.vel[i, 1] = value
            elif key == "mass":
                self.mass[i] = max(0.0, float(value))
                b.mass = float(self.mass[i])
                structural = True
            elif key == "radius":
                self.radius[i] = max(0.0, float(value))
                b.radius = float(self.radius[i])
                structural = True
            elif key == "fixed":
                self._fixed[i] = bool(value)
                b.fixed = bool(value)
                structural = True
            elif key in ("name", "color", "size", "group", "show_label"):
                setattr(b, key, value)
                structural = True
            else:
                raise KeyError(key)
        if self._fixed[i]:
            self.vel[i] = 0.0
        if structural:
            self._structure_changed()
        else:
            self._state_changed()

    def copy(self) -> "NBodySystem":
        other = NBodySystem(self.G, self.softening)
        other.integrator = self.integrator
        other.eta = self.eta
        other.dt_max = self.dt_max
        other.merge_collisions = self.merge_collisions
        other.time = self.time
        other._meta = [replace(b) for b in self._meta]
        other.pos = self.pos.copy()
        other.vel = self.vel.copy()
        other.mass = self.mass.copy()
        other.radius = self.radius.copy()
        other._fixed = self._fixed.copy()
        other._next_id = self._next_id
        other._structure_changed()
        return other

    def set_constants(self, G: float | None = None, softening: float | None = None) -> None:
        if G is not None:
            self.G = float(G)
        if softening is not None:
            self.softening = max(0.0, float(softening))
        self._structure_changed()

    # ------------------------------------------------------------------
    # derived quantities
    # ------------------------------------------------------------------
    def energy(self) -> tuple[float, float]:
        """Return (kinetic, potential) energy."""
        if self.n == 0:
            return 0.0, 0.0
        ke = 0.5 * float(np.sum(self.mass * np.einsum("ij,ij->i", self.vel, self.vel)))
        src = self._src_idx                 # only pairs of massive bodies have energy
        if len(src) < 2:
            return ke, 0.0
        iu = np.triu_indices(len(src), 1)
        a, b = src[iu[0]], src[iu[1]]
        d = self.pos[b] - self.pos[a]
        r = np.sqrt(np.einsum("ij,ij->i", d, d) + self.softening ** 2)
        mm = self.mass[a] * self.mass[b]
        if self._mask is not None:
            mm = mm * self._mask[a, b]
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(mm > 0, mm / r, 0.0)
        return ke, -self.G * float(np.sum(terms))

    def total_energy(self) -> float:
        ke, pe = self.energy()
        return ke + pe

    def momentum(self) -> np.ndarray:
        return (self.mass[:, None] * self.vel).sum(axis=0) if self.n else np.zeros(2)

    def center_of_mass(self) -> tuple[float, float]:
        if self.n == 0:
            return 0.0, 0.0
        m = self.mass.sum()
        if m <= 0:
            c = self.pos.mean(axis=0)
        else:
            c = (self.mass[:, None] * self.pos).sum(axis=0) / m
        return float(c[0]), float(c[1])

    def zero_momentum(self) -> None:
        """Shift the velocities of free bodies so total momentum is zero."""
        free = ~self._fixed
        m_free = self.mass[free].sum()
        if m_free <= 0:
            return
        self.vel[free] -= self.momentum() / m_free
        self._state_changed()

    def recenter(self) -> None:
        """Translate everything so the center of mass sits at the origin."""
        if self.n == 0:
            return
        cx, cy = self.center_of_mass()
        self.pos -= (cx, cy)
        self._state_changed()

    def strongest_attractor(self, x: float, y: float, exclude_id: int | None = None) -> int | None:
        """Index of the body that pulls hardest on a point (x, y)."""
        if self.n == 0:
            return None
        d2 = ((self.pos - (x, y)) ** 2).sum(axis=1) + self.softening ** 2
        with np.errstate(divide="ignore"):
            pull = np.where(d2 > 0, self.mass / d2, 0.0)
        if exclude_id is not None and exclude_id in self._index:
            pull[self._index[exclude_id]] = -1.0
        i = int(np.argmax(pull))
        return i if pull[i] > 0 else None

    def circular_velocity(self, x: float, y: float, mass: float, attractor: int,
                          clockwise: bool = False) -> tuple[float, float]:
        """Velocity for a circular orbit at (x, y) around body ``attractor``."""
        ax, ay = self.pos[attractor]
        rx, ry = x - ax, y - ay
        r = math.hypot(rx, ry)
        if r == 0:
            return float(self.vel[attractor, 0]), float(self.vel[attractor, 1])
        v = math.sqrt(self.G * (self.mass[attractor] + mass) / r)
        tx, ty = (-ry / r, rx / r) if not clockwise else (ry / r, -rx / r)
        return (float(self.vel[attractor, 0] + v * tx), float(self.vel[attractor, 1] + v * ty))

    def orbit_period(self, body_id: int) -> float | None:
        """Two-body period estimate around the strongest attractor, None if unbound."""
        i = self._index.get(body_id)
        if i is None:
            return None
        j = self.strongest_attractor(*self.pos[i], exclude_id=body_id)
        if j is None:
            return None
        r = float(np.hypot(*(self.pos[i] - self.pos[j])))
        v2 = float(((self.vel[i] - self.vel[j]) ** 2).sum())
        mu = self.G * (self.mass[i] + self.mass[j])
        if r <= 0 or mu <= 0:
            return None
        eps = 0.5 * v2 - mu / r
        if eps >= 0:
            return None
        a = -mu / (2 * eps)
        return 2 * math.pi * math.sqrt(a ** 3 / mu)

    # ------------------------------------------------------------------
    # integration
    # ------------------------------------------------------------------
    def suggest_dt(self) -> float:
        """Adaptive step: eta times the shortest pair time scale."""
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if self._acc is None:
                self._refresh_acc()
            return self._suggest_dt()

    def step(self, max_dt: float = math.inf) -> float:
        """Take one adaptive step (never longer than max_dt); return its length."""
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return self._step(max_dt)

    def advance(self, duration: float, deadline: float | None = None,
                max_steps: int = 10_000_000, on_step=None) -> tuple[float, int]:
        """Advance by ``duration`` (or less if ``deadline`` / ``max_steps`` hit).

        Returns (time actually advanced, number of steps).
        """
        if duration <= 0:
            return 0.0, 0
        done = 0.0
        steps = 0
        tol = duration * 1e-12
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            while duration - done > tol:
                done += self._step(duration - done)
                steps += 1
                if on_step is not None:
                    on_step()
                if steps >= max_steps:
                    break
                if deadline is not None and (steps & 3) == 0 and perf_counter() > deadline:
                    break
        return done, steps

    def remove_invalid(self) -> list[int]:
        """Drop bodies whose state became NaN/inf. Returns their ids."""
        bad = ~np.isfinite(self.pos).all(axis=1) | ~np.isfinite(self.vel).all(axis=1)
        if not bad.any():
            return []
        removed = [self._meta[i].id for i in np.flatnonzero(bad)]
        self._delete_indices(list(np.flatnonzero(bad)))
        self._structure_changed()
        return removed

    # ------------------------------------------------------------------
    # internals (callers must have numpy floating point warnings silenced)
    # ------------------------------------------------------------------
    def _step(self, max_dt: float) -> float:
        if self.n == 0:
            h = min(max_dt, self.dt_max)
            self.time += h
            return h
        if self._acc is None:
            self._refresh_acc()
        h = min(self._suggest_dt(), max_dt)
        if self.integrator == "yoshida4":
            self._kdk(_YOSHIDA_W1 * h)
            self._kdk(_YOSHIDA_W0 * h)
            self._kdk(_YOSHIDA_W1 * h)
        elif self.integrator == "euler":
            acc = self._acc
            self.pos += h * self.vel
            self.vel += h * acc
            self._refresh_acc()
        else:
            self._kdk(h)
        self.time += h
        if self.merge_collisions and self._can_collide:
            self._handle_collisions()
        return h

    def _suggest_dt(self) -> float:
        if not self._has_pairs:
            return self.dt_max
        dv = self.vel[self._src][None, :, :] - self.vel[:, None, :]
        v2 = (dv * dv).sum(-1)
        t_cross2 = self._r2 / v2 + self._dt_penalty   # crossing time squared
        t_fall2 = self._inv_gm / self._inv3            # r^3 / (G (m_i + m_j))
        t2 = min(t_cross2.min(), t_fall2.min())
        dt = self.eta * math.sqrt(t2) if t2 >= 0 else 0.0
        dt_min = self.dt_max * 1e-10
        if not dt > dt_min:     # also catches NaN
            return dt_min
        return min(dt, self.dt_max)

    def _kdk(self, h: float) -> None:
        self.vel += (0.5 * h) * self._acc
        self.pos += h * self.vel
        self._refresh_acc()
        self.vel += (0.5 * h) * self._acc

    def _refresh_acc(self) -> None:
        """Accelerations at the current positions, plus pair-distance caches.

        The caches have one row per body and one column per massive body
        (source).  ``_r2`` holds softened squared distances, with inf where a
        body meets itself and for pairs that do not interact; ``_inv3`` is
        ``_r2 ** -1.5``.
        """
        pos = self.pos
        d = pos[self._src][None, :, :] - pos[:, None, :]   # d[i, k] = pos[src k] - pos[i]
        r2 = (d * d).sum(-1)
        r2 += self._r2_offset
        inv3 = r2 ** -1.5
        acc = ((inv3 * self._g_mass)[:, :, None] * d).sum(1)
        if self._any_fixed:
            acc[self._fixed] = 0.0
        self._acc, self._r2, self._inv3 = acc, r2, inv3

    def _handle_collisions(self) -> None:
        if self.n < 2 or self._r2 is None:
            return
        rows, cols = np.nonzero(self._r2 < self._reach2)
        pairs: list[tuple[int, int]] = []
        if rows.size:
            js = self._src_idx[cols]
            # a pair of two sources shows up twice: keep it once
            once = (rows < js) | ~self._is_src[rows]
            a, b = rows[once], js[once]
            pairs = list(zip(np.minimum(a, b).tolist(), np.maximum(a, b).tolist()))
        if self._tr_idx is not None:
            # test particles with a radius can still touch each other
            p = self.pos[self._tr_idx]
            d = p[None, :, :] - p[:, None, :]
            r2 = (d * d).sum(-1) + self._tr_offset
            t = self._tr_idx
            pairs += [(int(t[i]), int(t[j])) for i, j in np.argwhere(r2 < self._tr_reach2)]
        if not pairs:
            return
        used: set[int] = set()
        absorbed: list[int] = []
        for i, j in sorted(pairs):
            if i in used or j in used:
                continue
            used.update((i, j))
            keep, gone = (i, j) if self.mass[i] >= self.mass[j] else (j, i)
            self._merge_into(keep, gone)
            absorbed.append(gone)
            self.events.append((self._meta[keep].id, self._meta[gone].id))
        self._delete_indices(absorbed)
        self._structure_changed()

    def _merge_into(self, k: int, g: int) -> None:
        """Merge body g into body k, conserving mass and momentum."""
        mk, mg = self.mass[k], self.mass[g]
        m = mk + mg
        if self._fixed[k] or self._fixed[g]:
            if not self._fixed[k]:
                self.pos[k] = self.pos[g]
            self.vel[k] = 0.0
            self._fixed[k] = True
            self._meta[k].fixed = True
        elif m > 0:
            self.pos[k] = (mk * self.pos[k] + mg * self.pos[g]) / m
            self.vel[k] = (mk * self.vel[k] + mg * self.vel[g]) / m
        else:
            self.pos[k] = 0.5 * (self.pos[k] + self.pos[g])
            self.vel[k] = 0.5 * (self.vel[k] + self.vel[g])
        self.mass[k] = m
        self.radius[k] = (self.radius[k] ** 3 + self.radius[g] ** 3) ** (1 / 3)
        bk, bg = self._meta[k], self._meta[g]
        bk.mass = float(m)
        bk.radius = float(self.radius[k])
        bk.size = (bk.size ** 3 + bg.size ** 3) ** (1 / 3)

    def _delete_indices(self, idx: list[int]) -> None:
        if not idx:
            return
        keep = np.ones(self.n, dtype=bool)
        keep[idx] = False
        self._meta = [b for b, k in zip(self._meta, keep) if k]
        self.pos = self.pos[keep]
        self.vel = self.vel[keep]
        self.mass = self.mass[keep]
        self.radius = self.radius[keep]
        self._fixed = self._fixed[keep]

    def _structure_changed(self) -> None:
        """Rebuild the per-pair constant matrices used by the hot loop."""
        self._index = {b.id: i for i, b in enumerate(self._meta)}
        n = self.n
        groups = np.array([b.group for b in self._meta], dtype=int)
        interact = np.ones((n, n), dtype=bool)
        np.fill_diagonal(interact, False)
        if n and np.any(groups != groups[0]):
            interact &= groups[:, None] == groups[None, :]
            self._mask = interact.copy()
        else:
            self._mask = None
        # Sources are the bodies with mass.  Pair matrices keep only their
        # columns: a pair of two massless bodies has no force, does not limit
        # the time step and has no potential energy.
        self._is_src = self.mass > 0
        self._src_idx = np.flatnonzero(self._is_src)
        all_src = len(self._src_idx) == n
        self._src = slice(None) if all_src else self._src_idx
        s = self._src
        interact_s = interact[:, s]
        eps2 = self.softening ** 2
        self._r2_offset = np.where(interact_s, eps2, np.inf)
        self._g_mass = self.G * self.mass[s]
        # pairs that limit the time step: interacting, with mass, not both pinned
        gm = self.G * (self.mass[:, None] + self.mass[s][None, :])
        relevant = (interact_s & (gm > 0)
                    & ~(self._fixed[:, None] & self._fixed[s][None, :]))
        with np.errstate(divide="ignore"):
            self._inv_gm = np.where(relevant, 1.0 / np.where(relevant, gm, 1.0), np.inf)
        self._dt_penalty = np.where(relevant, 0.0, np.inf)
        self._has_pairs = bool(relevant.any())
        reach = self.radius[:, None] + self.radius[s][None, :]
        self._reach2 = reach * reach + eps2
        self._can_collide = bool(np.any(self.radius > 0))
        tr = np.flatnonzero(~self._is_src & (self.radius > 0))
        if len(tr) >= 2:
            self._tr_idx = tr
            self._tr_offset = np.where(interact[np.ix_(tr, tr)], eps2, np.inf)
            self._tr_offset[np.tril_indices(len(tr))] = np.inf    # each pair once
            reach = self.radius[tr][:, None] + self.radius[tr][None, :]
            self._tr_reach2 = reach * reach + eps2
        else:
            self._tr_idx = None
        self._any_fixed = bool(self._fixed.any())
        self.structure_version += 1
        self._state_changed()

    def _state_changed(self) -> None:
        self._acc = None
        self._r2 = None
        self._inv3 = None
        self.version += 1

    def _snapshot_one(self, i: int) -> Body:
        return replace(self._meta[i], x=float(self.pos[i, 0]), y=float(self.pos[i, 1]),
                       vx=float(self.vel[i, 0]), vy=float(self.vel[i, 1]),
                       mass=float(self.mass[i]), radius=float(self.radius[i]),
                       fixed=bool(self._fixed[i]))
