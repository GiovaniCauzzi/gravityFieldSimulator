"""Built-in scenarios and (de)serialisation of scenario files."""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field, fields, replace

from .physics import Body

# Gaussian gravitational constant: G in AU^3 / (solar mass * day^2)
GAUSS_K = 0.01720209895
G_SOLAR = GAUSS_K ** 2


@dataclass
class Scenario:
    name: str
    description: str
    bodies: list[Body] = field(default_factory=list)
    G: float = 1.0
    softening: float = 0.0
    integrator: str = "yoshida4"
    eta: float = 0.03               # accuracy: step = eta * shortest pair time scale
    dt_max: float = 0.05
    merge: bool = False             # merge bodies on collision
    speed: float = 1.0              # simulation time per real second
    view_center: tuple[float, float] = (0.0, 0.0)
    view_extent: float = 5.0        # half-height of the initial view (world units)
    arrow_time: float = 1.0         # velocity arrow length = speed * arrow_time
    trail_length: int = 1000        # trail points per body
    show_vectors: bool = True
    show_com: bool = False
    follow: str = "none"            # "none", "com" or "selected"
    time_display: str = "plain"     # "plain" or "days"
    length_unit: str = ""
    mass_unit: str = ""
    time_unit: str = ""
    new_mass: float = 0.001         # defaults for bodies placed with the mouse
    new_radius: float = 0.02
    preview_time: float = 20.0      # how far ahead the placement preview looks
    show_trails: bool = True
    select: str = ""                # name of the body to select on load

    @property
    def velocity_unit(self) -> str:
        if self.length_unit and self.time_unit:
            return f"{self.length_unit}/{self.time_unit}"
        return ""


# ----------------------------------------------------------------------
# orbital mechanics helpers
# ----------------------------------------------------------------------
def solve_kepler(mean_anomaly: float, e: float) -> float:
    """Eccentric anomaly E from mean anomaly M (Newton iteration)."""
    m = (mean_anomaly + math.pi) % (2 * math.pi) - math.pi
    ecc = m if e < 0.8 else math.copysign(math.pi, m)
    for _ in range(100):
        f = ecc - e * math.sin(ecc) - m
        ecc -= f / (1 - e * math.cos(ecc))
        if abs(f) < 1e-15:
            break
    return ecc


def kepler_state(a: float, e: float, mean_anomaly: float, varpi: float, mu: float,
                 retrograde: bool = False) -> tuple[float, float, float, float]:
    """Position and velocity of an elliptic orbit around a central mass.

    ``varpi`` is the longitude of the pericentre (radians); ``mu`` = G*(M+m).
    """
    ecc = solve_kepler(mean_anomaly, e)
    cos_e, sin_e = math.cos(ecc), math.sin(ecc)
    b = math.sqrt(1 - e * e)
    n = math.sqrt(mu / a ** 3)
    denom = 1 - e * cos_e
    x, y = a * (cos_e - e), a * b * sin_e
    vx, vy = -a * n * sin_e / denom, a * n * b * cos_e / denom
    if retrograde:
        y, vy = -y, -vy
    c, s = math.cos(varpi), math.sin(varpi)
    return (c * x - s * y, s * x + c * y, c * vx - s * vy, s * vx + c * vy)


def circular_state(r: float, angle: float, mu: float,
                   clockwise: bool = False) -> tuple[float, float, float, float]:
    """Position and velocity on a circular orbit of radius r, at polar angle ``angle``."""
    v = math.sqrt(mu / r) * (-1.0 if clockwise else 1.0)
    c, s = math.cos(angle), math.sin(angle)
    return r * c, r * s, -v * s, v * c


def to_barycentric(bodies: list[Body]) -> None:
    """Move bodies so the center of mass is at rest at the origin."""
    m = sum(b.mass for b in bodies)
    if m <= 0:
        return
    cx = sum(b.mass * b.x for b in bodies) / m
    cy = sum(b.mass * b.y for b in bodies) / m
    cvx = sum(b.mass * b.vx for b in bodies) / m
    cvy = sum(b.mass * b.vy for b in bodies) / m
    for b in bodies:
        b.x -= cx
        b.y -= cy
        b.vx -= cvx
        b.vy -= cvy


# ----------------------------------------------------------------------
# scenarios
# ----------------------------------------------------------------------
# name, a [AU], e, mean longitude L [deg], longitude of perihelion [deg],
# mass [solar masses], colour, on-screen size [px], radius [AU]
# Elements: JPL "Approximate Positions of the Planets", epoch J2000.
_PLANETS = [
    ("Mercury", 0.38709927, 0.20563593, 252.25032350, 77.45779628, 1.6601e-7, "#a9a39b", 2.6, 1.63e-5),
    ("Venus", 0.72333566, 0.00677672, 181.97909950, 131.60246718, 2.4478e-6, "#e8c27c", 3.4, 4.05e-5),
    ("Earth", 1.00000261, 0.01671123, 100.46457166, 102.93768193, 3.0035e-6, "#4f9dff", 3.6, 4.26e-5),
    ("Mars", 1.52371034, 0.09339410, -4.55343205, -23.94362959, 3.2272e-7, "#e2643a", 3.0, 2.27e-5),
    ("Jupiter", 5.20288700, 0.04838624, 34.39644051, 14.72847983, 9.5479e-4, "#d9a066", 6.5, 4.67e-4),
    ("Saturn", 9.53667594, 0.05386179, 49.95424423, 92.59887831, 2.8589e-4, "#e8d08f", 6.0, 3.89e-4),
    ("Uranus", 19.18916464, 0.04725744, 313.23810451, 170.95427630, 4.3662e-5, "#94e4ea", 4.8, 1.70e-4),
    ("Neptune", 30.06992276, 0.00859048, -55.12002969, 44.96476227, 5.1514e-5, "#5a7dff", 4.8, 1.65e-4),
    ("Pluto", 39.48211675, 0.24882730, 238.92903833, 224.06891629, 6.55e-9, "#c9b39b", 2.4, 7.9e-6),
]


def solar_system() -> Scenario:
    bodies = [Body("Sun", 1.0, 0.0, 0.0, radius=0.00465, size=10, color="#ffcc33")]
    for name, a, e, lon, varpi, m, color, size, radius in _PLANETS:
        x, y, vx, vy = kepler_state(a, e, math.radians(lon - varpi), math.radians(varpi),
                                    G_SOLAR * (1.0 + m))
        bodies.append(Body(name, m, x, y, vx, vy, radius=radius, size=size, color=color))
    # Halley's comet: retrograde, very eccentric; placed ~2.5 years before perihelion
    period = 2 * math.pi * math.sqrt(17.834 ** 3 / G_SOLAR)
    x, y, vx, vy = kepler_state(17.834, 0.96714, -2 * math.pi * 2.5 * 365.25 / period,
                                math.radians(170.0), G_SOLAR, retrograde=True)
    bodies.append(Body("Halley's Comet", 1.1e-16, x, y, vx, vy, radius=3.7e-8, size=2.2,
                       color="#bff4ff"))
    to_barycentric(bodies)
    return Scenario(
        name="Solar System",
        description=(
            "The Sun, eight planets, Pluto and Halley's comet, starting from their "
            "real J2000 positions (flattened to 2D). Scroll out to see the outer "
            "planets; Halley's comet orbits backwards (retrograde)."
        ),
        bodies=bodies,
        G=G_SOLAR,
        eta=0.06,
        dt_max=5.0,
        speed=120.0,               # days per second
        view_extent=6.0,
        arrow_time=40.0,
        trail_length=900,
        show_vectors=False,
        time_display="days",
        length_unit="AU", mass_unit="M☉", time_unit="day",
        new_mass=3.0e-6,
        new_radius=4.3e-5,
        preview_time=365.25 * 12,
    )


def two_body_relative(m1: float, m2: float, a: float, e: float, G: float = 1.0):
    """Two bodies on a Keplerian orbit, started at apocentre, barycentric frame."""
    M = m1 + m2
    r = a * (1 + e)
    v = math.sqrt(G * M * (1 - e) / (a * (1 + e)))
    return ((-m2 / M * r, 0.0, 0.0, -m2 / M * v), (m1 / M * r, 0.0, 0.0, m1 / M * v))


def two_body() -> Scenario:
    (x1, y1, vx1, vy1), (x2, y2, vx2, vy2) = two_body_relative(1.0, 0.4, 1.0, 0.5)
    bodies = [
        Body("Star A", 1.0, x1, y1, vx1, vy1, radius=0.06, size=9, color="#ffc861"),
        Body("Star B", 0.4, x2, y2, vx2, vy2, radius=0.045, size=7, color="#6fb7ff"),
    ]
    return Scenario(
        name="Two Bodies - Binary Orbit",
        description=(
            "Two stars (mass ratio 1 : 0.4) on eccentric orbits (e = 0.5) around their "
            "common center of mass (+). The heavier star swings on a smaller ellipse; "
            "both move fastest when they are closest."
        ),
        bodies=bodies,
        speed=1.2,
        view_extent=1.3,
        arrow_time=0.5,
        trail_length=900,
        show_com=True,
        new_mass=0.01,
        new_radius=0.02,
        preview_time=12.0,
    )


def figure_eight() -> Scenario:
    # Chenciner & Montgomery (2000) choreography, G = m = 1
    x, y = 0.97000436, -0.24308753
    vx, vy = 0.93240737, 0.86473146
    bodies = [
        Body("A", 1.0, x, y, vx / 2, vy / 2, radius=0.03, size=7, color="#ff6b6b"),
        Body("B", 1.0, -x, -y, vx / 2, vy / 2, radius=0.03, size=7, color="#4ecdc4"),
        Body("C", 1.0, 0.0, 0.0, -vx, -vy, radius=0.03, size=7, color="#ffe66d"),
    ]
    return Scenario(
        name="Three Bodies - Figure-Eight",
        description=(
            "A rare periodic solution of the three-body problem (Chenciner & "
            "Montgomery, 2000): three equal masses chase each other along one "
            "figure-eight curve. Nudge a body (right-drag) to watch the dance fall apart."
        ),
        bodies=bodies,
        speed=1.0,
        view_extent=0.9,
        arrow_time=0.3,
        trail_length=1500,
        new_mass=0.01,
        new_radius=0.02,
        preview_time=8.0,
    )


def pythagorean() -> Scenario:
    # Burrau's problem: masses 3, 4, 5 at rest on a 3-4-5 right triangle
    bodies = [
        Body("3", 3.0, 1.0, 3.0, radius=0.0, size=6, color="#ff6b6b"),
        Body("4", 4.0, -2.0, -1.0, radius=0.0, size=7, color="#4ecdc4"),
        Body("5", 5.0, 1.0, -1.0, radius=0.0, size=8, color="#ffe66d"),
    ]
    return Scenario(
        name="Three Bodies - Pythagorean (chaos)",
        description=(
            "Burrau's problem: masses 3, 4 and 5 start at rest on the corners of a "
            "3-4-5 triangle. They fall together, go through a long series of chaotic "
            "close encounters and finally fling apart: a tight binary flies off one way, "
            "the lightest body the other."
        ),
        bodies=bodies,
        eta=0.005,
        dt_max=0.02,
        speed=3.0,
        view_extent=4.5,
        arrow_time=0.3,
        trail_length=700,
        show_vectors=False,
        show_com=True,
        new_mass=0.1,
        new_radius=0.0,
        preview_time=10.0,
    )


def chaos_twins() -> Scenario:
    # Two copies of the Pythagorean problem that do not feel each other.
    # In the hollow copy one body starts shifted by 0.0001.
    base = pythagorean().bodies
    bodies = []
    for b in base:
        bodies.append(Body(b.name, b.mass, b.x, b.y, size=b.size, color=b.color))
    for b in base:
        dx = 1e-4 if b.name == "3" else 0.0
        bodies.append(Body(b.name + "'", b.mass, b.x + dx, b.y, size=b.size + 2,
                           color=b.color, group=1))
    return Scenario(
        name="Three Bodies - Butterfly Effect",
        description=(
            "Sensitivity to initial conditions. Two copies of the Pythagorean problem "
            "run side by side without feeling each other; in the hollow copy one body "
            "starts just 0.0001 away. The copies agree for a while, then go "
            "completely different ways."
        ),
        bodies=bodies,
        eta=0.005,
        dt_max=0.02,
        speed=3.0,
        view_extent=4.5,
        arrow_time=0.3,
        trail_length=500,
        show_vectors=False,
        new_mass=0.1,
        new_radius=0.0,
        preview_time=10.0,
    )


def lagrange_triangle() -> Scenario:
    # Equilateral (Lagrange) solution: three equal masses rotating rigidly.
    # It is an exact solution but unstable for equal masses.
    r = 1.0
    v = math.sqrt(1.0 / (math.sqrt(3.0) * r))  # G = m = 1
    bodies = []
    colors = ["#ff6b6b", "#4ecdc4", "#ffe66d"]
    for k, name in enumerate("ABC"):
        ang = math.radians(90 + 120 * k)
        x, y = r * math.cos(ang), r * math.sin(ang)
        bodies.append(Body(name, 1.0, x, y, -v * math.sin(ang), v * math.cos(ang),
                           radius=0.04, size=7, color=colors[k]))
    bodies[0].x += 1e-5  # tiny imperfection
    return Scenario(
        name="Three Bodies - Lagrange Triangle",
        description=(
            "Lagrange's equilateral solution: three equal masses on a rotating "
            "triangle. It is an exact solution, but unstable - a 0.00001 nudge grows "
            "until the triangle breaks up into chaos."
        ),
        bodies=bodies,
        eta=0.01,
        speed=2.0,
        view_extent=1.6,
        arrow_time=0.5,
        trail_length=700,
        show_com=True,
        new_mass=0.01,
        new_radius=0.02,
        preview_time=10.0,
    )


def gravity_assist_basics() -> Scenario:
    # A planet (mass 1) moves right at speed 1, G = 1.  In the planet's frame both
    # probes fall straight down at speed v_inf and are turned by 60 degrees.  For a
    # hyperbolic flyby the turn angle delta needs the impact parameter
    # b = GM / (v_inf^2 tan(delta / 2)).
    V, v_inf, M = 1.0, 1.0, 1.0
    b = M / (v_inf ** 2 * math.tan(math.radians(30.0)))
    height = 5.0                                    # probes start this far above the planet
    bodies = []
    # top: seen from the "Sun" (planet moving); bottom, hollow: seen from the planet
    for (px, py), vp, group, tag in (((-height, 5.5), V, 0, ""),
                                     ((0.0, -5.5), 0.0, 1, " (planet view)")):
        planet = "Planet" + (" (own view)" if group else "")
        bodies += [
            Body(planet, M, px, py, vp, 0.0, radius=0.25, size=9, color="#d9a066", group=group),
            Body("Behind" + tag, 0.0, px - b, py + height, vp, -v_inf, size=4,
                 color="#55efc4", group=group),
            Body("In front" + tag, 0.0, px + b, py + height, vp, -v_inf, size=4,
                 color="#ff6b6b", group=group),
        ]
    return Scenario(
        name="Gravity Assist - How a Slingshot Works",
        description=(
            "Top: a planet sweeps to the right. Two identical probes cross its path: "
            "'Behind' passes behind the planet and leaves faster (speed 1.4 -> 1.9), "
            "'In front' passes ahead of it and leaves slower (1.4 -> 0.4). "
            "Bottom (hollow): the same flyby as seen from the planet. There both "
            "probes leave exactly as fast as they came; they are only turned. "
            "Click a probe to see its speed (top left)."
        ),
        bodies=bodies,
        eta=0.02,
        dt_max=0.02,
        speed=1.5,
        view_center=(2.5, 0.5),
        view_extent=11.0,
        arrow_time=1.2,
        trail_length=1500,
        new_mass=0.0,
        new_radius=0.0,
        preview_time=12.0,
        select="Behind",
    )


# Jupiter flyby: probes leave Earth at 0.023 AU/day (39.8 km/s relative to the Sun)
# while Jupiter is 100 degrees ahead.  The launch angles (degrees outwards from
# Earth's direction of motion) were tuned so that the probes pass Jupiter at
# 0.004 AU (600,000 km, about 8 Jupiter radii) behind and in front of it.
_FLYBY_SPEED = 0.023
_FLYBY_JUPITER_ANGLE = 100.0
_FLYBY_AIM_BEHIND = 0.18616
_FLYBY_AIM_FRONT = 0.08509
_JUPITER_A = 5.2026
_JUPITER_M = 9.5479e-4
_EARTH_M = 3.0035e-6
_MARS_A = 1.52368
_MARS_M = 3.2272e-7


def jupiter_flyby(aim_behind: float = _FLYBY_AIM_BEHIND,
                  aim_front: float = _FLYBY_AIM_FRONT) -> Scenario:
    bodies = [Body("Sun", 1.0, 0.0, 0.0, radius=0.00465, size=10, color="#ffcc33")]
    x, y, vx, vy = circular_state(1.0, 0.0, G_SOLAR * (1 + _EARTH_M))
    bodies.append(Body("Earth", _EARTH_M, x, y, vx, vy, radius=4.26e-5, size=3.6,
                       color="#4f9dff"))
    x, y, vx, vy = circular_state(_JUPITER_A, math.radians(_FLYBY_JUPITER_ANGLE),
                                  G_SOLAR * (1 + _JUPITER_M))
    bodies.append(Body("Jupiter", _JUPITER_M, x, y, vx, vy, radius=4.67e-4, size=6.5,
                       color="#d9a066"))
    # both probes start 0.01 AU ahead of Earth (outside its sphere of influence)
    for name, aim, color in (("Behind Jupiter", aim_behind, "#55efc4"),
                             ("In front of Jupiter", aim_front, "#ff6b6b")):
        g = math.radians(aim)
        bodies.append(Body(name, 0.0, 1.0, 0.01, _FLYBY_SPEED * math.sin(g),
                           _FLYBY_SPEED * math.cos(g), size=3, color=color))
    to_barycentric(bodies)
    # Hollow copies that do not feel Jupiter (or Earth): the path without the flyby
    sun, probe = bodies[0], bodies[3]
    bodies.append(replace(sun, name="Sun (no Jupiter)", group=1, show_label=False))
    bodies.append(replace(probe, name="Without Jupiter", color="#a9b3c4",
                                      group=1))
    return Scenario(
        name="Gravity Assist - Jupiter Flyby",
        description=(
            "Two probes leave Earth together, aimed just 0.1 degree apart. 1.5 years "
            "later they pass 600,000 km from Jupiter. The one passing behind Jupiter "
            "gains enough speed to leave the Solar System, like Voyager. The one "
            "passing in front is slowed and falls to 0.1 AU from the Sun. The hollow "
            "probe shows the orbit they were on. Zoom in on Jupiter to see the flyby."
        ),
        bodies=bodies,
        G=G_SOLAR,
        eta=0.06,
        dt_max=5.0,
        speed=60.0,
        view_center=(-1.6, 0.0),
        view_extent=5.9,
        arrow_time=40.0,
        trail_length=1500,
        show_vectors=False,
        time_display="days",
        length_unit="AU", mass_unit="M☉", time_unit="day",
        new_mass=0.0,
        new_radius=0.0,
        preview_time=365.25 * 6,
        select="Behind Jupiter",
    )


# Hohmann transfer: Mars must lead Earth by about 44 degrees at launch.  The probe
# starts 0.01 AU ahead of Earth; its speed relative to Earth (AU/day) was tuned so
# that the aphelion lies on Mars's orbit despite Earth's pull, and Mars's angle so
# that the probe meets Mars there.
_HOHMANN_MARS_ANGLE = 43.5
_HOHMANN_LAUNCH = 0.0017458        # 3.02 km/s


def hohmann_transfer(mars_angle: float = _HOHMANN_MARS_ANGLE,
                     launch: float = _HOHMANN_LAUNCH) -> Scenario:
    mu = G_SOLAR
    bodies = [Body("Sun", 1.0, 0.0, 0.0, radius=0.00465, size=10, color="#ffcc33")]
    v_earth = math.sqrt(mu * (1 + _EARTH_M))
    bodies.append(Body("Earth", _EARTH_M, 1.0, 0.0, 0.0, v_earth, radius=4.26e-5, size=3.6,
                       color="#4f9dff"))
    x, y, vx, vy = circular_state(_MARS_A, math.radians(mars_angle), mu * (1 + _MARS_M))
    bodies.append(Body("Mars", _MARS_M, x, y, vx, vy, radius=2.27e-5, size=3.2,
                       color="#e2643a"))
    bodies.append(Body("Probe", 0.0, 1.0, 0.01, 0.0, v_earth + launch, size=3,
                       color="#55efc4"))
    to_barycentric(bodies)
    return Scenario(
        name="Hohmann Transfer - Earth to Mars",
        description=(
            "The cheapest way to Mars: one 3 km/s engine burn puts the probe on an "
            "ellipse that just touches Earth's orbit and Mars's orbit. The trip takes "
            "about 250 days, so the launch has to wait until Mars is 44 degrees ahead "
            "of Earth; such windows open only every 26 months. The probe passes "
            "48,000 km from Mars (zoom in to see)."
        ),
        bodies=bodies,
        G=G_SOLAR,
        eta=0.04,
        dt_max=1.0,
        speed=30.0,
        view_center=(0.0, 0.0),
        view_extent=1.8,
        arrow_time=12.0,
        trail_length=1500,
        show_vectors=False,
        time_display="days",
        length_unit="AU", mass_unit="M☉", time_unit="day",
        new_mass=0.0,
        new_radius=0.0,
        preview_time=365.25 * 2,
        select="Probe",
    )


def newtons_cannonball() -> Scenario:
    # Newton's thought experiment: a cannon on a very high mountain fires
    # horizontally.  Speeds are in units of the circular orbit speed (G = M = r = 1).
    bodies = [Body("Planet", 1.0, 0.0, 0.0, radius=0.5, size=12, color="#4f9dff")]
    shots = [
        (0.55, "Too slow: falls back", "#e17055"),
        (0.85, "Ellipse (v = 0.85)", "#ffd28a"),
        (1.0, "Circle (v = 1)", "#55efc4"),
        (1.2, "Ellipse (v = 1.2)", "#74b9ff"),
        (math.sqrt(2.0), "Parabola: escapes (v = 1.41)", "#a29bfe"),
        (1.7, "Hyperbola (v = 1.7)", "#fd79a8"),
    ]
    for v, name, color in shots:
        bodies.append(Body(name, 0.0, 0.0, 1.0, v, 0.0, size=3.5, color=color))
    return Scenario(
        name="Newton's Cannonball - Orbit Shapes",
        description=(
            "Newton's thought experiment: a cannon on a very high mountain fires "
            "horizontally, each shot faster than the last. Too slow and the ball "
            "falls back; at exactly the right speed it circles the planet forever; "
            "faster gives ever longer ellipses; at 1.41 times the circular speed "
            "(escape speed) it never comes back."
        ),
        bodies=bodies,
        merge=True,
        eta=0.02,
        dt_max=0.02,
        speed=1.5,
        view_center=(0.0, -0.75),
        view_extent=2.2,
        arrow_time=0.4,
        trail_length=2500,
        new_mass=0.0,
        new_radius=0.0,
        preview_time=10.0,
    )


def orbital_rendezvous() -> Scenario:
    # A station on a circular orbit (G = M = r = 1, period 2 pi) and three chasers
    # 30 degrees behind it.  The phasing orbits have periods of 11/12 and 13/12 of
    # the station's period.
    bodies = [Body("Planet", 1.0, 0.0, 0.0, radius=0.3, size=12, color="#4f9dff")]
    x, y, vx, vy = circular_state(1.0, math.radians(90.0), 1.0)
    bodies.append(Body("Station", 0.0, x, y, vx, vy, size=5, color="#ffe66d"))
    start = math.radians(60.0)
    for name, period, color in (("Chaser: brakes", 11 / 12, "#55efc4"),
                                ("Chaser: speeds up", 13 / 12, "#ff6b6b"),
                                ("Chaser: no burn", 1.0, "#a9b3c4")):
        a = period ** (2.0 / 3.0)                  # Kepler's third law
        v = math.sqrt(2.0 - 1.0 / a)               # vis-viva at r = 1
        bodies.append(Body(name, 0.0, math.cos(start), math.sin(start),
                           -v * math.sin(start), v * math.cos(start), size=3.5, color=color))
    return Scenario(
        name="Orbital Rendezvous - Slow Down to Catch Up",
        description=(
            "Three chasers trail a space station by 30 degrees. Speeding up raises "
            "your orbit, and a higher orbit takes longer, so you fall further "
            "behind. Braking by just 3% drops you into a lower, faster orbit: after "
            "one lap that chaser meets the station. Real spacecraft dock this way."
        ),
        bodies=bodies,
        eta=0.02,
        dt_max=0.02,
        speed=1.0,
        view_center=(0.0, 0.0),
        view_extent=1.35,
        arrow_time=0.25,
        trail_length=1500,
        new_mass=0.0,
        new_radius=0.0,
        preview_time=8.0,
        select="Chaser: brakes",
    )


def _collinear_lagrange(mu: float) -> list[float]:
    """x of L1, L2, L3 in the rotating frame (separation 1, Sun at -mu, planet at 1 - mu)."""
    def force(x):
        r1, r2 = x + mu, x - 1 + mu
        return x - (1 - mu) * r1 / abs(r1) ** 3 - mu * r2 / abs(r2) ** 3

    hill = (mu / 3) ** (1 / 3)
    out = []
    for lo, hi in ((1 - mu - 3 * hill, 1 - mu - 1e-9),    # L1: between Sun and planet
                   (1 - mu + 1e-9, 1 - mu + 3 * hill),    # L2: beyond the planet
                   (-1.5, -mu - 1e-9)):                   # L3: behind the Sun
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if (force(lo) > 0) == (force(mid) > 0):
                lo = mid
            else:
                hi = mid
        out.append(0.5 * (lo + hi))
    return out


def lagrange_points() -> Scenario:
    rng = random.Random(7)
    a, mj = _JUPITER_A, _JUPITER_M
    mu = mj / (1 + mj)
    n = math.sqrt(G_SOLAR * (1 + mj) / a ** 3)     # Jupiter's angular speed

    def corotating(x, y, name, color, size=1.8, label=False):
        # at rest in the frame that turns with Jupiter
        return Body(name, 0.0, x, y, -n * y, n * x, size=size, color=color, show_label=label)

    bodies = [Body("Sun", 1.0, -mu * a, 0.0, 0.0, -n * mu * a, radius=0.00465, size=10,
                   color="#ffcc33"),
              Body("Jupiter", mj, (1 - mu) * a, 0.0, 0.0, n * (1 - mu) * a, radius=4.67e-4,
                   size=6.5, color="#d9a066")]
    # L1-L3 get a small push so that their instability shows up on cue
    # (L3 is only weakly unstable, so it needs a bigger one)
    for name, x, push in zip(("L1", "L2", "L3"), _collinear_lagrange(mu), (1e-5, 1e-5, 0.02)):
        bodies.append(corotating(x * a + push, 0.0, name, "#ff6b6b", size=3.5, label=True))
    sun_x = -mu * a
    for sign, point, color in ((1, "L4", "#74b9ff"), (-1, "L5", "#55efc4")):
        bodies.append(corotating(sun_x + a / 2, sign * a * math.sqrt(3) / 2, point, color,
                                 size=3.5, label=True))
        # swarm on tadpole orbits: within 20 degrees and 0.5% in radius of the point
        for k in range(40):
            ang = math.radians(60 + rng.uniform(-20, 20)) * sign
            r = a * (1 + rng.uniform(-0.005, 0.005))
            bodies.append(corotating(sun_x + r * math.cos(ang), r * math.sin(ang),
                                     f"{point} asteroid {k + 1}", color))
    return Scenario(
        name="Lagrange Points - Trojan Asteroids",
        description=(
            "The Sun and Jupiter (real masses) and the five Lagrange points, where a "
            "small body can keep pace with Jupiter. L4 and L5, 60 degrees ahead of and "
            "behind Jupiter, are stable: the asteroid swarms there sway but stay with "
            "Jupiter, like its real Trojan asteroids. L1 and L2 are unstable: within "
            "a few orbits their bodies fall towards Jupiter or wander off. L3 is only "
            "weakly unstable and drifts away over decades."
        ),
        bodies=bodies,
        G=G_SOLAR,
        eta=0.05,
        dt_max=10.0,
        speed=365.25 * 3,
        view_center=(0.0, 0.0),
        view_extent=6.3,
        arrow_time=200.0,
        trail_length=200,
        show_vectors=False,
        time_display="days",
        length_unit="AU", mass_unit="M☉", time_unit="day",
        new_mass=0.0,
        new_radius=0.0,
        preview_time=365.25 * 24,
    )


def kepler16() -> Scenario:
    # Kepler-16 (Doyle et al. 2011): two stars and a Saturn-mass planet orbiting both.
    m_a, m_b = 0.6897, 0.20255
    (x1, y1, vx1, vy1), (x2, y2, vx2, vy2) = two_body_relative(m_a, m_b, 0.22431, 0.15944,
                                                                G_SOLAR)
    bodies = [
        Body("Kepler-16 A", m_a, x1, y1, vx1, vy1, radius=0.00302, size=8, color="#ffb347"),
        Body("Kepler-16 B", m_b, x2, y2, vx2, vy2, radius=0.00105, size=6, color="#ff6b6b"),
    ]
    mu = G_SOLAR * (m_a + m_b)
    m_p = 3.18e-4
    x, y, vx, vy = kepler_state(0.7048, 0.0069, math.radians(40.0), math.radians(90.0), mu)
    bodies.append(Body("Kepler-16b", m_p, x, y, vx, vy, radius=3.5e-4, size=4.5,
                       color="#74b9ff"))
    x, y, vx, vy = circular_state(0.45, math.radians(140.0), mu)
    bodies.append(Body("Too close", 0.0, x, y, vx, vy, radius=3.5e-4, size=4,
                       color="#55efc4"))
    to_barycentric(bodies)
    return Scenario(
        name="Circumbinary Planets - Kepler-16",
        description=(
            "A planet with two suns: Kepler-16b (real system) circles both stars "
            "every 229 days, just outside the region where the binary's tugging "
            "would make orbits unstable. The hypothetical planet 'Too close' orbits "
            "inside that region; it is soon thrown out of the system or into a star."
        ),
        bodies=bodies,
        G=G_SOLAR,
        merge=True,
        eta=0.03,
        dt_max=0.5,
        speed=40.0,
        view_center=(0.0, 0.0),
        view_extent=0.95,
        arrow_time=3.0,
        trail_length=1200,
        show_vectors=False,
        time_display="days",
        length_unit="AU", mass_unit="M☉", time_unit="day",
        new_mass=3.0e-6,
        new_radius=4.3e-5,
        preview_time=500.0,
    )


def galaxy_collision() -> Scenario:
    # Toomre & Toomre (1972) style encounter: two galaxies, each a point mass with a
    # disc of massless stars, meet on a parabolic orbit with pericentre q.
    G, M, eps, q = 1.0, 1.0, 0.1, 1.6
    mu = 2 * G * M
    f0 = math.radians(-120.0)                   # start well before pericentre
    p = 2 * q                                   # parabola: r = p / (1 + cos f)
    r0 = p / (1 + math.cos(f0))
    k = math.sqrt(mu / p)
    rel = (r0 * math.cos(f0), r0 * math.sin(f0))
    vrel = (-k * math.sin(f0), k * (1 + math.cos(f0)))
    bodies = []
    discs = [((-0.5 * rel[0], -0.5 * rel[1]), (-0.5 * vrel[0], -0.5 * vrel[1]), 1,
              "Galaxy A (spins with the orbit)", "#74b9ff", "#9cc9ff"),
             ((0.5 * rel[0], 0.5 * rel[1]), (0.5 * vrel[0], 0.5 * vrel[1]), -1,
              "Galaxy B (spins against it)", "#ffb38a", "#ffd0b0")]
    rng = random.Random(1)
    for (cx, cy), (cvx, cvy), spin, name, core_color, star_color in discs:
        bodies.append(Body(name, M, cx, cy, cvx, cvy, size=7, color=core_color))
        tag = name.split(" (")[0]
        count = 0
        for ring in range(14):                  # rings of stars on circular orbits
            r = 0.3 + 0.9 * ring / 13
            v = math.sqrt(G * M * r * r / (r * r + eps * eps) ** 1.5)   # softened gravity
            stars = round(23 * r)
            phase = rng.uniform(0, 2 * math.pi)
            for j in range(stars):
                ang = phase + 2 * math.pi * j / stars
                c, s = math.cos(ang), math.sin(ang)
                count += 1
                bodies.append(Body(f"{tag} star {count}", 0.0, cx + r * c, cy + r * s,
                                   cvx - spin * v * s, cvy + spin * v * c, size=1.6,
                                   color=star_color, show_label=False))
    return Scenario(
        name="Galaxy Collision - Tidal Tails",
        description=(
            "Two disc galaxies (a heavy core plus a disc of stars) swing past each "
            "other. Galaxy A spins the same way as the encounter, so the passing "
            "galaxy's tides pull out a long tail and a bridge of stars, as in the "
            "Antennae and Mice galaxies. Galaxy B spins the other way and is barely "
            "disturbed. Zoom out as the tails grow."
        ),
        bodies=bodies,
        softening=eps,
        eta=0.04,
        dt_max=0.02,
        speed=2.0,
        view_center=(0.0, 0.0),
        view_extent=6.0,
        arrow_time=0.3,
        trail_length=60,
        show_vectors=False,
        show_trails=False,
        new_mass=0.0,
        new_radius=0.0,
        preview_time=20.0,
    )


def sandbox() -> Scenario:
    bodies = [Body("Star", 1.0, 0.0, 0.0, radius=0.08, size=10, color="#ffcc33")]
    return Scenario(
        name="Sandbox - Single Star",
        description=(
            "A lone star to build your own system around. Left-drag on empty space to "
            "launch a body (the drag sets its velocity), or hold Ctrl while releasing "
            "for a circular orbit. Bodies merge when they collide."
        ),
        bodies=bodies,
        merge=True,
        speed=1.5,
        view_extent=4.0,
        arrow_time=1.0,
        trail_length=900,
        new_mass=0.001,
        new_radius=0.03,
        preview_time=30.0,
    )


SCENARIOS = [
    solar_system,
    gravity_assist_basics,
    jupiter_flyby,
    hohmann_transfer,
    newtons_cannonball,
    orbital_rendezvous,
    lagrange_points,
    two_body,
    kepler16,
    figure_eight,
    pythagorean,
    chaos_twins,
    lagrange_triangle,
    galaxy_collision,
    sandbox,
]


# ----------------------------------------------------------------------
# file format
# ----------------------------------------------------------------------
def scenario_to_dict(sc: Scenario) -> dict:
    data = asdict(sc)
    data["view_center"] = list(sc.view_center)
    for b in data["bodies"]:
        b.pop("id", None)
    data["format"] = "gravsim-scenario-1"
    return data


def scenario_from_dict(data: dict) -> Scenario:
    known = {f.name for f in fields(Scenario)}
    body_fields = {f.name for f in fields(Body)} - {"id"}
    kwargs = {k: v for k, v in data.items() if k in known and k != "bodies"}
    if "view_center" in kwargs:
        kwargs["view_center"] = tuple(kwargs["view_center"])
    bodies = [Body(**{k: v for k, v in b.items() if k in body_fields})
              for b in data.get("bodies", [])]
    kwargs.setdefault("name", "Loaded scenario")
    kwargs.setdefault("description", "")
    return Scenario(bodies=bodies, **kwargs)
