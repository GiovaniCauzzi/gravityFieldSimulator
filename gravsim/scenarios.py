"""Built-in scenarios and (de)serialisation of scenario files."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields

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


SCENARIOS = [solar_system, two_body, figure_eight, pythagorean, chaos_twins,
             lagrange_triangle, sandbox]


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
