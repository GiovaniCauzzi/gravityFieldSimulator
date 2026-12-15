"""Tkinter user interface for the gravity simulator."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import traceback
from time import perf_counter

import tkinter as tk
from tkinter import colorchooser, filedialog, messagebox, ttk

import numpy as np

from .physics import INTEGRATORS, Body, NBodySystem
from .scenarios import SCENARIOS, Scenario, scenario_from_dict, scenario_to_dict

# ----------------------------------------------------------------------
# look
# ----------------------------------------------------------------------
BG = "#080b13"
GRID = "#111827"
AXIS = "#1a2335"
PANEL = "#161b26"
PANEL_2 = "#202736"
PANEL_3 = "#2a3346"
BORDER = "#2c3546"
FG = "#d8dee9"
MUTED = "#8a94a7"
ACCENT = "#4f86e8"
LABEL = "#a9b3c4"
HUD = "#8d99ae"
WARN = "#ffb454"

KM_S_PER_AU_DAY = 149_597_870.7 / 86_400

PALETTE = ["#ff6b6b", "#4ecdc4", "#ffe66d", "#a29bfe", "#55efc4", "#fd79a8",
           "#74b9ff", "#fab1a0", "#81ecec", "#ffd28a", "#b8e994", "#e17055"]
TRAIL_SHADES = (0.10, 0.22, 0.40, 0.65)   # oldest -> newest
GLOW_MIN_SIZE = 2.0     # bodies drawn smaller than this (px) get no glow
GLOW_MAX_PX = 12.0      # the glow around a body is at most this much wider (x 1.2)

HINT = ("Left-drag on empty space: new body (drag sets velocity, hold Ctrl for a circular orbit)"
        "   |   Left-drag a body: move it   |   Right-drag a body: set its velocity\n"
        "Right/middle-drag: pan   |   Mouse wheel: zoom   |   Space: play/pause   |   "
        "F: fit view   |   Del: delete selected   |   Esc: cancel")


def _rgb(color: str) -> tuple[int, int, int]:
    c = color.lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def blend(c1: str, c2: str, t: float) -> str:
    """Mix colour c1 towards c2 by fraction t."""
    a, b = _rgb(c1), _rgb(c2)
    return "#%02x%02x%02x" % tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def nice_step(x: float) -> float:
    """Smallest 1/2/5 x 10^k that is >= x."""
    if x <= 0 or not math.isfinite(x):
        return 1.0
    p = 10 ** math.floor(math.log10(x))
    for m in (1, 2, 5, 10):
        if m * p >= x:
            return m * p
    return 10 * p


def fmt(v: float, digits: int = 4) -> str:
    return f"{v:.{digits}g}"


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
class Trail:
    """Recent positions of one body, stored as a flat list x0, y0, x1, y1, ..."""

    __slots__ = ("pts",)

    def __init__(self):
        self.pts: list[float] = []

    def add(self, x: float, y: float, limit: int) -> None:
        self.pts.append(x)
        self.pts.append(y)
        self._trim(limit)

    def extend(self, flat: list[float], limit: int) -> None:
        self.pts.extend(flat)
        self._trim(limit)

    def _trim(self, limit: int) -> None:
        p = self.pts
        if len(p) > 4 * limit + 64:
            del p[: len(p) - 2 * limit]

    def recent(self, limit: int):
        k = min(len(self.pts) // 2, limit)
        if k <= 0:
            return None
        return np.asarray(self.pts[-2 * k:], dtype=float).reshape(-1, 2)

    def clear(self) -> None:
        self.pts.clear()


class Preview:
    """Predicted path of one body, integrated a little more every frame."""

    MAX_POINTS = 6000
    MAX_STEPS = 300_000

    def __init__(self, system: NBodySystem, body_id: int, horizon: float,
                 spacing: float, color: str):
        self.sys = system
        self.id = body_id
        self.horizon = horizon
        self.spacing2 = spacing * spacing
        self.color = color
        i = system.index_of(body_id)
        x, y = system.pos[i]
        self.points = [float(x), float(y)]
        self.last = (float(x), float(y))
        self.elapsed = 0.0
        self.steps = 0
        self.done = False
        self.crash = None

    def extend(self, budget: float) -> None:
        if self.done:
            return
        sys_ = self.sys
        deadline = perf_counter() + budget
        n = 0
        while self.elapsed < self.horizon * (1 - 1e-9):
            self.elapsed += sys_.step(self.horizon - self.elapsed)
            self.steps += 1
            n += 1
            if sys_.events:
                for keep, gone in sys_.events:
                    if self.crash is None and self.id in (keep, gone):
                        k = sys_.index_of(keep)
                        self.crash = tuple(map(float, sys_.pos[k]))
                    if gone == self.id:
                        self.done = True
                sys_.events.clear()
                if self.done:
                    return
            i = sys_.index_of(self.id)
            if i is None:
                self.done = True
                return
            x, y = float(sys_.pos[i, 0]), float(sys_.pos[i, 1])
            lx, ly = self.last
            if (x - lx) ** 2 + (y - ly) ** 2 >= self.spacing2:
                self.points.append(x)
                self.points.append(y)
                self.last = (x, y)
            if len(self.points) >= 2 * self.MAX_POINTS or self.steps >= self.MAX_STEPS:
                break
            if (n & 15) == 0 and perf_counter() > deadline:
                return
        self.done = True


# ----------------------------------------------------------------------
# application
# ----------------------------------------------------------------------
class GravityApp:
    FRAME_MS = 16
    FRAME_BUDGET = 0.016       # seconds of CPU per frame (physics + drawing)
    MIN_PHYSICS = 0.008        # physics always gets at least this much per frame
    PREVIEW_BUDGET = 0.006     # seconds of CPU per frame for the path preview

    def __init__(self, root: tk.Tk):
        self.root = root
        self.ui = max(1.0, root.winfo_fpixels("1i") / 96.0)
        self.scenario: Scenario = SCENARIOS[0]()
        self.system = NBodySystem()
        self.start_snapshot: list[Body] = []
        self.running = False
        self.selected_id: int | None = None
        self.trails: dict[int, Trail] = {}
        self.items: dict[int, dict] = {}
        self._vis: dict[int, bool] = {}
        self.drag: dict | None = None
        self.preview: Preview | None = None
        self.preview_dirty = False
        self.cx = self.cy = 0.0
        self.scale = 50.0
        self.W, self.H = 900, 700
        self.E0 = 0.0
        self.drift = 0.0
        self._seen_version = -1
        self._seen_structure = -1
        self._grid_key = None
        self._step_buf: list[np.ndarray] = []   # positions after each physics step
        self._buf_ids: list[int] = []
        self._trail_spacing = 0.0
        self._trail_limit = 1000
        self._body_counter = 0
        self._palette_i = 0
        self._names: dict[int, str] = {}
        self._list_ids: list[int] = []
        self._editor_loaded: dict[str, str] = {}
        self._flash_until = 0.0
        self._last_tick = perf_counter()
        self._stat_t0 = perf_counter()
        self._stat_steps = 0
        self._stat_sim = 0.0
        self._stat_frames = 0
        self._stat_run_time = 0.0
        self.fps = 0.0
        self.steps_per_s = 0.0
        self.sim_rate = 0.0
        self._next_ui_update = 0.0
        self._draw_cost = 0.005
        self._pending_extent = None
        self._closing = False

        self._init_vars()
        self._setup_style()
        self._build_ui()
        self._bind_events()
        self.root.update_idletasks()
        self.W = max(self.canvas.winfo_width(), 200)
        self.H = max(self.canvas.winfo_height(), 200)
        self.cb_scenario.current(0)
        self.load_scenario(self.scenario)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(self.FRAME_MS, self._tick)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _init_vars(self) -> None:
        self.var_scenario = tk.StringVar()
        self.var_speed = tk.DoubleVar(value=0.0)
        self.var_trails = tk.BooleanVar(value=True)
        self.var_vectors = tk.BooleanVar(value=True)
        self.var_labels = tk.BooleanVar(value=True)
        self.var_grid = tk.BooleanVar(value=True)
        self.var_com = tk.BooleanVar(value=False)
        self.var_trail_len = tk.DoubleVar(value=1000)
        self.var_arrow = tk.DoubleVar(value=0.0)
        self.var_follow = tk.StringVar(value="none")
        self.var_integrator = tk.StringVar()
        self.var_eta = tk.DoubleVar(value=math.log10(0.03))
        self.var_merge = tk.BooleanVar(value=False)
        self.var_G = tk.StringVar()
        self.var_soft = tk.StringVar()
        self.var_new_mass = tk.StringVar()
        self.var_new_radius = tk.StringVar()
        self.var_new_random = tk.BooleanVar(value=True)
        self.var_new_fixed = tk.BooleanVar(value=False)
        self.var_preview = tk.BooleanVar(value=True)
        self.new_color = PALETTE[0]
        self.ed_vars = {k: tk.StringVar() for k in
                        ("name", "mass", "radius", "x", "y", "vx", "vy", "size")}
        self.ed_fixed = tk.BooleanVar(value=False)
        self.ed_color = "#ffffff"

    def _setup_style(self) -> None:
        ui = self.ui
        self.f_ui = ("Segoe UI", 9)
        self.f_small = ("Segoe UI", 8)
        self.f_title = ("Segoe UI Semibold", 13)
        self.f_hud = ("Consolas", 10)
        self.f_big = ("Segoe UI Semibold", 11)
        self.f_label = ("Segoe UI", 8)
        st = ttk.Style(self.root)
        st.theme_use("clam")
        self.root.configure(bg=PANEL)
        st.configure(".", background=PANEL, foreground=FG, fieldbackground=PANEL_2,
                     bordercolor=BORDER, darkcolor=PANEL_2, lightcolor=PANEL_2,
                     troughcolor=PANEL_2, focuscolor=PANEL, selectbackground=ACCENT,
                     selectforeground="#ffffff", insertcolor=FG, font=self.f_ui,
                     arrowcolor=FG)
        st.configure("TButton", background=PANEL_3, padding=(int(8 * ui), int(3 * ui)),
                     bordercolor=BORDER, focusthickness=0)
        st.map("TButton", background=[("pressed", "#3b4762"), ("active", "#34405a")])
        st.configure("Accent.TButton", background="#2b5cad", foreground="#ffffff")
        st.map("Accent.TButton", background=[("pressed", "#2a4f91"), ("active", "#3a6fc7")])
        st.configure("TCheckbutton", background=PANEL, indicatorbackground=PANEL_2,
                     indicatorforeground="#ffffff")
        st.map("TCheckbutton", background=[("active", PANEL)],
               indicatorbackground=[("selected", ACCENT), ("active", PANEL_3)])
        st.configure("TRadiobutton", background=PANEL, indicatorbackground=PANEL_2,
                     indicatorforeground="#ffffff")
        st.map("TRadiobutton", background=[("active", PANEL)],
               indicatorbackground=[("selected", ACCENT), ("active", PANEL_3)])
        st.configure("TLabelframe", background=PANEL, bordercolor=BORDER)
        st.configure("TLabelframe.Label", background=PANEL, foreground=MUTED, font=self.f_small)
        st.configure("TNotebook", background=PANEL, borderwidth=0, tabmargins=(0, 0, 0, 0))
        st.configure("TNotebook.Tab", background=PANEL_2, foreground=MUTED,
                     padding=(int(12 * ui), int(4 * ui)), bordercolor=BORDER)
        st.map("TNotebook.Tab", background=[("selected", PANEL_3)],
               foreground=[("selected", FG)])
        st.configure("TEntry", fieldbackground=PANEL_2, foreground=FG, insertcolor=FG,
                     bordercolor=BORDER, padding=(3, 2))
        st.map("TEntry", fieldbackground=[("disabled", PANEL)], foreground=[("disabled", MUTED)])
        st.configure("TCombobox", fieldbackground=PANEL_2, background=PANEL_3, foreground=FG,
                     arrowcolor=FG, bordercolor=BORDER, padding=(4, 2))
        st.map("TCombobox", fieldbackground=[("readonly", PANEL_2)],
               foreground=[("readonly", FG)], selectbackground=[("readonly", PANEL_2)],
               selectforeground=[("readonly", FG)], background=[("active", "#34405a")])
        st.configure("Horizontal.TScale", background="#7d8db0", troughcolor=PANEL_2,
                     bordercolor="#55658a", lightcolor="#97a6c6", darkcolor="#66769a")
        st.map("Horizontal.TScale", background=[("active", "#9fb0d4")])
        st.configure("Vertical.TScrollbar", background=PANEL_3, troughcolor=PANEL_2,
                     bordercolor=BORDER, arrowcolor=MUTED)
        st.configure("Muted.TLabel", foreground=MUTED)
        st.configure("Small.TLabel", foreground=MUTED, font=self.f_small)
        st.configure("Title.TLabel", font=self.f_title)
        st.configure("Value.TLabel", foreground="#9ec1ff")
        st.configure("Status.TLabel", background="#10141d", foreground=MUTED, font=self.f_small,
                     padding=(int(10 * ui), int(4 * ui)))
        st.configure("Flash.TLabel", background="#10141d", foreground=WARN, font=self.f_small,
                     padding=(int(10 * ui), int(4 * ui)))
        self.root.option_add("*TCombobox*Listbox.background", PANEL_2)
        self.root.option_add("*TCombobox*Listbox.foreground", FG)
        self.root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
        self.root.option_add("*TCombobox*Listbox.font", self.f_ui)

    def _build_ui(self) -> None:
        root = self.root
        ui = self.ui
        root.title("Gravity Field Simulator")
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w, h = min(int(1480 * ui), sw - 60), min(int(900 * ui), sh - 100)
        root.geometry(f"{w}x{h}+{max(0, (sw - w) // 2)}+{max(0, (sh - h) // 3)}")
        root.minsize(int(900 * ui), int(600 * ui))

        self.status = ttk.Label(root, text=HINT, style="Status.TLabel", anchor="w",
                                justify="left")
        self.status.pack(side="bottom", fill="x")

        main = ttk.Frame(root)
        main.pack(fill="both", expand=True)

        panel = ttk.Frame(main, padding=(int(12 * ui), int(10 * ui)))
        panel.pack(side="right", fill="y")
        self.canvas = tk.Canvas(main, bg=BG, highlightthickness=0, cursor="crosshair")
        self.canvas.pack(side="left", fill="both", expand=True)

        pad = int(6 * ui)
        ttk.Label(panel, text="Gravity Field Simulator", style="Title.TLabel").pack(anchor="w")

        # --- scenario ------------------------------------------------------
        ttk.Label(panel, text="SCENARIO", style="Small.TLabel").pack(anchor="w", pady=(pad, 1))
        self.cb_scenario = ttk.Combobox(panel, textvariable=self.var_scenario, state="readonly",
                                        values=[f().name for f in SCENARIOS], width=34)
        self.cb_scenario.pack(fill="x")
        self.cb_scenario.bind("<<ComboboxSelected>>", self._on_scenario_selected)
        self.lbl_desc = ttk.Label(panel, style="Muted.TLabel", wraplength=int(300 * ui),
                                  justify="left")
        self.lbl_desc.pack(anchor="w", fill="x", pady=(4, pad))

        # --- playback ------------------------------------------------------
        row = ttk.Frame(panel)
        row.pack(fill="x", pady=(0, pad))
        self.btn_play = ttk.Button(row, text="▶  Play", style="Accent.TButton", width=10,
                                   command=self.toggle_play)
        self.btn_play.pack(side="left")
        ttk.Button(row, text="Step", width=6, command=self.step_once).pack(side="left", padx=(4, 0))
        ttk.Button(row, text="Reset", width=7, command=self.reset).pack(side="left", padx=(4, 0))
        ttk.Button(row, text="Clear", width=6, command=self.clear_all).pack(side="left", padx=(4, 0))

        row = ttk.Frame(panel)
        row.pack(fill="x")
        ttk.Label(row, text="Speed").pack(side="left")
        self.lbl_speed = ttk.Label(row, style="Value.TLabel")
        self.lbl_speed.pack(side="right")
        ttk.Scale(panel, from_=-2.0, to=2.0, variable=self.var_speed,
                  command=lambda _v: self._update_speed_label()).pack(fill="x", pady=(0, pad))

        # --- tabs ----------------------------------------------------------
        nb = ttk.Notebook(panel)
        nb.pack(fill="both", expand=True, pady=(pad, 0))
        self.notebook = nb
        tab_bodies = ttk.Frame(nb, padding=pad)
        tab_view = ttk.Frame(nb, padding=pad)
        tab_phys = ttk.Frame(nb, padding=pad)
        nb.add(tab_bodies, text="Bodies")
        nb.add(tab_view, text="View")
        nb.add(tab_phys, text="Physics")
        self._build_bodies_tab(tab_bodies)
        self._build_view_tab(tab_view)
        self._build_physics_tab(tab_phys)

    def _build_bodies_tab(self, tab: ttk.Frame) -> None:
        ui = self.ui
        pad = int(5 * ui)
        # new body ---------------------------------------------------------
        lf = ttk.Labelframe(tab, text="NEW BODY  (left-drag on empty space)", padding=pad)
        lf.pack(fill="x")
        ttk.Label(lf, text="Mass").grid(row=0, column=0, sticky="w")
        ttk.Entry(lf, textvariable=self.var_new_mass, width=11).grid(row=0, column=1, sticky="we", padx=(4, 10))
        ttk.Label(lf, text="Radius").grid(row=0, column=2, sticky="w")
        ttk.Entry(lf, textvariable=self.var_new_radius, width=11).grid(row=0, column=3, sticky="we", padx=(4, 0))
        ttk.Label(lf, text="Color").grid(row=1, column=0, sticky="w", pady=(4, 0))
        self.sw_new = tk.Label(lf, bg=self.new_color, width=4, relief="flat", cursor="hand2")
        self.sw_new.grid(row=1, column=1, sticky="w", padx=(4, 0), pady=(4, 0))
        self.sw_new.bind("<Button-1>", lambda _e: self._pick_new_color())
        ttk.Checkbutton(lf, text="Random color", variable=self.var_new_random).grid(
            row=1, column=2, columnspan=2, sticky="w", pady=(4, 0))
        ttk.Checkbutton(lf, text="Fixed in place", variable=self.var_new_fixed).grid(
            row=2, column=0, columnspan=2, sticky="w", pady=(4, 0))
        ttk.Checkbutton(lf, text="Show predicted path", variable=self.var_preview).grid(
            row=2, column=2, columnspan=2, sticky="w", pady=(4, 0))

        # list ---------------------------------------------------------------
        lf = ttk.Labelframe(tab, text="BODIES", padding=pad)
        lf.pack(fill="both", expand=True, pady=(pad, 0))
        self.listbox = tk.Listbox(lf, height=7, bg=PANEL_2, fg=FG, selectbackground=PANEL_3,
                                  highlightthickness=0, relief="flat", borderwidth=0,
                                  activestyle="none", exportselection=False, font=self.f_ui)
        sb = ttk.Scrollbar(lf, orient="vertical", command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=sb.set)
        self.listbox.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.listbox.bind("<<ListboxSelect>>", self._on_list_select)
        self.listbox.bind("<Double-Button-1>", lambda _e: self._center_on_selected())

        # editor -------------------------------------------------------------
        lf = ttk.Labelframe(tab, text="SELECTED BODY", padding=pad)
        lf.pack(fill="x", pady=(pad, 0))
        self.editor_entries = []

        def entry(r, c, key, label, span=1):
            ttk.Label(lf, text=label).grid(row=r, column=c, sticky="w", pady=2)
            e = ttk.Entry(lf, textvariable=self.ed_vars[key], width=11)
            e.grid(row=r, column=c + 1, columnspan=span, sticky="we", padx=(4, 10 if c == 0 else 0), pady=2)
            e.bind("<Return>", lambda _e: self.apply_editor())
            e.bind("<KP_Enter>", lambda _e: self.apply_editor())
            self.editor_entries.append(e)

        entry(0, 0, "name", "Name", span=3)
        entry(1, 0, "mass", "Mass")
        entry(1, 2, "radius", "Radius")
        entry(2, 0, "x", "X")
        entry(2, 2, "y", "Y")
        entry(3, 0, "vx", "Vx")
        entry(3, 2, "vy", "Vy")
        entry(4, 0, "size", "Size px")
        ttk.Label(lf, text="Color").grid(row=4, column=2, sticky="w")
        self.sw_edit = tk.Label(lf, bg=PANEL_2, width=4, relief="flat", cursor="hand2")
        self.sw_edit.grid(row=4, column=3, sticky="w", padx=(4, 0))
        self.sw_edit.bind("<Button-1>", lambda _e: self._pick_edit_color())
        self.chk_fixed = ttk.Checkbutton(lf, text="Fixed in place", variable=self.ed_fixed,
                                         command=self._on_fixed_toggled)
        self.chk_fixed.grid(row=5, column=0, columnspan=4, sticky="w", pady=(4, 0))
        self.lbl_units = ttk.Label(lf, style="Small.TLabel", wraplength=int(290 * ui), justify="left")
        self.lbl_units.grid(row=6, column=0, columnspan=4, sticky="w", pady=(2, 4))
        lf.columnconfigure(1, weight=1)
        lf.columnconfigure(3, weight=1)
        row = ttk.Frame(lf)
        row.grid(row=7, column=0, columnspan=4, sticky="we")
        self.editor_buttons = [
            ttk.Button(row, text="Apply", command=self.apply_editor, width=7),
            ttk.Button(row, text="Circular orbit", command=self.circularize_selected),
            ttk.Button(row, text="Follow", command=self._follow_selected, width=7),
            ttk.Button(row, text="Delete", command=self.delete_selected, width=7),
        ]
        for i, b in enumerate(self.editor_buttons):
            b.pack(side="left", padx=(0 if i == 0 else 3, 0))

    def _build_view_tab(self, tab: ttk.Frame) -> None:
        ui = self.ui
        pad = int(5 * ui)
        for text, var in (("Trails", self.var_trails), ("Velocity vectors", self.var_vectors),
                          ("Names", self.var_labels), ("Grid and scale bar", self.var_grid),
                          ("Center of mass marker (+)", self.var_com)):
            ttk.Checkbutton(tab, text=text, variable=var,
                            command=self._on_view_option).pack(anchor="w", pady=1)

        row = ttk.Frame(tab)
        row.pack(fill="x", pady=(pad * 2, 0))
        ttk.Label(row, text="Trail length").pack(side="left")
        self.lbl_trail = ttk.Label(row, style="Value.TLabel")
        self.lbl_trail.pack(side="right")
        ttk.Scale(tab, from_=0, to=5000, variable=self.var_trail_len,
                  command=lambda _v: self._update_view_labels()).pack(fill="x")

        row = ttk.Frame(tab)
        row.pack(fill="x", pady=(pad, 0))
        ttk.Label(row, text="Velocity arrow scale").pack(side="left")
        self.lbl_arrow = ttk.Label(row, style="Value.TLabel")
        self.lbl_arrow.pack(side="right")
        ttk.Scale(tab, from_=-2.0, to=2.0, variable=self.var_arrow,
                  command=lambda _v: self._update_view_labels()).pack(fill="x")
        ttk.Label(tab, text="Also sets how dragging maps to launch speed.",
                  style="Small.TLabel").pack(anchor="w")

        lf = ttk.Labelframe(tab, text="CAMERA FOLLOWS", padding=pad)
        lf.pack(fill="x", pady=(pad * 2, 0))
        for text, val in (("Nothing (free pan)", "none"), ("Center of mass", "com"),
                          ("Selected body", "selected")):
            ttk.Radiobutton(lf, text=text, value=val, variable=self.var_follow).pack(anchor="w")

        row = ttk.Frame(tab)
        row.pack(fill="x", pady=(pad * 2, 0))
        ttk.Button(row, text="Fit all  (F)", command=self.fit_view).pack(side="left")
        ttk.Button(row, text="Clear trails", command=self.clear_trails).pack(side="left", padx=(4, 0))

    def _build_physics_tab(self, tab: ttk.Frame) -> None:
        ui = self.ui
        pad = int(5 * ui)
        ttk.Label(tab, text="Integrator").pack(anchor="w")
        self.cb_integrator = ttk.Combobox(tab, textvariable=self.var_integrator, state="readonly",
                                          values=list(INTEGRATORS.values()))
        self.cb_integrator.pack(fill="x")
        self.cb_integrator.bind("<<ComboboxSelected>>", self._on_integrator)

        row = ttk.Frame(tab)
        row.pack(fill="x", pady=(pad, 0))
        ttk.Label(row, text="Accuracy").pack(side="left")
        self.lbl_eta = ttk.Label(row, style="Value.TLabel")
        self.lbl_eta.pack(side="right")
        ttk.Scale(tab, from_=-0.3, to=-3.0, variable=self.var_eta,
                  command=lambda _v: self._on_eta()).pack(fill="x")
        ttk.Label(tab, text="Right = smaller time steps: more accurate, slower.",
                  style="Small.TLabel").pack(anchor="w")

        grid = ttk.Frame(tab)
        grid.pack(fill="x", pady=(pad * 2, 0))
        ttk.Label(grid, text="Gravitational constant G").grid(row=0, column=0, sticky="w")
        e = ttk.Entry(grid, textvariable=self.var_G, width=12)
        e.grid(row=0, column=1, padx=4, pady=2)
        e.bind("<Return>", lambda _e: self._apply_constants())
        ttk.Label(grid, text="Softening length ε").grid(row=1, column=0, sticky="w")
        e = ttk.Entry(grid, textvariable=self.var_soft, width=12)
        e.grid(row=1, column=1, padx=4, pady=2)
        e.bind("<Return>", lambda _e: self._apply_constants())
        ttk.Button(grid, text="Set", width=5, command=self._apply_constants).grid(
            row=0, column=2, rowspan=2, sticky="ns")

        ttk.Checkbutton(tab, text="Merge bodies when they collide", variable=self.var_merge,
                        command=self._on_merge).pack(anchor="w", pady=(pad, 0))
        row = ttk.Frame(tab)
        row.pack(fill="x", pady=(pad, 0))
        ttk.Button(row, text="Zero total momentum", command=self._zero_momentum).pack(side="left")
        ttk.Button(row, text="Recenter", command=self._recenter).pack(side="left", padx=(4, 0))

        lf = ttk.Labelframe(tab, text="DIAGNOSTICS", padding=pad)
        lf.pack(fill="x", pady=(pad * 2, 0))
        self.lbl_diag = ttk.Label(lf, font=("Consolas", 9), justify="left", style="Muted.TLabel")
        self.lbl_diag.pack(anchor="w")

        lf = ttk.Labelframe(tab, text="FILE", padding=pad)
        lf.pack(fill="x", pady=(pad * 2, 0))
        ttk.Button(lf, text="Save state…", command=self.save_state).pack(side="left")
        ttk.Button(lf, text="Open…", command=self.open_state).pack(side="left", padx=(4, 0))

    def _bind_events(self) -> None:
        c = self.canvas
        c.bind("<Configure>", self._on_resize)
        c.bind("<ButtonPress-1>", self._on_left_press)
        c.bind("<B1-Motion>", self._on_left_drag)
        c.bind("<ButtonRelease-1>", self._on_left_release)
        c.bind("<ButtonPress-3>", self._on_right_press)
        c.bind("<B3-Motion>", self._on_right_drag)
        c.bind("<ButtonRelease-3>", self._on_right_release)
        c.bind("<ButtonPress-2>", self._on_pan_press)
        c.bind("<B2-Motion>", self._on_pan_drag)
        c.bind("<ButtonRelease-2>", self._on_pan_release)
        c.bind("<MouseWheel>", self._on_wheel)
        c.bind("<Button-4>", lambda e: self._zoom_at(e.x, e.y, 1.15))
        c.bind("<Button-5>", lambda e: self._zoom_at(e.x, e.y, 1 / 1.15))
        c.bind("<Motion>", self._on_motion)
        c.bind("<KeyPress-Control_L>", self._on_ctrl)
        c.bind("<KeyRelease-Control_L>", self._on_ctrl)
        c.bind("<KeyPress-Control_R>", self._on_ctrl)
        c.bind("<KeyRelease-Control_R>", self._on_ctrl)
        r = self.root
        r.bind_all("<KeyPress-space>", self._key(self.toggle_play))
        r.bind_all("<KeyPress-Delete>", self._key(self.delete_selected))
        r.bind_all("<KeyPress-Escape>", self._key(self._on_escape))
        r.bind_all("<KeyPress-f>", self._key(self.fit_view))
        r.bind_all("<KeyPress-F>", self._key(self.fit_view))

    def _key(self, action):
        """Wrap a keyboard shortcut so it does not fire while typing."""
        def handler(event):
            try:
                cls = event.widget.winfo_class()
            except Exception:
                cls = ""
            if cls in ("TEntry", "Entry", "TCombobox", "Text", "Spinbox", "TSpinbox",
                       "TButton", "TCheckbutton", "TRadiobutton"):
                return None
            action()
            return "break"
        return handler

    # ------------------------------------------------------------------
    # scenario management
    # ------------------------------------------------------------------
    def _on_scenario_selected(self, _event=None) -> None:
        i = self.cb_scenario.current()
        if i >= 0:
            self.load_scenario(SCENARIOS[i]())
        self.canvas.focus_set()

    def load_scenario(self, sc: Scenario) -> None:
        self.scenario = sc
        self._set_running(False)
        self.drag = None
        self.preview = None
        sysm = NBodySystem(sc.G, sc.softening)
        sysm.integrator = sc.integrator if sc.integrator in INTEGRATORS else "yoshida4"
        sysm.eta = sc.eta
        sysm.dt_max = sc.dt_max
        sysm.merge_collisions = sc.merge
        for b in sc.bodies:
            sysm.add_body(b)
        self.system = sysm
        self.start_snapshot = sysm.body_list()
        self.selected_id = None
        self.trails.clear()
        self.canvas.delete("all")
        self.items.clear()
        self._vis.clear()
        self._create_static_items()
        self._grid_key = None
        self._seen_version = self._seen_structure = -1
        self._body_counter = 0

        # view and option widgets
        self.var_speed.set(0.0)
        self.var_arrow.set(0.0)
        self.var_trail_len.set(sc.trail_length)
        self.var_trails.set(sc.show_trails)
        self.var_vectors.set(sc.show_vectors)
        self.var_com.set(sc.show_com)
        self.var_follow.set(sc.follow)
        self.var_merge.set(sc.merge)
        self.var_eta.set(math.log10(sc.eta))
        self.var_integrator.set(INTEGRATORS[sysm.integrator])
        self.var_G.set(f"{sc.G:.10g}")
        self.var_soft.set(f"{sc.softening:.6g}")
        self.var_new_mass.set(f"{sc.new_mass:.6g}")
        self.var_new_radius.set(f"{sc.new_radius:.6g}")
        self.lbl_desc.configure(text=sc.description)
        self.root.title(f"Gravity Field Simulator - {sc.name}")
        if sc.length_unit:
            self.lbl_units.configure(
                text=f"Units: mass {sc.mass_unit}, distance {sc.length_unit}, "
                     f"velocity {sc.velocity_unit}")
        else:
            self.lbl_units.configure(text="Units: dimensionless (G = 1)")
        self.cx, self.cy = sc.view_center
        self.scale = self.H / (2.0 * sc.view_extent)
        if not self.canvas.winfo_ismapped():
            self._pending_extent = sc.view_extent   # re-apply once the canvas has a size
        self._update_speed_label()
        self._update_view_labels()
        self._on_eta()
        self._sync()
        self._load_editor(force=True)
        if sc.select:
            match = [b.id for b in sysm.meta if b.name == sc.select]
            if match:
                self.select(match[0])

    def _current_as_scenario(self) -> Scenario:
        s = self.system
        return dataclasses.replace(
            self.scenario,
            bodies=s.body_list(), G=s.G, softening=s.softening, integrator=s.integrator,
            eta=s.eta, dt_max=s.dt_max, merge=s.merge_collisions, speed=self._speed(),
            view_center=(self.cx, self.cy), view_extent=self.H / (2 * self.scale),
            arrow_time=self._arrow_time(), trail_length=int(self.var_trail_len.get()),
            show_trails=self.var_trails.get(), show_vectors=self.var_vectors.get(),
            show_com=self.var_com.get(), follow=self.var_follow.get(),
            select=self._names.get(self.selected_id, ""))

    def save_state(self) -> None:
        path = filedialog.asksaveasfilename(
            parent=self.root, title="Save simulation state", defaultextension=".json",
            filetypes=[("Gravity scenario", "*.json"), ("All files", "*.*")])
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(scenario_to_dict(self._current_as_scenario()), f, indent=2)
        except OSError as exc:
            messagebox.showerror("Save failed", str(exc), parent=self.root)
            return
        self.flash(f"Saved {os.path.basename(path)}")

    def open_state(self) -> None:
        path = filedialog.askopenfilename(
            parent=self.root, title="Open simulation state",
            filetypes=[("Gravity scenario", "*.json"), ("All files", "*.*")])
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as f:
                sc = scenario_from_dict(json.load(f))
            for b in sc.bodies:
                b.color = self._to_hex(b.color)
        except (OSError, ValueError, TypeError, KeyError, tk.TclError) as exc:
            messagebox.showerror("Could not open file", str(exc), parent=self.root)
            return
        self.cb_scenario.set(f"File: {os.path.basename(path)}")
        self.load_scenario(sc)
        # keep the speed that was saved with the file
        self.flash(f"Loaded {os.path.basename(path)}")

    # ------------------------------------------------------------------
    # playback
    # ------------------------------------------------------------------
    def _set_running(self, on: bool) -> None:
        self.running = on
        self.btn_play.configure(text="❚❚  Pause" if on else "▶  Play")

    def toggle_play(self) -> None:
        self._set_running(not self.running)

    def step_once(self) -> None:
        self._set_running(False)
        self._advance(self._speed() * 0.05, deadline=perf_counter() + 0.25)

    def reset(self) -> None:
        self.drag = None
        self.preview = None
        self.system.set_bodies(self.start_snapshot)
        self.system.time = 0.0
        self.trails.clear()
        self._set_running(False)
        self._sync()

    def clear_all(self) -> None:
        self.drag = None
        self.preview = None
        self.system.clear()
        self.trails.clear()
        self._sync()

    def _speed(self) -> float:
        return self.scenario.speed * 10 ** self.var_speed.get()

    def _arrow_time(self) -> float:
        return self.scenario.arrow_time * 10 ** self.var_arrow.get()

    def _advance(self, duration: float, deadline: float) -> None:
        sysm = self.system
        if sysm.time == 0.0:
            self.start_snapshot = sysm.body_list()
        self._trail_limit = int(self.var_trail_len.get())
        self._trail_spacing = 2.0 * self.ui / self.scale
        on_step = None
        if self.var_trails.get() and self._trail_limit > 0:
            on_step = self._on_physics_step
            self._step_buf = []
            self._buf_ids = sysm.ids
        done, steps = sysm.advance(duration, deadline=deadline, on_step=on_step)
        if on_step is not None:
            self._flush_trails()
        self._stat_steps += steps
        self._stat_sim += done
        if sysm.events:
            for keep, gone in sysm.events:
                self.trails.pop(gone, None)
                if self.selected_id == gone:
                    self.selected_id = keep
                self.flash(f"{self._names.get(gone, 'A body')} collided with "
                           f"{self._names.get(keep, 'another body')} and merged")
            sysm.events.clear()
        bad = sysm.remove_invalid()
        if bad:
            self.flash(f"Removed {len(bad)} body(ies) after a numerical blow-up "
                       "(try a smaller time step or some softening)")

    def _on_physics_step(self) -> None:
        """Called after every integration step: remember positions for the trails."""
        pos = self.system.pos
        if len(pos) != len(self._buf_ids):        # a collision changed the bodies
            self._flush_trails()
            self._buf_ids = self.system.ids
        self._step_buf.append(pos.copy())

    def _flush_trails(self) -> None:
        """Turn the buffered step positions into trail points ~2 px apart (path length)."""
        buf, ids = self._step_buf, self._buf_ids
        self._step_buf = []
        if not buf or not ids:
            return
        steps = np.stack(buf)                   # (steps, bodies, 2)
        spacing = self._trail_spacing
        limit = self._trail_limit
        for i, bid in enumerate(ids):
            tr = self.trails.get(bid)
            if tr is None:
                tr = self.trails[bid] = Trail()
            seq = steps[:, i, :]
            if tr.pts:
                start = np.array(tr.pts[-2:])
            else:
                start = seq[0]
                tr.add(float(start[0]), float(start[1]), limit)
            seg = np.diff(np.vstack([start, seq]), axis=0)
            travelled = np.cumsum(np.hypot(seg[:, 0], seg[:, 1])) / spacing
            marks = np.floor(travelled)
            pick = np.flatnonzero(np.diff(marks, prepend=0.0) > 0)
            if len(pick):
                tr.extend(seq[pick].ravel().tolist(), limit)

    # ------------------------------------------------------------------
    # main loop
    # ------------------------------------------------------------------
    def _tick(self) -> None:
        if self._closing:
            return
        t0 = perf_counter()
        try:
            real_dt = min(t0 - self._last_tick, 0.1)
            self._last_tick = t0
            frozen = self.drag is not None and self.drag["mode"] != "pan"
            if self.running and not frozen:
                budget = max(self.MIN_PHYSICS, self.FRAME_BUDGET - self._draw_cost)
                self._advance(self._speed() * real_dt, deadline=t0 + budget)
                self._stat_run_time += real_dt
            self._sync()
            self._update_preview()
            self._update_camera()
            t_draw = perf_counter()
            self._render()
            self.root.update_idletasks()        # let Tk repaint now, so it is timed
            self._draw_cost = 0.8 * self._draw_cost + 0.2 * (perf_counter() - t_draw)
            self._update_stats(t0)
            if t0 >= self._next_ui_update:
                self._next_ui_update = t0 + 0.2
                self._periodic_ui()
        except Exception:
            traceback.print_exc()
            self._set_running(False)
            self.flash("Internal error - simulation paused (details in the console)")
        spent_ms = (perf_counter() - t0) * 1000
        self.root.after(max(1, int(self.FRAME_MS - spent_ms)), self._tick)

    def _update_stats(self, now: float) -> None:
        self._stat_frames += 1
        span = now - self._stat_t0
        if span >= 0.5:
            self.fps = self._stat_frames / span
            self.steps_per_s = self._stat_steps / span
            self.sim_rate = self._stat_sim / self._stat_run_time if self._stat_run_time > 0 else 0.0
            self._stat_t0 = now
            self._stat_frames = self._stat_steps = 0
            self._stat_sim = self._stat_run_time = 0.0

    def _sync(self) -> None:
        """React to structural changes of the system (bodies added/removed/edited)."""
        sysm = self.system
        if sysm.structure_version != self._seen_structure:
            self._seen_structure = sysm.structure_version
            live = set(sysm.ids)
            for bid in [k for k in self.items if k not in live]:
                for item in self._body_item_ids(self.items.pop(bid)):
                    self.canvas.delete(item)
                    self._vis.pop(item, None)
            for bid in [k for k in self.trails if k not in live]:
                del self.trails[bid]
            if self.selected_id not in live:
                self.selected_id = None
            self._names = {b.id: b.name for b in sysm.meta}
            self._refresh_body_list()
            self._load_editor(force=True)
        if sysm.version != self._seen_version:
            self._seen_version = sysm.version
            self.E0 = sysm.total_energy()

    def _periodic_ui(self) -> None:
        sysm = self.system
        E = sysm.total_energy()
        if abs(self.E0) > 1e-300:
            self.drift = (E - self.E0) / abs(self.E0)
        else:
            self.drift = E - self.E0
        self._load_editor(force=False)
        ke, pe = sysm.energy()
        p = sysm.momentum()
        self.lbl_diag.configure(text=(
            f"Kinetic energy   {ke: .6e}\n"
            f"Potential energy {pe: .6e}\n"
            f"Total energy     {ke + pe: .6e}\n"
            f"Relative drift   {self.drift: .2e}\n"
            f"Momentum         ({p[0]: .2e}, {p[1]: .2e})\n"
            f"Steps / second   {self.steps_per_s:,.0f}\n"
            f"Frames / second  {self.fps:.0f}"))
        if self._flash_until and perf_counter() > self._flash_until:
            self._flash_until = 0.0
            self.status.configure(text=HINT, style="Status.TLabel")

    def flash(self, message: str, seconds: float = 4.0) -> None:
        self.status.configure(text=message + "\n ", style="Flash.TLabel")
        self._flash_until = perf_counter() + seconds

    # ------------------------------------------------------------------
    # coordinates & camera
    # ------------------------------------------------------------------
    def _to_world(self, sx: float, sy: float) -> tuple[float, float]:
        return (self.cx + (sx - self.W / 2) / self.scale, self.cy - (sy - self.H / 2) / self.scale)

    def _to_screen(self, wx: float, wy: float) -> tuple[float, float]:
        return (self.W / 2 + (wx - self.cx) * self.scale, self.H / 2 - (wy - self.cy) * self.scale)

    def _to_screen_arr(self, arr: np.ndarray) -> np.ndarray:
        out = np.empty_like(arr)
        out[:, 0] = (arr[:, 0] - self.cx) * self.scale + self.W / 2
        out[:, 1] = self.H / 2 - (arr[:, 1] - self.cy) * self.scale
        return out

    def _update_camera(self) -> None:
        mode = self.var_follow.get()
        if self.drag is not None and self.drag["mode"] == "move":
            return
        if mode == "com" and self.system.n:
            self.cx, self.cy = self.system.center_of_mass()
        elif mode == "selected" and self.selected_id is not None:
            i = self.system.index_of(self.selected_id)
            if i is not None:
                self.cx, self.cy = map(float, self.system.pos[i])

    def fit_view(self) -> None:
        sysm = self.system
        if sysm.n == 0:
            return
        lo, hi = sysm.pos.min(axis=0), sysm.pos.max(axis=0)
        self.cx, self.cy = map(float, (lo + hi) / 2)
        w, h = float(hi[0] - lo[0]), float(hi[1] - lo[1])
        if max(w, h) > 0:
            self.scale = min(self.W * 0.85 / max(w, 1e-30), self.H * 0.85 / max(h, 1e-30))
        if self.var_follow.get() != "none":
            self.var_follow.set("none")
        self.flash("View fitted to all bodies", 2.0)

    def _zoom_at(self, sx: float, sy: float, factor: float) -> None:
        wx, wy = self._to_world(sx, sy)
        self.scale = min(max(self.scale * factor, 1e-9), 1e12)
        if self.var_follow.get() == "none":
            self.cx = wx - (sx - self.W / 2) / self.scale
            self.cy = wy + (sy - self.H / 2) / self.scale
        self.preview_dirty = self.preview_dirty or self.preview is not None

    def _center_on_selected(self) -> None:
        i = self.system.index_of(self.selected_id) if self.selected_id is not None else None
        if i is not None:
            self.var_follow.set("none")
            self.cx, self.cy = map(float, self.system.pos[i])

    # ------------------------------------------------------------------
    # mouse & keyboard
    # ------------------------------------------------------------------
    @staticmethod
    def _ctrl(event) -> bool:
        return bool(event.state & 0x0004)

    def _hit_test(self, sx: float, sy: float) -> int | None:
        sysm = self.system
        if sysm.n == 0:
            return None
        scr = self._to_screen_arr(sysm.pos)
        dist = np.hypot(scr[:, 0] - sx, scr[:, 1] - sy)
        sizes = np.array([b.size for b in sysm.meta]) * self.ui
        reach = np.maximum(np.maximum(sysm.radius * self.scale, sizes), 6 * self.ui) + 3
        cand = np.flatnonzero(dist <= reach)
        if len(cand) == 0:
            return None
        return sysm.ids[int(cand[np.argmin(dist[cand])])]

    def _on_left_press(self, e) -> None:
        self.canvas.focus_set()
        hit = self._hit_test(e.x, e.y)
        wx, wy = self._to_world(e.x, e.y)
        if hit is not None:
            self.select(hit)
            b = self.system.get_body(hit)
            self.drag = {"mode": "move", "id": hit, "dx": b.x - wx, "dy": b.y - wy,
                         "sx": e.x, "sy": e.y, "active": False, "orig": (b.x, b.y)}
        else:
            color = self.new_color
            if self.var_new_random.get():
                color = PALETTE[self._palette_i % len(PALETTE)]
            self.drag = {"mode": "create", "x0": wx, "y0": wy, "x1": wx, "y1": wy,
                         "sx": e.x, "sy": e.y, "mx": e.x, "my": e.y,
                         "ctrl": self._ctrl(e), "color": color}
        self.preview = None
        self.preview_dirty = True

    def _on_left_drag(self, e) -> None:
        d = self.drag
        if d is None:
            return
        if d["mode"] == "move":
            if not d["active"] and math.hypot(e.x - d["sx"], e.y - d["sy"]) < 3:
                return
            d["active"] = True
            wx, wy = self._to_world(e.x, e.y)
            self.system.update_body(d["id"], x=wx + d["dx"], y=wy + d["dy"])
            tr = self.trails.get(d["id"])
            if tr:
                tr.clear()
            self.preview_dirty = True
        elif d["mode"] == "create":
            d["x1"], d["y1"] = self._to_world(e.x, e.y)
            d["mx"], d["my"] = e.x, e.y
            d["ctrl"] = self._ctrl(e)
            self.preview_dirty = True

    def _on_left_release(self, e) -> None:
        d = self.drag
        if d is None or d["mode"] not in ("create", "move"):
            return
        self.drag = None
        self.preview = None
        if d["mode"] == "create":
            d["x1"], d["y1"] = self._to_world(e.x, e.y)
            d["ctrl"] = self._ctrl(e)
            body = self._body_from_drag(d)
            if body is not None:
                if self.var_new_random.get():
                    self._palette_i += 1
                self._body_counter += 1
                bid = self.system.add_body(body)
                self._sync()
                self.select(bid)

    def _on_right_press(self, e) -> None:
        self.canvas.focus_set()
        hit = self._hit_test(e.x, e.y)
        if hit is None:
            self._on_pan_press(e)
            return
        self.select(hit)
        b = self.system.get_body(hit)
        self.drag = {"mode": "velocity", "id": hit, "sx": e.x, "sy": e.y, "active": False,
                     "orig": (b.vx, b.vy), "ctrl": self._ctrl(e)}
        self.preview = None

    def _on_right_drag(self, e) -> None:
        d = self.drag
        if d is None:
            return
        if d["mode"] == "pan":
            self._on_pan_drag(e)
            return
        if d["mode"] != "velocity":
            return
        if not d["active"] and math.hypot(e.x - d["sx"], e.y - d["sy"]) < 3:
            return
        d["active"] = True
        d["ctrl"] = self._ctrl(e)
        d["cur"] = self._to_world(e.x, e.y)
        d["mx"], d["my"] = e.x, e.y
        vx, vy = self._velocity_drag_value(d)
        self.system.update_body(d["id"], vx=vx, vy=vy)
        self.preview_dirty = True

    def _on_right_release(self, e) -> None:
        d = self.drag
        if d is None:
            return
        if d["mode"] == "pan":
            self._on_pan_release(e)
            return
        self.drag = None
        self.preview = None

    def _on_pan_press(self, e) -> None:
        self.canvas.focus_set()
        self.drag = {"mode": "pan", "lx": e.x, "ly": e.y}
        self.canvas.configure(cursor="fleur")

    def _on_pan_drag(self, e) -> None:
        d = self.drag
        if d is None or d["mode"] != "pan":
            return
        if self.var_follow.get() != "none":
            self.var_follow.set("none")
        self.cx -= (e.x - d["lx"]) / self.scale
        self.cy += (e.y - d["ly"]) / self.scale
        d["lx"], d["ly"] = e.x, e.y

    def _on_pan_release(self, _e) -> None:
        if self.drag is not None and self.drag["mode"] == "pan":
            self.drag = None
        self.canvas.configure(cursor="crosshair")

    def _on_wheel(self, e) -> None:
        steps = e.delta / 120 if e.delta else 0
        if steps:
            self._zoom_at(e.x, e.y, 1.15 ** steps)

    def _on_motion(self, e) -> None:
        if self._flash_until:
            return
        wx, wy = self._to_world(e.x, e.y)
        unit = self.scenario.length_unit
        self.status.configure(text=HINT.split("\n")[0] + "\n" + HINT.split("\n")[1]
                              + f"      |   cursor ({fmt(wx, 5)}, {fmt(wy, 5)}) {unit}")

    def _on_ctrl(self, e) -> None:
        d = self.drag
        if d is not None and d["mode"] in ("create", "velocity"):
            d["ctrl"] = e.type == tk.EventType.KeyPress
            if d["mode"] == "velocity" and d["active"]:
                vx, vy = self._velocity_drag_value(d)
                self.system.update_body(d["id"], vx=vx, vy=vy)
            self.preview_dirty = True

    def _on_escape(self) -> None:
        d = self.drag
        if d is not None:
            if d["mode"] == "move" and d["active"]:
                self.system.update_body(d["id"], x=d["orig"][0], y=d["orig"][1])
            elif d["mode"] == "velocity" and d["active"]:
                self.system.update_body(d["id"], vx=d["orig"][0], vy=d["orig"][1])
            self.drag = None
            self.preview = None
            self.canvas.configure(cursor="crosshair")
        else:
            self.select(None)

    def _on_resize(self, e) -> None:
        self.W, self.H = max(e.width, 50), max(e.height, 50)
        self._grid_key = None
        if self._pending_extent is not None:
            self.scale = self.H / (2.0 * self._pending_extent)
            self._pending_extent = None

    # ------------------------------------------------------------------
    # body creation / editing
    # ------------------------------------------------------------------
    def _parse(self, var: tk.StringVar, default: float) -> float:
        try:
            v = float(var.get())
            return v if math.isfinite(v) else default
        except ValueError:
            return default

    def _auto_size(self, mass: float) -> float:
        """On-screen size for a new body, from its mass relative to the heaviest."""
        mmax = max(float(self.system.mass.max()) if self.system.n else 0.0, mass)
        if mmax <= 0 or mass <= 0:
            return 3.0
        f = min(max(1 + math.log10(mass / mmax) / 6, 0.0), 1.0)
        return round(3 + 7 * f, 1)

    def _drag_velocity(self, d: dict, mass: float):
        """Velocity of a body being created, plus the index of its attractor (Ctrl)."""
        dxw, dyw = d["x1"] - d["x0"], d["y1"] - d["y0"]
        drag_px = math.hypot(dxw, dyw) * self.scale
        if d["ctrl"] and self.system.n:
            j = self.system.strongest_attractor(d["x0"], d["y0"])
            if j is not None:
                ax, ay = self.system.pos[j]
                cw = drag_px > 4 and ((d["x0"] - ax) * dyw - (d["y0"] - ay) * dxw) < 0
                vx, vy = self.system.circular_velocity(d["x0"], d["y0"], mass, j, clockwise=cw)
                return vx, vy, j
        if drag_px < 4:
            return 0.0, 0.0, None
        t = self._arrow_time()
        return dxw / t, dyw / t, None

    def _body_from_drag(self, d: dict) -> Body:
        mass = max(0.0, self._parse(self.var_new_mass, self.scenario.new_mass))
        radius = max(0.0, self._parse(self.var_new_radius, self.scenario.new_radius))
        vx, vy, _ = self._drag_velocity(d, mass)
        return Body(f"Body {self._body_counter + 1}", mass, d["x0"], d["y0"], vx, vy,
                    radius=radius, size=self._auto_size(mass), color=d["color"],
                    fixed=self.var_new_fixed.get())

    def _velocity_drag_value(self, d: dict) -> tuple[float, float]:
        sysm = self.system
        i = sysm.index_of(d["id"])
        if i is None:
            return 0.0, 0.0
        bx, by = map(float, sysm.pos[i])
        wx, wy = d.get("cur", (bx, by))
        if d["ctrl"]:
            j = sysm.strongest_attractor(bx, by, exclude_id=d["id"])
            if j is not None:
                ax, ay = sysm.pos[j]
                cw = ((bx - ax) * (wy - by) - (by - ay) * (wx - bx)) < 0
                return sysm.circular_velocity(bx, by, float(sysm.mass[i]), j, clockwise=cw)
        t = self._arrow_time()
        return (wx - bx) / t, (wy - by) / t

    def select(self, body_id: int | None) -> None:
        self.selected_id = body_id
        lb = self.listbox
        lb.selection_clear(0, "end")
        if body_id is not None and body_id in self._list_ids:
            k = self._list_ids.index(body_id)
            lb.selection_set(k)
            lb.see(k)
        self._load_editor(force=True)

    def _on_list_select(self, _e=None) -> None:
        sel = self.listbox.curselection()
        if sel:
            self.selected_id = self._list_ids[sel[0]]
            self._load_editor(force=True)

    def _refresh_body_list(self) -> None:
        lb = self.listbox
        lb.delete(0, "end")
        self._list_ids = []
        for b in self.system.meta:
            extra = "   (fixed)" if b.fixed else ""
            lb.insert("end", f" ●  {b.name}    m = {fmt(b.mass)}{extra}")
            lb.itemconfigure("end", foreground=b.color, selectforeground=b.color)
            self._list_ids.append(b.id)
        if self.selected_id in self._list_ids:
            k = self._list_ids.index(self.selected_id)
            lb.selection_set(k)

    def _load_editor(self, force: bool = False) -> None:
        b = self.system.get_body(self.selected_id) if self.selected_id is not None else None
        if not force:
            focus = self.root.focus_get()
            if focus in self.editor_entries:
                return
        state = ["!disabled"] if b else ["disabled"]
        for e in self.editor_entries:
            e.state(state)
        for btn in self.editor_buttons:
            btn.state(state)
        self.chk_fixed.state(state)
        if b is None:
            for v in self.ed_vars.values():
                v.set("")
            self._editor_loaded = {}
            self.ed_fixed.set(False)
            self.sw_edit.configure(bg=PANEL_2)
            return
        values = {"name": b.name, "mass": f"{b.mass:.8g}", "radius": f"{b.radius:.6g}",
                  "x": f"{b.x:.8g}", "y": f"{b.y:.8g}", "vx": f"{b.vx:.8g}",
                  "vy": f"{b.vy:.8g}", "size": f"{b.size:.3g}"}
        for k, v in values.items():
            self.ed_vars[k].set(v)
        self._editor_loaded = values
        self.ed_fixed.set(b.fixed)
        self.ed_color = b.color
        self.sw_edit.configure(bg=b.color)

    def apply_editor(self) -> None:
        bid = self.selected_id
        if bid is None or self.system.index_of(bid) is None:
            return
        changes = {}
        for key, var in self.ed_vars.items():
            text = var.get().strip()
            if text == self._editor_loaded.get(key):
                continue           # untouched: keep full precision
            if key == "name":
                if text:
                    changes["name"] = text
                continue
            try:
                value = float(text)
            except ValueError:
                self.flash(f"'{text}' is not a valid number for {key}")
                return
            if not math.isfinite(value):
                self.flash(f"'{text}' is not a valid number for {key}")
                return
            if key in ("mass", "radius"):
                value = max(0.0, value)
            elif key == "size":
                value = min(max(value, 1.0), 60.0)
            changes[key] = value
        if changes:
            self.system.update_body(bid, **changes)
            if ("x" in changes or "y" in changes) and bid in self.trails:
                self.trails[bid].clear()
            self._sync()
        self._load_editor(force=True)
        self.canvas.focus_set()

    def _on_fixed_toggled(self) -> None:
        if self.selected_id is not None:
            self.system.update_body(self.selected_id, fixed=self.ed_fixed.get())
            self._sync()

    def _pick_new_color(self) -> None:
        res = colorchooser.askcolor(self.new_color, parent=self.root, title="New body color")
        if res and res[1]:
            self.new_color = res[1]
            self.sw_new.configure(bg=self.new_color)
            self.var_new_random.set(False)

    def _pick_edit_color(self) -> None:
        if self.selected_id is None:
            return
        res = colorchooser.askcolor(self.ed_color, parent=self.root, title="Body color")
        if res and res[1]:
            self.system.update_body(self.selected_id, color=res[1])
            self._sync()

    def circularize_selected(self) -> None:
        sysm = self.system
        bid = self.selected_id
        i = sysm.index_of(bid) if bid is not None else None
        if i is None:
            return
        b = sysm.meta[i]
        if b.fixed:
            self.flash(f"{b.name} is fixed in place - untick 'Fixed' first")
            return
        x, y = map(float, sysm.pos[i])
        j = sysm.strongest_attractor(x, y, exclude_id=bid)
        if j is None:
            self.flash("There is nothing to orbit")
            return
        rx, ry = sysm.pos[i] - sysm.pos[j]
        rvx, rvy = sysm.vel[i] - sysm.vel[j]
        vx, vy = sysm.circular_velocity(x, y, float(sysm.mass[i]), j,
                                        clockwise=(rx * rvy - ry * rvx) < 0)
        sysm.update_body(bid, vx=vx, vy=vy)
        self._sync()
        self._load_editor(force=True)
        self.flash(f"{b.name} is now on a circular orbit around {sysm.meta[j].name}")

    def delete_selected(self) -> None:
        if self.selected_id is not None:
            self.system.remove_body(self.selected_id)
            self.selected_id = None
            self._sync()

    def _follow_selected(self) -> None:
        if self.selected_id is not None:
            self.var_follow.set("selected")

    # ------------------------------------------------------------------
    # option callbacks
    # ------------------------------------------------------------------
    def _update_speed_label(self) -> None:
        self.lbl_speed.configure(text=self._fmt_rate(self._speed()))

    def _update_view_labels(self) -> None:
        self.lbl_trail.configure(text=f"{int(self.var_trail_len.get())} points")
        self.lbl_arrow.configure(text=f"× {10 ** self.var_arrow.get():.2g}")

    def _on_view_option(self) -> None:
        self._grid_key = None
        if not self.var_trails.get():
            self.trails.clear()

    def _on_integrator(self, _e=None) -> None:
        label = self.var_integrator.get()
        for key, text in INTEGRATORS.items():
            if text == label:
                self.system.integrator = key
                self.flash(f"Integrator: {text}", 2.5)
        self.canvas.focus_set()

    def _on_eta(self) -> None:
        eta = 10 ** self.var_eta.get()
        self.system.eta = eta
        self.lbl_eta.configure(text=f"η = {eta:.3g}")

    def _on_merge(self) -> None:
        self.system.merge_collisions = self.var_merge.get()

    def _apply_constants(self) -> None:
        try:
            G = float(self.var_G.get())
            eps = float(self.var_soft.get())
            if not (math.isfinite(G) and math.isfinite(eps)) or eps < 0:
                raise ValueError
        except ValueError:
            self.flash("G and the softening length must be numbers (softening >= 0)")
            return
        self.system.set_constants(G=G, softening=eps)
        self._sync()
        self.flash(f"G = {G:.6g}, softening = {eps:.4g}", 2.5)
        self.canvas.focus_set()

    def _zero_momentum(self) -> None:
        self.system.zero_momentum()
        self._sync()
        self.flash("Total momentum set to zero", 2.0)

    def _recenter(self) -> None:
        self.system.recenter()
        self.trails.clear()
        self._sync()
        self.flash("Center of mass moved to the origin", 2.0)

    def clear_trails(self) -> None:
        self.trails.clear()

    def _to_hex(self, color: str) -> str:
        if isinstance(color, str) and color.startswith("#") and len(color) in (4, 7):
            return color
        r, g, b = self.root.winfo_rgb(color)
        return "#%02x%02x%02x" % (r // 256, g // 256, b // 256)

    def _fmt_time(self, t: float) -> str:
        if self.scenario.time_display == "days":
            if abs(t) < 730:
                return f"{t:,.1f} days"
            return f"{t / 365.25:,.2f} years"
        return f"{t:,.2f}"

    def _fmt_speed(self, v: float) -> str:
        sc = self.scenario
        if sc.length_unit == "AU" and sc.time_unit == "day":
            return f"{v * KM_S_PER_AU_DAY:.3g} km/s"
        return f"{fmt(v)} {sc.velocity_unit}".rstrip()

    def _fmt_rate(self, r: float) -> str:
        if self.scenario.time_display == "days":
            if r >= 365.25 * 0.5:
                return f"{r / 365.25:.3g} years / s"
            return f"{r:.3g} days / s"
        return f"{r:.3g} time units / s"

    def _on_close(self) -> None:
        self._closing = True
        self.root.destroy()

    # ------------------------------------------------------------------
    # preview
    # ------------------------------------------------------------------
    def _update_preview(self) -> None:
        d = self.drag
        if d is None or d["mode"] == "pan" or not self.var_preview.get():
            self.preview = None
            return
        if self.preview_dirty:
            self.preview_dirty = False
            self.preview = self._build_preview(d)
        if self.preview is not None and not self.preview.done:
            self.preview.extend(self.PREVIEW_BUDGET)

    def _build_preview(self, d: dict) -> Preview | None:
        if d["mode"] == "create":
            dragged = math.hypot(d["x1"] - d["x0"], d["y1"] - d["y0"]) * self.scale > 4
            if not (dragged or d["ctrl"]):
                return None
            sys2 = self.system.copy()
            body = self._body_from_drag(d)
            bid = sys2.add_body(body)
            color = body.color
        else:
            if not d.get("active"):
                return None
            sys2 = self.system.copy()
            bid = d["id"]
            i = sys2.index_of(bid)
            if i is None:
                return None
            color = sys2.meta[i].color
        sys2.integrator = "leapfrog"
        sys2.eta = min(self.system.eta, 0.06)
        period = sys2.orbit_period(bid)
        base = self.scenario.preview_time
        horizon = min(1.02 * period, 10 * base) if period else base
        return Preview(sys2, bid, horizon, 2 * self.ui / self.scale, color)

    # ------------------------------------------------------------------
    # drawing
    # ------------------------------------------------------------------
    def _create_static_items(self) -> None:
        c = self.canvas
        ui = self.ui
        self.o_com = [c.create_line(0, 0, 0, 0, fill="#c8d0dc", width=max(1, round(ui)), tags=("overlay",))
                      for _ in range(2)]
        self.o_sel = c.create_oval(0, 0, 0, 0, outline="#ffffff", width=max(1, round(1.2 * ui)),
                                   dash=(3, 3), tags=("overlay",))
        self.o_path = c.create_line(0, 0, 0, 0, fill="#ffffff", width=max(1, round(1.3 * ui)),
                                    dash=(5, 4), tags=("preview",))
        self.o_ghost = c.create_oval(0, 0, 0, 0, fill="", outline="#ffffff", width=max(1, round(ui)),
                                     tags=("overlay",))
        self.o_arrow = c.create_line(0, 0, 0, 0, fill="#ffffff", width=max(1, round(1.5 * ui)),
                                     arrow="last", arrowshape=(9 * ui, 11 * ui, 4 * ui),
                                     tags=("overlay",))
        self.o_text = c.create_text(0, 0, text="", fill="#e8edf5", anchor="nw", font=self.f_ui,
                                    tags=("overlay",))
        self.o_crash = c.create_text(0, 0, text="✕", fill=WARN, font=self.f_big, tags=("overlay",))
        self.o_hud = c.create_text(14 * ui, 12 * ui, text="", fill=HUD, anchor="nw",
                                   font=self.f_hud, tags=("overlay",))
        self.o_state = c.create_text(0, 12 * ui, text="", fill=WARN, anchor="ne",
                                     font=self.f_big, tags=("overlay",))
        self.o_bar = c.create_line(0, 0, 0, 0, fill=MUTED, width=max(1, round(ui)), tags=("overlay",))
        self.o_bar_text = c.create_text(0, 0, text="", fill=MUTED, anchor="sw", font=self.f_small,
                                        tags=("overlay",))
        for item in (self.o_com + [self.o_sel, self.o_path, self.o_ghost, self.o_arrow,
                                   self.o_text, self.o_crash, self.o_bar, self.o_bar_text]):
            self._show(item, False)

    def _show(self, item: int, visible: bool) -> None:
        if self._vis.get(item) != visible:
            self._vis[item] = visible
            self.canvas.itemconfigure(item, state="normal" if visible else "hidden")

    def _create_body_items(self, b: Body) -> dict:
        c = self.canvas
        ui = self.ui
        hollow = b.group != 0
        tw = 1 if ui < 1.75 else 2
        dash = (4, 3) if hollow else ()
        it = {
            "trail": [c.create_line(0, 0, 0, 0, fill=blend(BG, b.color, f), width=tw, dash=dash,
                                    tags=("trail",)) for f in TRAIL_SHADES],
            "glow2": c.create_oval(0, 0, 0, 0, fill="" if hollow else blend(BG, b.color, 0.10),
                                   outline="", tags=("glow",)),
            "glow1": c.create_oval(0, 0, 0, 0, fill="" if hollow else blend(BG, b.color, 0.24),
                                   outline="", tags=("glow",)),
            "vec": c.create_line(0, 0, 0, 0, fill=blend(b.color, "#ffffff", 0.35),
                                 width=max(1, round(1.2 * ui)), arrow="last",
                                 arrowshape=(7 * ui, 9 * ui, 3 * ui), tags=("vector",)),
            "body": c.create_oval(0, 0, 0, 0, fill="" if hollow else b.color,
                                  outline=b.color if hollow else blend(b.color, "#ffffff", 0.3),
                                  width=max(1, round((1.6 if hollow else 0.8) * ui)),
                                  tags=("body",)),
            "label": c.create_text(0, 0, text=b.name, fill=LABEL, anchor="sw", font=self.f_label,
                                   tags=("label",)),
            "color": b.color,
            "name": b.name,
        }
        for item in self._body_item_ids(it):
            self._vis[item] = True
        return it

    @staticmethod
    def _body_item_ids(it: dict) -> list[int]:
        return it["trail"] + [it["glow2"], it["glow1"], it["vec"], it["body"], it["label"]]

    def _restyle_body_items(self, it: dict, b: Body) -> None:
        c = self.canvas
        hollow = b.group != 0
        for item, f in zip(it["trail"], TRAIL_SHADES):
            c.itemconfigure(item, fill=blend(BG, b.color, f))
        if not hollow:
            c.itemconfigure(it["glow2"], fill=blend(BG, b.color, 0.10))
            c.itemconfigure(it["glow1"], fill=blend(BG, b.color, 0.24))
            c.itemconfigure(it["body"], fill=b.color, outline=blend(b.color, "#ffffff", 0.3))
        else:
            c.itemconfigure(it["body"], outline=b.color)
        c.itemconfigure(it["vec"], fill=blend(b.color, "#ffffff", 0.35))
        c.itemconfigure(it["label"], text=b.name)
        it["color"], it["name"] = b.color, b.name

    def _restack(self) -> None:
        c = self.canvas
        for tag in ("glow", "preview", "vector", "body", "label", "overlay"):
            c.tag_raise(tag)
        c.tag_lower("trail")
        c.tag_lower("grid")

    def _render(self) -> None:
        self._render_grid()
        self._render_bodies()
        self._render_overlays()
        self._render_hud()

    def _render_grid(self) -> None:
        c = self.canvas
        show = self.var_grid.get()
        key = (self.cx, self.cy, self.scale, self.W, self.H, show)
        if key == self._grid_key:
            return
        self._grid_key = key
        c.delete("grid")
        if not show:
            self._show(self.o_bar, False)
            self._show(self.o_bar_text, False)
            return
        W, H, s, ui = self.W, self.H, self.scale, self.ui
        step = nice_step(110 * ui / s)
        x0 = math.floor((self.cx - W / 2 / s) / step)
        x1 = math.ceil((self.cx + W / 2 / s) / step)
        y0 = math.floor((self.cy - H / 2 / s) / step)
        y1 = math.ceil((self.cy + H / 2 / s) / step)
        if (x1 - x0) + (y1 - y0) < 400:
            for k in range(x0, x1 + 1):
                sx = W / 2 + (k * step - self.cx) * s
                c.create_line(sx, 0, sx, H, fill=AXIS if k == 0 else GRID, tags=("grid",))
            for k in range(y0, y1 + 1):
                sy = H / 2 - (k * step - self.cy) * s
                c.create_line(0, sy, W, sy, fill=AXIS if k == 0 else GRID, tags=("grid",))
        c.tag_lower("grid")
        # scale bar
        bx, by = 16 * ui, H - 14 * ui
        px = step * s
        c.coords(self.o_bar, bx, by - 4 * ui, bx, by, bx + px, by, bx + px, by - 4 * ui)
        unit = self.scenario.length_unit
        c.coords(self.o_bar_text, bx, by - 5 * ui)
        c.itemconfigure(self.o_bar_text, text=f"{step:g} {unit}".strip())
        self._show(self.o_bar, True)
        self._show(self.o_bar_text, True)

    def _render_bodies(self) -> None:
        c = self.canvas
        sysm = self.system
        W, H, s, ui = self.W, self.H, self.scale, self.ui
        show_tr = self.var_trails.get()
        show_vec = self.var_vectors.get()
        show_lab = self.var_labels.get()
        limit = int(self.var_trail_len.get())
        arrow_t = self._arrow_time()
        created = False
        scr = self._to_screen_arr(sysm.pos) if sysm.n else None
        crowded = self._crowded_labels(scr) if show_lab and sysm.n > 1 else ()
        for i, b in enumerate(sysm.meta):
            it = self.items.get(b.id)
            if it is None:
                it = self.items[b.id] = self._create_body_items(b)
                created = True
            elif it["color"] != b.color or it["name"] != b.name:
                self._restyle_body_items(it, b)
            x, y = float(scr[i, 0]), float(scr[i, 1])
            r = max(b.radius * s, b.size * ui)
            on = -r - 40 < x < W + r + 40 and -r - 40 < y < H + r + 40
            # body; very small ones are plain dots (keeps star fields fast), and
            # the halo of a big disc stays a narrow rim
            glow = on and b.size >= GLOW_MIN_SIZE
            halo = min(r, GLOW_MAX_PX * ui)
            for key, k in (("glow2", 2.2), ("glow1", 1.5), ("body", 1.0)):
                item = it[key]
                vis = glow if k > 1 else on
                if vis:
                    g = r + halo * (k - 1) + (2 * ui if k > 1 else 0)
                    c.coords(item, x - g, y - g, x + g, y + g)
                self._show(item, vis)
            # label
            lab = on and show_lab and b.show_label and i not in crowded
            if lab:
                c.coords(it["label"], x + r * 0.75 + 3 * ui, y - r * 0.75)
            self._show(it["label"], lab)
            # velocity vector
            vis_vec = False
            if show_vec and on and not b.fixed:
                ex = x + float(sysm.vel[i, 0]) * arrow_t * s
                ey = y - float(sysm.vel[i, 1]) * arrow_t * s
                if (ex - x) ** 2 + (ey - y) ** 2 > (r + 3 * ui) ** 2:
                    c.coords(it["vec"], x, y, ex, ey)
                    vis_vec = True
            self._show(it["vec"], vis_vec)
            # trail
            segs = it["trail"]
            tr = self.trails.get(b.id) if show_tr else None
            pts = tr.recent(limit) if tr is not None else None
            if pts is None:
                for item in segs:
                    self._show(item, False)
                continue
            path = np.vstack([self._to_screen_arr(pts), scr[i:i + 1]])
            k = len(path)
            bounds = np.linspace(0, k - 1, len(segs) + 1).round().astype(int)
            for j, item in enumerate(segs):
                a, e = int(bounds[j]), int(bounds[j + 1])
                if e - a >= 1:
                    c.coords(item, path[a:e + 1].ravel().tolist())
                    self._show(item, True)
                else:
                    self._show(item, False)
        if created:
            self._restack()

    def _crowded_labels(self, scr: np.ndarray) -> set[int]:
        """Indices of bodies whose name would sit on top of a heavier body's name."""
        idx = np.flatnonzero([b.show_label for b in self.system.meta])
        if len(idx) > 300:
            return set()
        pts = scr[idx]
        order = np.argsort(-self.system.mass[idx], kind="stable")
        d2 = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
        near = d2 < (14 * self.ui) ** 2
        hidden: set[int] = set()
        shown: list[int] = []
        for k in order:
            k = int(k)
            if shown and near[k, shown].any():
                hidden.add(int(idx[k]))
            else:
                shown.append(k)
        return hidden

    def _render_overlays(self) -> None:
        c = self.canvas
        sysm = self.system
        ui, s = self.ui, self.scale
        # selection ring
        i = sysm.index_of(self.selected_id) if self.selected_id is not None else None
        if i is not None:
            b = sysm.meta[i]
            x, y = self._to_screen(*sysm.pos[i])
            r = max(b.radius * s, b.size * ui) + 5 * ui
            c.coords(self.o_sel, x - r, y - r, x + r, y + r)
        self._show(self.o_sel, i is not None)
        # center of mass
        if self.var_com.get() and sysm.n > 1:
            x, y = self._to_screen(*sysm.center_of_mass())
            k = 7 * ui
            c.coords(self.o_com[0], x - k, y, x + k, y)
            c.coords(self.o_com[1], x, y - k, x, y + k)
            self._show(self.o_com[0], True)
            self._show(self.o_com[1], True)
        else:
            self._show(self.o_com[0], False)
            self._show(self.o_com[1], False)
        # predicted path
        pv = self.preview
        if pv is not None and len(pv.points) >= 4:
            path = self._to_screen_arr(np.asarray(pv.points).reshape(-1, 2))
            c.coords(self.o_path, path.ravel().tolist())
            c.itemconfigure(self.o_path, fill=blend(pv.color, "#ffffff", 0.25))
            self._show(self.o_path, True)
        else:
            self._show(self.o_path, False)
        if pv is not None and pv.crash is not None:
            c.coords(self.o_crash, *self._to_screen(*pv.crash))
            self._show(self.o_crash, True)
        else:
            self._show(self.o_crash, False)
        # drag feedback
        d = self.drag
        ghost = arrow = text = False
        if d is not None and d["mode"] == "create":
            mass = max(0.0, self._parse(self.var_new_mass, self.scenario.new_mass))
            vx, vy, j = self._drag_velocity(d, mass)
            x0, y0 = self._to_screen(d["x0"], d["y0"])
            r = self._auto_size(mass) * ui
            c.coords(self.o_ghost, x0 - r, y0 - r, x0 + r, y0 + r)
            c.itemconfigure(self.o_ghost, outline=d["color"])
            ghost = True
            arrow = self._place_arrow(x0, y0, vx, vy)
            speed = math.hypot(vx, vy)
            msg = f"v = {self._fmt_speed(speed)}"
            if j is not None:
                msg = f"circular orbit around {sysm.meta[j].name}\n{msg}"
            elif speed == 0:
                msg = "drag to give it a velocity\nhold Ctrl for a circular orbit"
            text = self._place_text(msg, d["mx"], d["my"])
        elif d is not None and d["mode"] == "velocity" and d["active"]:
            k = sysm.index_of(d["id"])
            if k is not None:
                x0, y0 = self._to_screen(*sysm.pos[k])
                vx, vy = map(float, sysm.vel[k])
                arrow = self._place_arrow(x0, y0, vx, vy)
                text = self._place_text(f"v = {self._fmt_speed(math.hypot(vx, vy))}",
                                        d["mx"], d["my"])
        self._show(self.o_ghost, ghost)
        self._show(self.o_arrow, arrow)
        self._show(self.o_text, text)

    def _place_arrow(self, x0: float, y0: float, vx: float, vy: float) -> bool:
        t = self._arrow_time() * self.scale
        x1, y1 = x0 + vx * t, y0 - vy * t
        if math.hypot(x1 - x0, y1 - y0) < 2:
            return False
        self.canvas.coords(self.o_arrow, x0, y0, x1, y1)
        return True

    def _place_text(self, msg: str, x: float, y: float) -> bool:
        self.canvas.coords(self.o_text, x + 16 * self.ui, y + 12 * self.ui)
        self.canvas.itemconfigure(self.o_text, text=msg)
        return True

    def _render_hud(self) -> None:
        sysm = self.system
        lines = [self.scenario.name,
                 f"time    {self._fmt_time(sysm.time)}",
                 f"bodies  {sysm.n}",
                 f"energy drift  {self.drift:+.1e}"]
        i = sysm.index_of(self.selected_id) if self.selected_id is not None else None
        if i is not None:
            speed = math.hypot(float(sysm.vel[i, 0]), float(sysm.vel[i, 1]))
            lines += ["", f"selected {sysm.meta[i].name}", f"speed    {self._fmt_speed(speed)}"]
        target = self._speed()
        if self.running and self.sim_rate and self.sim_rate < 0.8 * target:
            lines.append(f"slowed down to {self._fmt_rate(self.sim_rate)} (CPU limit)")
        self.canvas.itemconfigure(self.o_hud, text="\n".join(lines))
        frozen = self.drag is not None and self.drag["mode"] != "pan"
        if self.running and frozen:
            state = "EDITING - time is frozen"
        elif not self.running:
            state = "PAUSED  (Space to run)"
        else:
            state = ""
        self.canvas.coords(self.o_state, self.W - 14 * self.ui, 12 * self.ui)
        self.canvas.itemconfigure(self.o_state, text=state)


def run() -> None:
    import sys
    timer_set = False
    if sys.platform == "win32":
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)    # crisp text on HiDPI
        except Exception:
            pass
        try:
            # 1 ms timer resolution, otherwise Tk's after() rounds to 15.6 ms
            timer_set = ctypes.windll.winmm.timeBeginPeriod(1) == 0
        except Exception:
            pass
    try:
        root = tk.Tk()
        GravityApp(root)
        root.mainloop()
    finally:
        if timer_set:
            ctypes.windll.winmm.timeEndPeriod(1)
