"""Settings window for the bot GUI.

Lets the user edit thresholds/behavior/recovery values with normal form
fields, and edit spawn tap positions visually by clicking on a screenshot
instead of typing pixel coordinates.
"""

import copy
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

import bot_core
import config_io

SPAWN_LABELS = {
    "dragon_spawns": "Dragon spawns",
    "fixed_earthquake_spawns": "Fixed earthquake spawns",
    "rest_spawn_positions": "Rest of troops spawn",
    "check_builder_tab": "Check builder tab",
    "check_chat": "Check chat",
    "check_super_troops": "Check super troops",
}

MAX_CANVAS_WIDTH = 960
MAX_CANVAS_HEIGHT = 540

THRESHOLD_FIELDS = [
    ("min_earning", "Minimum loot to attack (gold + elixir)", int),
    ("own_gold_limit", "Own gold reserve limit", int),
    ("earthquake_count", "Total earthquake spells per attack", int),
    ("air_defense_conf", "Air defense detection confidence (0-1)", float),
    ("destroyed_home_confidence", "Destroyed % to consider base cleared", float),
]

BEHAVIOR_FIELDS = [
    ("skip_attack_chance", "Chance to skip an attack (0-1)", float),
    ("idle_check_chance", "Chance to do idle checks after battle (0-1)", float),
]

RECOVERY_FIELDS = [
    ("template_max_attempts", "Max retries waiting for a button", int),
    ("template_retry_delay", "Delay between button retries (s)", float),
    ("adb_max_reconnect_attempts", "Max ADB reconnect attempts", int),
    ("adb_reconnect_delay", "Delay between ADB reconnects (s)", float),
]


class SettingsWindow(tk.Toplevel):
    def __init__(self, parent, config, on_save=None):
        super().__init__(parent)
        self.title("Settings")
        self.resizable(False, False)

        self.original_config = config
        self.config = copy.deepcopy(config)
        self.on_save = on_save

        self.fields = {}  # (section, key) -> tk.Variable
        self.points = {key: list(self.config["spawns"].get(key, [])) for key in SPAWN_LABELS}

        self.image = None
        self.tk_image = None
        self.scale = 1.0

        notebook = ttk.Notebook(self)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        general_tab = ttk.Frame(notebook, padding=10)
        spawn_tab = ttk.Frame(notebook, padding=10)
        notebook.add(general_tab, text="General")
        notebook.add(spawn_tab, text="Spawn Positions")

        self._build_general_tab(general_tab)
        self._build_spawn_tab(spawn_tab)

        button_bar = ttk.Frame(self, padding=(10, 0, 10, 10))
        button_bar.pack(fill=tk.X)
        ttk.Button(button_bar, text="Save", command=self._save).pack(side=tk.RIGHT)
        ttk.Button(button_bar, text="Cancel", command=self.destroy).pack(side=tk.RIGHT, padx=5)

    # ------------------------------------------------------------------
    # General tab
    # ------------------------------------------------------------------

    def _build_general_tab(self, parent):
        row = 0

        ttk.Label(parent, text="Device serial (blank = auto-detect)").grid(row=row, column=0, sticky="w", pady=2)
        var = tk.StringVar(value=self.config["device"].get("serial") or "")
        ttk.Entry(parent, textvariable=var, width=30).grid(row=row, column=1, sticky="w", pady=2)
        self.fields[("device", "serial")] = var
        row += 1

        for section, fields, title in (
            ("thresholds", THRESHOLD_FIELDS, "Thresholds"),
            ("behavior", BEHAVIOR_FIELDS, "Behavior"),
            ("recovery", RECOVERY_FIELDS, "Recovery"),
        ):
            ttk.Separator(parent).grid(row=row, column=0, columnspan=2, sticky="ew", pady=8)
            row += 1
            ttk.Label(parent, text=title, font=("Segoe UI", 9, "bold")).grid(row=row, column=0, sticky="w")
            row += 1
            for key, label, _ in fields:
                ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=2)
                var = tk.StringVar(value=str(self.config[section][key]))
                ttk.Entry(parent, textvariable=var, width=12).grid(row=row, column=1, sticky="w", pady=2)
                self.fields[(section, key)] = var
                row += 1

    # ------------------------------------------------------------------
    # Spawn positions tab
    # ------------------------------------------------------------------

    def _build_spawn_tab(self, parent):
        top = ttk.Frame(parent)
        top.pack(fill=tk.X, pady=(0, 5))

        ttk.Label(top, text="Position set:").pack(side=tk.LEFT)
        self.spawn_var = tk.StringVar(value="dragon_spawns")
        combo = ttk.Combobox(
            top, textvariable=self.spawn_var, state="readonly", width=28,
            values=list(SPAWN_LABELS.keys()),
        )
        combo.configure(values=[SPAWN_LABELS[k] for k in SPAWN_LABELS])
        combo.current(0)
        combo.bind("<<ComboboxSelected>>", lambda e: self._on_spawn_set_changed(combo))
        combo.pack(side=tk.LEFT, padx=5)
        self._combo = combo
        self._spawn_keys = list(SPAWN_LABELS.keys())

        ttk.Button(top, text="Load screenshot...", command=self._load_image).pack(side=tk.LEFT, padx=5)
        ttk.Button(top, text="Clear points", command=self._clear_points).pack(side=tk.LEFT, padx=5)

        ttk.Label(
            parent,
            text="Left-click to add a tap position. Right-click a point to remove it.",
        ).pack(anchor="w", pady=(0, 5))

        self.canvas = tk.Canvas(parent, width=MAX_CANVAS_WIDTH, height=MAX_CANVAS_HEIGHT, background="#222")
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self._on_left_click)
        self.canvas.bind("<Button-3>", self._on_right_click)

        self.count_label = ttk.Label(parent, text="")
        self.count_label.pack(anchor="w", pady=(5, 0))

        self.current_key = "dragon_spawns"
        self._load_image(bot_core.BASE_DIR / "screenshot.png")

    def _on_spawn_set_changed(self, combo):
        index = combo.current()
        self.current_key = self._spawn_keys[index]
        self._redraw_points()

    def _load_image(self, path=None):
        if path is None:
            chosen = filedialog.askopenfilename(
                title="Choose a reference screenshot",
                initialdir=bot_core.BASE_DIR,
                filetypes=[("Images", "*.png *.jpg *.jpeg"), ("All files", "*.*")],
            )
            if not chosen:
                return
            path = chosen

        try:
            self.image = Image.open(path)
        except Exception as e:
            messagebox.showerror("Settings", f"Could not load image:\n{e}")
            return

        width, height = self.image.size
        self.scale = min(MAX_CANVAS_WIDTH / width, MAX_CANVAS_HEIGHT / height, 1.0)
        display_size = (int(width * self.scale), int(height * self.scale))
        self.tk_image = ImageTk.PhotoImage(self.image.resize(display_size))

        self.canvas.config(width=display_size[0], height=display_size[1])
        self._redraw_points()

    def _clear_points(self):
        self.points[self.current_key] = []
        self._redraw_points()

    def _on_left_click(self, event):
        if self.image is None:
            return
        orig_x = int(event.x / self.scale)
        orig_y = int(event.y / self.scale)
        self.points[self.current_key].append((orig_x, orig_y))
        self._redraw_points()

    def _on_right_click(self, event):
        points = self.points[self.current_key]
        if not points:
            return
        nearest_index = min(
            range(len(points)),
            key=lambda i: (points[i][0] * self.scale - event.x) ** 2
            + (points[i][1] * self.scale - event.y) ** 2,
        )
        px, py = points[nearest_index]
        if ((px * self.scale - event.x) ** 2 + (py * self.scale - event.y) ** 2) ** 0.5 <= 12:
            del points[nearest_index]
            self._redraw_points()

    def _redraw_points(self):
        self.canvas.delete("all")
        if self.tk_image is not None:
            self.canvas.create_image(0, 0, anchor="nw", image=self.tk_image)

        points = self.points[self.current_key]
        for i, (x, y) in enumerate(points, 1):
            cx, cy = x * self.scale, y * self.scale
            self.canvas.create_oval(cx - 6, cy - 6, cx + 6, cy + 6, fill="yellow", outline="red", width=2)
            self.canvas.create_text(cx, cy - 14, text=str(i), fill="yellow", font=("Segoe UI", 9, "bold"))

        self.count_label.config(
            text=f"{SPAWN_LABELS[self.current_key]}: {len(points)} position(s)"
        )

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    def _save(self):
        try:
            for (section, key), var in self.fields.items():
                if section == "device":
                    value = var.get().strip() or None
                    self.config["device"]["serial"] = value
                    continue
                _, _, caster = next(
                    f for fields in (THRESHOLD_FIELDS, BEHAVIOR_FIELDS, RECOVERY_FIELDS)
                    for f in fields if f[0] == key
                )
                self.config[section][key] = caster(var.get())
        except ValueError as e:
            messagebox.showerror("Settings", f"Invalid value: {e}")
            return

        for key, points in self.points.items():
            self.config["spawns"][key] = list(points)

        config_io.save_config(self.config)

        self.original_config.clear()
        self.original_config.update(self.config)

        if self.on_save:
            self.on_save(self.config)

        self.destroy()
