"""Interactive grid map editor for the robot navigation controller.

Run with:
    python create_maps.py
"""

from __future__ import annotations

import json
import re
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk


MAPS_DIR = Path(__file__).resolve().parent / "maps"

MIN_MAP_SIZE = 2
MAX_MAP_SIZE = 80
DEFAULT_WIDTH = 10
DEFAULT_HEIGHT = 10
DEFAULT_MAX_STEPS = 200

CELL_MIN = 12
CELL_MAX = 38
MAX_CANVAS_WIDTH = 900
MAX_CANVAS_HEIGHT = 680

FREE_COLOR = "#ffffff"
GRID_COLOR = "#d0d7de"
WALL_COLOR = "#24292f"
START_COLOR = "#2da44e"
GOAL_COLOR = "#cf222e"
TEXT_COLOR = "#ffffff"


def clean_save_name(value: str) -> str:
    stem = re.sub(r"\.json$", "", value.strip(), flags=re.IGNORECASE)
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    return stem or "custom_map"


class MapEditor:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Robot Navigation Map Editor")

        self.width = DEFAULT_WIDTH
        self.height = DEFAULT_HEIGHT
        self.max_steps = DEFAULT_MAX_STEPS
        self.start = (0, 0)
        self.goal = (DEFAULT_WIDTH - 1, DEFAULT_HEIGHT - 1)
        self.obstacles = set()
        self.cell_size = CELL_MAX
        self.last_dragged_cell = None

        self.mode_var = tk.StringVar(value="add")
        self.name_var = tk.StringVar(value="custom_map")
        self.width_var = tk.IntVar(value=self.width)
        self.height_var = tk.IntVar(value=self.height)
        self.max_steps_var = tk.IntVar(value=self.max_steps)
        self.start_x_var = tk.IntVar(value=self.start[0])
        self.start_y_var = tk.IntVar(value=self.start[1])
        self.goal_x_var = tk.IntVar(value=self.goal[0])
        self.goal_y_var = tk.IntVar(value=self.goal[1])
        self.status_var = tk.StringVar(value="Ready.")

        self.point_spins = []
        self._build_ui()
        self._configure_point_ranges()
        self._redraw()

    def _build_ui(self) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        main = ttk.Frame(self.root, padding=10)
        main.grid(row=0, column=0, sticky="nsew")
        main.columnconfigure(1, weight=1)
        main.rowconfigure(0, weight=1)

        sidebar = ttk.Frame(main)
        sidebar.grid(row=0, column=0, sticky="ns", padx=(0, 10))

        map_frame = ttk.LabelFrame(sidebar, text="Map")
        map_frame.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self._spin_row(map_frame, "Width", self.width_var, 0, MIN_MAP_SIZE, MAX_MAP_SIZE)
        self._spin_row(map_frame, "Height", self.height_var, 1, MIN_MAP_SIZE, MAX_MAP_SIZE)
        self._spin_row(map_frame, "Max steps", self.max_steps_var, 2, 1, 10000)
        ttk.Button(map_frame, text="Apply Size", command=self.apply_size).grid(
            row=3, column=0, columnspan=2, sticky="ew", padx=8, pady=(6, 8)
        )

        pointer_frame = ttk.LabelFrame(sidebar, text="Pointer")
        pointer_frame.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        ttk.Radiobutton(pointer_frame, text="Add wall", variable=self.mode_var, value="add").grid(
            row=0, column=0, sticky="w", padx=8, pady=(6, 2)
        )
        ttk.Radiobutton(pointer_frame, text="Delete wall", variable=self.mode_var, value="delete").grid(
            row=1, column=0, sticky="w", padx=8, pady=(0, 8)
        )

        points_frame = ttk.LabelFrame(sidebar, text="Start / End")
        points_frame.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        self.point_spins.extend(
            [
                self._spin_row(points_frame, "Start X", self.start_x_var, 0, 0, self.width - 1),
                self._spin_row(points_frame, "Start Y", self.start_y_var, 1, 0, self.height - 1),
                self._spin_row(points_frame, "End X", self.goal_x_var, 2, 0, self.width - 1),
                self._spin_row(points_frame, "End Y", self.goal_y_var, 3, 0, self.height - 1),
            ]
        )
        ttk.Button(points_frame, text="Apply Points", command=self.apply_points).grid(
            row=4, column=0, columnspan=2, sticky="ew", padx=8, pady=(6, 8)
        )

        save_frame = ttk.LabelFrame(sidebar, text="Save")
        save_frame.grid(row=3, column=0, sticky="ew")
        ttk.Label(save_frame, text="Name").grid(row=0, column=0, sticky="w", padx=8, pady=(8, 2))
        ttk.Entry(save_frame, textvariable=self.name_var, width=24).grid(
            row=1, column=0, sticky="ew", padx=8, pady=(0, 8)
        )
        ttk.Button(save_frame, text="Save JSON", command=self.save_map).grid(
            row=2, column=0, sticky="ew", padx=8, pady=(0, 6)
        )
        ttk.Button(save_frame, text="Wipe Map", command=self.wipe_map).grid(
            row=3, column=0, sticky="ew", padx=8, pady=(0, 8)
        )

        canvas_frame = ttk.Frame(main)
        canvas_frame.grid(row=0, column=1, sticky="nsew")
        canvas_frame.columnconfigure(0, weight=1)
        canvas_frame.rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(canvas_frame, background="#f6f8fa", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        x_scroll = ttk.Scrollbar(canvas_frame, orient="horizontal", command=self.canvas.xview)
        y_scroll = ttk.Scrollbar(canvas_frame, orient="vertical", command=self.canvas.yview)
        x_scroll.grid(row=1, column=0, sticky="ew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        self.canvas.configure(xscrollcommand=x_scroll.set, yscrollcommand=y_scroll.set)

        status = ttk.Label(main, textvariable=self.status_var, anchor="w")
        status.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(8, 0))

        self.canvas.bind("<Button-1>", self._on_canvas_press)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_release)

    def _spin_row(
        self,
        parent: ttk.Frame,
        label: str,
        variable: tk.IntVar,
        row: int,
        minimum: int,
        maximum: int,
    ) -> ttk.Spinbox:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=8, pady=2)
        spin = ttk.Spinbox(parent, from_=minimum, to=maximum, textvariable=variable, width=7)
        spin.grid(row=row, column=1, sticky="ew", padx=(4, 8), pady=2)
        parent.columnconfigure(1, weight=1)
        return spin

    def _read_int(self, variable: tk.IntVar, label: str, minimum: int, maximum: int) -> int:
        try:
            value = int(variable.get())
        except (tk.TclError, ValueError) as exc:
            raise ValueError(f"{label} must be an integer.") from exc
        if value < minimum or value > maximum:
            raise ValueError(f"{label} must be between {minimum} and {maximum}.")
        return value

    def _in_bounds(self, cell: tuple[int, int]) -> bool:
        x, y = cell
        return 0 <= x < self.width and 0 <= y < self.height

    def _configure_point_ranges(self) -> None:
        ranges = [
            (self.point_spins[0], 0, self.width - 1),
            (self.point_spins[1], 0, self.height - 1),
            (self.point_spins[2], 0, self.width - 1),
            (self.point_spins[3], 0, self.height - 1),
        ]
        for spin, minimum, maximum in ranges:
            spin.configure(from_=minimum, to=maximum)

    def _sync_point_vars(self) -> None:
        self.start_x_var.set(self.start[0])
        self.start_y_var.set(self.start[1])
        self.goal_x_var.set(self.goal[0])
        self.goal_y_var.set(self.goal[1])

    def _default_goal(self) -> tuple[int, int]:
        candidate = (self.width - 1, self.height - 1)
        if candidate != self.start:
            return candidate
        return (0, self.height - 1)

    def apply_size(self, silent: bool = False, sync_points: bool = True) -> bool:
        try:
            width = self._read_int(self.width_var, "Width", MIN_MAP_SIZE, MAX_MAP_SIZE)
            height = self._read_int(self.height_var, "Height", MIN_MAP_SIZE, MAX_MAP_SIZE)
            max_steps = self._read_int(self.max_steps_var, "Max steps", 1, 10000)
        except ValueError as exc:
            if not silent:
                messagebox.showerror("Invalid map size", str(exc))
            return False

        self.width = width
        self.height = height
        self.max_steps = max_steps

        self.start = (
            min(max(self.start[0], 0), self.width - 1),
            min(max(self.start[1], 0), self.height - 1),
        )
        self.goal = (
            min(max(self.goal[0], 0), self.width - 1),
            min(max(self.goal[1], 0), self.height - 1),
        )
        if self.goal == self.start:
            self.goal = self._default_goal()

        self.obstacles = {
            cell for cell in self.obstacles if self._in_bounds(cell) and cell not in {self.start, self.goal}
        }
        if sync_points:
            self._sync_point_vars()
        self._configure_point_ranges()
        self._redraw()
        if not silent:
            self.status_var.set(f"Map size set to {self.width} x {self.height}.")
        return True

    def apply_points(self, silent: bool = False) -> bool:
        try:
            start = (
                self._read_int(self.start_x_var, "Start X", 0, self.width - 1),
                self._read_int(self.start_y_var, "Start Y", 0, self.height - 1),
            )
            goal = (
                self._read_int(self.goal_x_var, "End X", 0, self.width - 1),
                self._read_int(self.goal_y_var, "End Y", 0, self.height - 1),
            )
        except ValueError as exc:
            if not silent:
                messagebox.showerror("Invalid start/end", str(exc))
            return False

        if start == goal:
            if not silent:
                messagebox.showerror("Invalid start/end", "Start and end must be different cells.")
            return False

        self.start = start
        self.goal = goal
        self.obstacles.discard(self.start)
        self.obstacles.discard(self.goal)
        self._redraw()
        if not silent:
            self.status_var.set("Start and end points updated.")
        return True

    def wipe_map(self) -> None:
        if not self.obstacles:
            self.status_var.set("Map is already clear.")
            return
        if messagebox.askyesno("Wipe map", "Clear all walls from the current map?"):
            self.obstacles.clear()
            self._redraw()
            self.status_var.set("Walls cleared. Start and end points were kept.")

    def _cell_from_event(self, event: tk.Event) -> tuple[int, int] | None:
        x = int(self.canvas.canvasx(event.x) // self.cell_size)
        y = int(self.canvas.canvasy(event.y) // self.cell_size)
        cell = (x, y)
        return cell if self._in_bounds(cell) else None

    def _on_canvas_press(self, event: tk.Event) -> None:
        self.last_dragged_cell = None
        self._edit_cell(event)

    def _on_canvas_drag(self, event: tk.Event) -> None:
        self._edit_cell(event)

    def _on_canvas_release(self, _event: tk.Event) -> None:
        self.last_dragged_cell = None

    def _edit_cell(self, event: tk.Event) -> None:
        cell = self._cell_from_event(event)
        if cell is None or cell == self.last_dragged_cell:
            return
        self.last_dragged_cell = cell

        if self.mode_var.get() == "add":
            if cell in {self.start, self.goal}:
                self.status_var.set("Start and end cells cannot be walls.")
                return
            self.obstacles.add(cell)
            self.status_var.set(f"Added wall at {cell}.")
        else:
            self.obstacles.discard(cell)
            self.status_var.set(f"Deleted wall at {cell}.")

        self._redraw()

    def _redraw(self) -> None:
        self.cell_size = max(
            CELL_MIN,
            min(CELL_MAX, MAX_CANVAS_WIDTH // self.width, MAX_CANVAS_HEIGHT // self.height),
        )
        full_width = self.width * self.cell_size
        full_height = self.height * self.cell_size
        self.canvas.configure(
            width=min(full_width, MAX_CANVAS_WIDTH),
            height=min(full_height, MAX_CANVAS_HEIGHT),
            scrollregion=(0, 0, full_width, full_height),
        )
        self.canvas.delete("all")

        for y in range(self.height):
            for x in range(self.width):
                cell = (x, y)
                fill = WALL_COLOR if cell in self.obstacles else FREE_COLOR
                if cell == self.start:
                    fill = START_COLOR
                elif cell == self.goal:
                    fill = GOAL_COLOR

                x0 = x * self.cell_size
                y0 = y * self.cell_size
                x1 = x0 + self.cell_size
                y1 = y0 + self.cell_size
                self.canvas.create_rectangle(x0, y0, x1, y1, fill=fill, outline=GRID_COLOR)

                if cell == self.start:
                    self.canvas.create_text(
                        x0 + self.cell_size / 2,
                        y0 + self.cell_size / 2,
                        text="S",
                        fill=TEXT_COLOR,
                        font=("Segoe UI", max(8, self.cell_size // 2), "bold"),
                    )
                elif cell == self.goal:
                    self.canvas.create_text(
                        x0 + self.cell_size / 2,
                        y0 + self.cell_size / 2,
                        text="E",
                        fill=TEXT_COLOR,
                        font=("Segoe UI", max(8, self.cell_size // 2), "bold"),
                    )

    def _map_payload(self, name: str) -> dict[str, object]:
        return {
            "format": "grid_world_map_v1",
            "name": name,
            "width": self.width,
            "height": self.height,
            "start": {"x": self.start[0], "y": self.start[1]},
            "goal": {"x": self.goal[0], "y": self.goal[1]},
            "obstacles": [{"x": x, "y": y} for x, y in sorted(self.obstacles, key=lambda p: (p[1], p[0]))],
            "max_steps": self.max_steps,
        }

    def save_map(self) -> None:
        if not self.apply_size(silent=False, sync_points=False):
            return
        if not self.apply_points(silent=False):
            return

        name = clean_save_name(self.name_var.get())
        self.name_var.set(name)
        path = MAPS_DIR / f"{name}.json"

        if path.exists() and not messagebox.askyesno("Overwrite map", f"{path.name} already exists. Overwrite it?"):
            self.status_var.set("Save cancelled.")
            return

        MAPS_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self._map_payload(name), indent=2) + "\n", encoding="utf-8")
        self.status_var.set(f"Saved {path}.")


def main() -> None:
    root = tk.Tk()
    root.minsize(760, 520)
    MapEditor(root)
    root.mainloop()


if __name__ == "__main__":
    main()
