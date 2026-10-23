"""Declared region maps for the main MoST scenario (M1).

Two candidate rules, both fixed before any learning run and derived only from
the road network:

* ``road_class``: a vehicle's region is the scene class of the road it is on
  (motorway/trunk -> highway; primary/secondary/tertiary -> city street;
  residential/living street/service/unclassified -> residential). Junction
  interiors and non-road edges keep the vehicle's previous region.
* ``grid``: the map is cut into square cells; each cell takes the scene class
  with the largest drivable lane length inside it, and empty cells take the
  label of the nearest labelled cell. Regions are then spatially contiguous.

The scene names match BDD100K ``scene`` tags so that a region can be mapped to
a declared observation pool. Region identity never depends on RSUs.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections import Counter, deque
from pathlib import Path

HIGHWAY, CITY, RESIDENTIAL = "highway", "city street", "residential"


def road_class(edge_type: str) -> str | None:
    kind = edge_type.removeprefix("highway.")
    # drop _tunnel / _bridge / _link (MoST) and .bridge / .tunnel (LuST) suffixes
    base = kind.split(".")[0].split("_")[0]
    if not edge_type.startswith("highway."):
        return None
    if base in ("motorway", "trunk"):
        return HIGHWAY
    if base in ("primary", "secondary", "tertiary"):
        return CITY
    if base in ("residential", "living", "service", "unclassified"):
        return RESIDENTIAL
    return None                       # pedestrian, steps, footway, cycleway ...


def _lane_points(shape: str) -> list[tuple[float, float]]:
    return [tuple(map(float, point.split(",")[:2])) for point in shape.split()]


def load_network(net_file: Path) -> tuple[dict[str, str], list[tuple[str, list]]]:
    """Return edge->class for classified edges and their first-lane shapes."""
    classes: dict[str, str] = {}
    shapes: list[tuple[str, list]] = []
    for _, element in ET.iterparse(net_file, events=("end",)):
        if element.tag == "edge" and element.get("function") != "internal":
            label = road_class(element.get("type", ""))
            lanes = element.findall("lane")
            if label and lanes:
                classes[element.get("id")] = label
                shapes.append((label, _lane_points(lanes[0].get("shape", ""))))
            element.clear()
    if not classes:
        raise ValueError("No classified road edges in network")
    return classes, shapes


class RoadClassAssigner:
    """Stateful per vehicle: junction interiors keep the previous region."""

    def __init__(self, classes: dict[str, str]):
        self.classes = classes
        self.last: dict[str, str] = {}
        self.unresolved = 0

    def __call__(self, row: dict) -> str:
        label = self.classes.get(row["road_id"])
        if label is None:
            label = self.last.get(row["vehicle_id"])
            if label is None:
                # First sample on an unclassified/internal edge: no history yet.
                self.unresolved += 1
                label = "unresolved"
        self.last[row["vehicle_id"]] = label
        return label

    rule_text = "road_class: motorway/trunk=highway; primary/secondary/tertiary=city street; residential/living/service/unclassified=residential; internal/other edges keep previous"


class GridAssigner:
    def __init__(self, shapes: list[tuple[str, list]], cell_m: float,
                 sample_m: float = 5.0):
        if cell_m <= 0 or sample_m <= 0:
            raise ValueError("cell_m and sample_m must be positive")
        self.cell_m = cell_m
        weight: dict[tuple[int, int], Counter] = {}
        for label, points in shapes:
            for (xa, ya), (xb, yb) in zip(points, points[1:]):
                length = math.hypot(xb - xa, yb - ya)
                steps = max(1, int(length / sample_m))
                for k in range(steps):
                    t = (k + 0.5) / steps
                    cell = self.cell(xa + t * (xb - xa), ya + t * (yb - ya))
                    weight.setdefault(cell, Counter())[label] += length / steps
        # Deterministic tie-break: larger length, then label name.
        self.labels = {cell: min(c.items(), key=lambda kv: (-kv[1], kv[0]))[0]
                       for cell, c in weight.items()}
        self.filled = 0

    def cell(self, x: float, y: float) -> tuple[int, int]:
        return (math.floor(x / self.cell_m), math.floor(y / self.cell_m))

    def label_of(self, cell: tuple[int, int]) -> str:
        if cell in self.labels:
            return self.labels[cell]
        # Breadth-first search for the nearest labelled cell (Chebyshev rings),
        # deterministic order; cache the answer.
        seen = {cell}
        queue = deque([cell])
        while queue:
            current = queue.popleft()
            if current in self.labels:
                self.labels[cell] = self.labels[current]
                self.filled += 1
                return self.labels[cell]
            cx, cy = current
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                neighbour = (cx + dx, cy + dy)
                if neighbour not in seen:
                    seen.add(neighbour)
                    queue.append(neighbour)
        raise ValueError("Grid has no labelled cells")

    def __call__(self, row: dict) -> str:
        return self.label_of(self.cell(row["x_m"], row["y_m"]))

    @property
    def rule_text(self) -> str:
        return (f"grid: {self.cell_m:g} m cells labelled by largest classified "
                f"lane length; empty cells take nearest labelled cell")
