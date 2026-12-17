#!/usr/bin/env python3
"""
Deterministic 2D/2.5D Procedural Level Generator (WFC + BSP Dungeon)
with Playability Guarantee, Greedy Rectangular Collision Merging,
and Multi-Engine Export (Tiled .tmx, Godot 4 .tscn, NavMesh JSON, PNG preview).
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import random
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image, ImageDraw

# 1-indexed semantic tile IDs (compatible with Tiled TMX firstgid="1")
TILE_WALL = 1
TILE_FLOOR = 2
TILE_CORRIDOR = 3
TILE_WATER = 4
TILE_PILLAR = 5
TILE_DOOR = 6

TILE_NAMES: Dict[int, str] = {
    TILE_WALL: "wall",
    TILE_FLOOR: "floor",
    TILE_CORRIDOR: "corridor",
    TILE_WATER: "water",
    TILE_PILLAR: "pillar",
    TILE_DOOR: "door",
}

ALL_TILES: Tuple[int, ...] = (
    TILE_WALL,
    TILE_FLOOR,
    TILE_CORRIDOR,
    TILE_WATER,
    TILE_PILLAR,
    TILE_DOOR,
)

WALKABLE_TILES: Set[int] = {TILE_FLOOR, TILE_CORRIDOR, TILE_DOOR}
SOLID_TILES: Set[int] = {TILE_WALL, TILE_PILLAR}

# WFC weights and symmetric 4-neighbor adjacency rules
WFC_WEIGHTS: Dict[int, float] = {
    TILE_WALL: 3.1,
    TILE_FLOOR: 4.6,
    TILE_CORRIDOR: 2.1,
    TILE_WATER: 0.85,
    TILE_PILLAR: 0.45,
    TILE_DOOR: 0.55,
}

WFC_ADJACENCY: Dict[int, Set[int]] = {
    TILE_WALL: {TILE_WALL, TILE_FLOOR, TILE_CORRIDOR, TILE_WATER, TILE_DOOR},
    TILE_FLOOR: {TILE_WALL, TILE_FLOOR, TILE_CORRIDOR, TILE_WATER, TILE_PILLAR, TILE_DOOR},
    TILE_CORRIDOR: {TILE_WALL, TILE_FLOOR, TILE_CORRIDOR, TILE_DOOR},
    TILE_WATER: {TILE_WALL, TILE_FLOOR, TILE_WATER},
    TILE_PILLAR: {TILE_FLOOR},
    TILE_DOOR: {TILE_WALL, TILE_FLOOR, TILE_CORRIDOR},
}

TILE_COLORS: Dict[int, Tuple[int, int, int]] = {
    TILE_WALL: (37, 42, 52),
    TILE_FLOOR: (216, 210, 197),
    TILE_CORRIDOR: (182, 173, 155),
    TILE_WATER: (56, 134, 168),
    TILE_PILLAR: (76, 84, 100),
    TILE_DOOR: (217, 155, 56),
}


@dataclass(frozen=True)
class CollisionRect:
    x: int
    y: int
    w: int
    h: int
    px_x: int
    px_y: int
    px_w: int
    px_h: int

    def to_dict(self) -> Dict[str, int]:
        return {
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
            "px_x": self.px_x,
            "px_y": self.px_y,
            "px_w": self.px_w,
            "px_h": self.px_h,
        }


# ---------------------------------------------------------------------------
# Wave Function Collapse (Shannon entropy + AC-3 propagation + backtracking)
# ---------------------------------------------------------------------------

def _shannon_entropy(mask: int, weights: Sequence[float], w_log_w: Sequence[float]) -> float:
    sum_w = 0.0
    sum_w_log_w = 0.0
    m = mask
    while m:
        lsb = m & -m
        idx = lsb.bit_length() - 1
        sum_w += weights[idx]
        sum_w_log_w += w_log_w[idx]
        m ^= lsb
    if sum_w <= 0.0:
        return -1.0
    return math.log(sum_w) - (sum_w_log_w / sum_w)


def generate_wfc_grid(width: int, height: int, seed: int) -> Tuple[np.ndarray, Dict[str, int]]:
    """Generate a semantic 2D tile grid using constraint-propagated WFC with backtracking."""
    n_tiles = len(ALL_TILES)
    full_mask = (1 << n_tiles) - 1
    tile_to_idx = {t: i for i, t in enumerate(ALL_TILES)}
    weights = [WFC_WEIGHTS[t] for t in ALL_TILES]
    w_log_w = [w * math.log(w) for w in weights]

    compat_mask = [0] * n_tiles
    for t, allowed in WFC_ADJACENCY.items():
        i = tile_to_idx[t]
        m = 0
        for a in allowed:
            m |= 1 << tile_to_idx[a]
        compat_mask[i] = m

    wall_bit = 1 << tile_to_idx[TILE_WALL]
    floor_bit = 1 << tile_to_idx[TILE_FLOOR]

    def propagate(wave: np.ndarray, queue: deque[Tuple[int, int]]) -> bool:
        while queue:
            cx, cy = queue.popleft()
            cell_mask = int(wave[cy, cx])
            if cell_mask == 0:
                return False
            allowed_neighbors = 0
            m = cell_mask
            while m:
                lsb = m & -m
                idx = lsb.bit_length() - 1
                allowed_neighbors |= compat_mask[idx]
                m ^= lsb

            for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                if 0 <= nx < width and 0 <= ny < height:
                    old_n = int(wave[ny, nx])
                    new_n = old_n & allowed_neighbors
                    if new_n == 0:
                        return False
                    if new_n != old_n:
                        wave[ny, nx] = new_n
                        queue.append((nx, ny))
        return True

    total_backtracks = 0
    restarts = 0

    for attempt in range(16):
        rng = random.Random(seed + attempt * 9973)
        wave = np.full((height, width), full_mask, dtype=np.int32)
        q: deque[Tuple[int, int]] = deque()

        # Lock solid perimeter wall
        for x in range(width):
            wave[0, x] = wall_bit
            wave[height - 1, x] = wall_bit
            q.append((x, 0))
            q.append((x, height - 1))
        for y in range(1, height - 1):
            wave[y, 0] = wall_bit
            wave[y, width - 1] = wall_bit
            q.append((0, y))
            q.append((width - 1, y))

        # Seed a few interior floor anchors to encourage rich traversable structure
        n_anchors = max(2, (width * height) // 180)
        for _ in range(n_anchors):
            ax = rng.randint(2, max(2, width - 3))
            ay = rng.randint(2, max(2, height - 3))
            wave[ay, ax] = floor_bit
            q.append((ax, ay))

        if not propagate(wave, q):
            restarts += 1
            continue

        # Backtracking stack: (wave_snapshot, cell_x, cell_y, remaining_choices)
        stack: List[Tuple[np.ndarray, int, int, List[int]]] = []
        attempt_backtracks = 0
        solved = False

        while True:
            # Find minimum Shannon entropy uncollapsed cell
            best_cell: Optional[Tuple[int, int]] = None
            best_entropy = float("inf")
            contradiction = False

            for y in range(height):
                for x in range(width):
                    m = int(wave[y, x])
                    if m == 0:
                        contradiction = True
                        break
                    if (m & (m - 1)) != 0:
                        ent = _shannon_entropy(m, weights, w_log_w) + rng.uniform(0.0, 1e-6)
                        if ent < best_entropy:
                            best_entropy = ent
                            best_cell = (x, y)
                if contradiction:
                    break

            if not contradiction and best_cell is None:
                solved = True
                break

            if contradiction:
                if not stack or attempt_backtracks >= 256:
                    break
                while stack:
                    snap, bx, by, choices = stack.pop()
                    attempt_backtracks += 1
                    total_backtracks += 1
                    if choices:
                        next_choice = choices.pop()
                        stack.append((snap.copy(), bx, by, choices))
                        wave = snap
                        wave[by, bx] = 1 << next_choice
                        if propagate(wave, deque([(bx, by)])):
                            break
                else:
                    break
                continue

            assert best_cell is not None
            cx, cy = best_cell
            mask = int(wave[cy, cx])
            candidates: List[int] = []
            cand_weights: List[float] = []
            # Count already-collapsed 4-neighbors to encourage coherent walls, rooms, and pools
            neighbor_counts = [0] * n_tiles
            for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                if 0 <= nx < width and 0 <= ny < height:
                    nm = int(wave[ny, nx])
                    if nm != 0 and (nm & (nm - 1)) == 0:
                        neighbor_counts[nm.bit_length() - 1] += 1
            for idx in range(n_tiles):
                if mask & (1 << idx):
                    candidates.append(idx)
                    boost = 1.0 + 1.8 * neighbor_counts[idx]
                    cand_weights.append(weights[idx] * boost)

            # Weighted permutation so backtracking tries highest-likelihood remaining tiles
            ordered: List[int] = []
            rem_c = list(candidates)
            rem_w = list(cand_weights)
            while rem_c:
                chosen = rng.choices(rem_c, weights=rem_w, k=1)[0]
                pos = rem_c.index(chosen)
                ordered.append(chosen)
                rem_c.pop(pos)
                rem_w.pop(pos)

            # Reverse so .pop() yields the primary choice first
            ordered.reverse()
            primary = ordered.pop()
            if ordered:
                stack.append((wave.copy(), cx, cy, ordered))

            wave[cy, cx] = 1 << primary
            if not propagate(wave, deque([(cx, cy)])):
                # Immediately backtrack
                if not stack or attempt_backtracks >= 256:
                    break
                recovered = False
                while stack:
                    snap, bx, by, choices = stack.pop()
                    attempt_backtracks += 1
                    total_backtracks += 1
                    if choices:
                        next_choice = choices.pop()
                        stack.append((snap.copy(), bx, by, choices))
                        wave = snap
                        wave[by, bx] = 1 << next_choice
                        if propagate(wave, deque([(bx, by)])):
                            recovered = True
                            break
                if not recovered:
                    break

        if solved:
            grid = np.zeros((height, width), dtype=np.int32)
            for y in range(height):
                for x in range(width):
                    idx = int(wave[y, x]).bit_length() - 1
                    grid[y, x] = ALL_TILES[idx]
            return grid, {"wfc_backtracks": total_backtracks, "wfc_restarts": restarts}
        restarts += 1

    # Deterministic fallback if extreme dimensions fail all restarts
    grid = np.full((height, width), TILE_WALL, dtype=np.int32)
    grid[1 : height - 1, 1 : width - 1] = TILE_FLOOR
    return grid, {"wfc_backtracks": total_backtracks, "wfc_restarts": restarts}


# ---------------------------------------------------------------------------
# Binary Space Partitioning (BSP) Dungeon Generator
# ---------------------------------------------------------------------------

@dataclass
class _BSPNode:
    x: int
    y: int
    w: int
    h: int
    left: Optional["_BSPNode"] = None
    right: Optional["_BSPNode"] = None
    room: Optional[Tuple[int, int, int, int]] = None  # (rx, ry, rw, rh)

    def get_room(self, rng: random.Random) -> Optional[Tuple[int, int, int, int]]:
        if self.room is not None:
            return self.room
        l_room = self.left.get_room(rng) if self.left else None
        r_room = self.right.get_room(rng) if self.right else None
        if l_room and r_room:
            return l_room if rng.random() < 0.5 else r_room
        return l_room or r_room


def generate_bsp_dungeon(width: int, height: int, seed: int) -> Tuple[np.ndarray, Dict[str, int]]:
    """Generate a BSP dungeon with rooms, L-shaped corridors, doors, pillars, and water accents."""
    rng = random.Random(seed)
    grid = np.full((height, width), TILE_WALL, dtype=np.int32)

    min_leaf = max(6, min(9, min(width, height) // 3))
    root = _BSPNode(1, 1, width - 2, height - 2)

    def split(node: _BSPNode, depth: int) -> None:
        if depth >= 4:
            return
        can_h = node.h >= min_leaf * 2
        can_v = node.w >= min_leaf * 2
        if not can_h and not can_v:
            return
        if can_h and can_v:
            if node.w / node.h >= 1.25:
                split_h = False
            elif node.h / node.w >= 1.25:
                split_h = True
            else:
                split_h = rng.random() < 0.5
        else:
            split_h = can_h

        if split_h:
            cut = rng.randint(min_leaf, node.h - min_leaf)
            node.left = _BSPNode(node.x, node.y, node.w, cut)
            node.right = _BSPNode(node.x, node.y + cut, node.w, node.h - cut)
        else:
            cut = rng.randint(min_leaf, node.w - min_leaf)
            node.left = _BSPNode(node.x, node.y, cut, node.h)
            node.right = _BSPNode(node.x + cut, node.y, node.w - cut, node.h)

        split(node.left, depth + 1)
        split(node.right, depth + 1)

    split(root, 0)

    rooms: List[Tuple[int, int, int, int]] = []

    def carve_rooms(node: _BSPNode) -> None:
        if node.left is None and node.right is None:
            max_rw = max(3, node.w - 2)
            max_rh = max(3, node.h - 2)
            min_rw = min(max_rw, max(3, node.w // 2))
            min_rh = min(max_rh, max(3, node.h // 2))
            rw = rng.randint(min_rw, max_rw)
            rh = rng.randint(min_rh, max_rh)
            rx = node.x + rng.randint(1, max(1, node.w - rw - 1))
            ry = node.y + rng.randint(1, max(1, node.h - rh - 1))
            rx = min(rx, width - 2 - rw + 1)
            ry = min(ry, height - 2 - rh + 1)
            node.room = (rx, ry, rw, rh)
            rooms.append(node.room)
            grid[ry : ry + rh, rx : rx + rw] = TILE_FLOOR

            # Optional interior pillars in larger rooms
            if rw >= 6 and rh >= 6 and rng.random() < 0.65:
                grid[ry + 1, rx + 1] = TILE_PILLAR
                grid[ry + 1, rx + rw - 2] = TILE_PILLAR
                grid[ry + rh - 2, rx + 1] = TILE_PILLAR
                grid[ry + rh - 2, rx + rw - 2] = TILE_PILLAR
            elif rw >= 5 and rh >= 5 and rng.random() < 0.35:
                # Small decorative water basin offset from center
                wx = rx + 1
                wy = ry + 1
                grid[wy : wy + 2, wx : wx + 2] = TILE_WATER
        else:
            if node.left:
                carve_rooms(node.left)
            if node.right:
                carve_rooms(node.right)

    carve_rooms(root)

    def carve_corridor(x0: int, y0: int, x1: int, y1: int) -> None:
        horiz_first = rng.random() < 0.5
        path: List[Tuple[int, int]] = []
        cx, cy = x0, y0
        if horiz_first:
            while cx != x1:
                cx += 1 if x1 > cx else -1
                path.append((cx, cy))
            while cy != y1:
                cy += 1 if y1 > cy else -1
                path.append((cx, cy))
        else:
            while cy != y1:
                cy += 1 if y1 > cy else -1
                path.append((cx, cy))
            while cx != x1:
                cx += 1 if x1 > cx else -1
                path.append((cx, cy))

        prev_tile = int(grid[y0, x0])
        for px, py in path:
            cur = int(grid[py, px])
            if cur == TILE_WALL:
                # Place door when transitioning directly out of a room floor into wall
                if prev_tile == TILE_FLOOR:
                    grid[py, px] = TILE_DOOR
                else:
                    grid[py, px] = TILE_CORRIDOR
            elif cur == TILE_WATER or cur == TILE_PILLAR:
                grid[py, px] = TILE_CORRIDOR
            prev_tile = int(grid[py, px])

    corridors_carved = 0

    def connect(node: _BSPNode) -> None:
        nonlocal corridors_carved
        if node.left is None or node.right is None:
            return
        connect(node.left)
        connect(node.right)
        r1 = node.left.get_room(rng)
        r2 = node.right.get_room(rng)
        if r1 and r2:
            c1 = (r1[0] + r1[2] // 2, r1[1] + r1[3] // 2)
            c2 = (r2[0] + r2[2] // 2, r2[1] + r2[3] // 2)
            carve_corridor(c1[0], c1[1], c2[0], c2[1])
            corridors_carved += 1

    connect(root)

    # Ensure outer border remains solid wall
    grid[0, :] = TILE_WALL
    grid[-1, :] = TILE_WALL
    grid[:, 0] = TILE_WALL
    grid[:, -1] = TILE_WALL

    return grid, {"bsp_rooms": len(rooms), "bsp_corridors": corridors_carved}


# ---------------------------------------------------------------------------
# Playability Guarantee: Connected Components, Spawn/Goal, A* Verification
# ---------------------------------------------------------------------------

def _walkable_mask(grid: np.ndarray) -> np.ndarray:
    return (grid == TILE_FLOOR) | (grid == TILE_CORRIDOR) | (grid == TILE_DOOR)


def _find_components(walkable: np.ndarray) -> List[List[Tuple[int, int]]]:
    h, w = walkable.shape
    visited = np.zeros((h, w), dtype=bool)
    comps: List[List[Tuple[int, int]]] = []
    for y in range(h):
        for x in range(w):
            if walkable[y, x] and not visited[y, x]:
                comp: List[Tuple[int, int]] = []
                q = deque([(x, y)])
                visited[y, x] = True
                while q:
                    cx, cy = q.popleft()
                    comp.append((cx, cy))
                    for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                        if 0 <= nx < w and 0 <= ny < h and walkable[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            q.append((nx, ny))
                comps.append(comp)
    comps.sort(key=len, reverse=True)
    return comps


def _bfs_farthest(walkable: np.ndarray, start: Tuple[int, int]) -> Tuple[Tuple[int, int], int]:
    h, w = walkable.shape
    dist = {start: 0}
    q = deque([start])
    farthest = start
    max_d = 0
    while q:
        cx, cy = q.popleft()
        d = dist[(cx, cy)]
        if d > max_d:
            max_d = d
            farthest = (cx, cy)
        for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
            if 0 <= nx < w and 0 <= ny < h and walkable[ny, nx] and (nx, ny) not in dist:
                dist[(nx, ny)] = d + 1
                q.append((nx, ny))
    return farthest, max_d


def a_star_path(
    walkable: np.ndarray, start: Tuple[int, int], goal: Tuple[int, int]
) -> Optional[List[Tuple[int, int]]]:
    """Shortest 4-connected A* path using Manhattan heuristic."""
    h, w = walkable.shape
    if not walkable[start[1], start[0]] or not walkable[goal[1], goal[0]]:
        return None

    open_heap: List[Tuple[int, int, Tuple[int, int]]] = []
    g_score: Dict[Tuple[int, int], int] = {start: 0}
    came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
    h0 = abs(start[0] - goal[0]) + abs(start[1] - goal[1])
    heapq.heappush(open_heap, (h0, 0, start))
    closed: Set[Tuple[int, int]] = set()

    while open_heap:
        _, g, cur = heapq.heappop(open_heap)
        if cur in closed:
            continue
        if cur == goal:
            path = [cur]
            while cur in came_from:
                cur = came_from[cur]
                path.append(cur)
            path.reverse()
            return path
        closed.add(cur)
        cx, cy = cur
        for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
            if 0 <= nx < w and 0 <= ny < h and walkable[ny, nx]:
                nxt = (nx, ny)
                if nxt in closed:
                    continue
                ng = g + 1
                if ng < g_score.get(nxt, 1 << 30):
                    g_score[nxt] = ng
                    came_from[nxt] = cur
                    f = ng + abs(nx - goal[0]) + abs(ny - goal[1])
                    heapq.heappush(open_heap, (f, ng, nxt))
    return None


def _carve_guaranteed_link(grid: np.ndarray, a: Tuple[int, int], b: Tuple[int, int]) -> None:
    """Carve an L-shaped corridor connecting two points inside the level interior."""
    cx, cy = a
    gx, gy = b
    while cx != gx:
        cx += 1 if gx > cx else -1
        if grid[cy, cx] not in WALKABLE_TILES:
            grid[cy, cx] = TILE_CORRIDOR
    while cy != gy:
        cy += 1 if gy > cy else -1
        if grid[cy, cx] not in WALKABLE_TILES:
            grid[cy, cx] = TILE_CORRIDOR


def ensure_playability(
    grid: np.ndarray,
) -> Tuple[Tuple[int, int], Tuple[int, int], List[Tuple[int, int]], Dict[str, object]]:
    """Guarantee connectivity, place distant spawn/goal, and verify shortest A* path."""
    h, w = grid.shape
    walkable = _walkable_mask(grid)
    comps = _find_components(walkable)
    initial_comp_count = len(comps)
    bridge_carved = False

    # Fallback if map has almost no walkable space
    if not comps or len(comps[0]) < 4:
        cy0, cy1 = max(1, h // 4), min(h - 1, (3 * h) // 4)
        cx0, cx1 = max(1, w // 4), min(w - 1, (3 * w) // 4)
        grid[cy0:cy1, cx0:cx1] = TILE_FLOOR
        bridge_carved = True
        walkable = _walkable_mask(grid)
        comps = _find_components(walkable)

    # Bridge significant secondary walkable islands (size >= 6) into the main component
    main_comp = comps[0]
    for other in comps[1:]:
        if len(other) >= 6:
            # Find closest pair (subsampled for speed)
            sample_a = main_comp[:: max(1, len(main_comp) // 32)]
            sample_b = other[:: max(1, len(other) // 16)]
            best_pair = min(
                ((a, b) for a in sample_a for b in sample_b),
                key=lambda pair: abs(pair[0][0] - pair[1][0]) + abs(pair[0][1] - pair[1][1]),
            )
            _carve_guaranteed_link(grid, best_pair[0], best_pair[1])
            bridge_carved = True

    walkable = _walkable_mask(grid)
    comps = _find_components(walkable)
    main_comp = comps[0]

    # Double-BFS to pick well-separated spawn and goal inside largest walkable component
    seed_pt = main_comp[0]
    spawn, _ = _bfs_farthest(walkable, seed_pt)
    goal, _ = _bfs_farthest(walkable, spawn)
    if spawn == goal and len(main_comp) > 1:
        goal = main_comp[-1]

    path = a_star_path(walkable, spawn, goal)
    if path is None or len(path) < 2:
        _carve_guaranteed_link(grid, spawn, goal)
        bridge_carved = True
        walkable = _walkable_mask(grid)
        path = a_star_path(walkable, spawn, goal)

    assert path is not None and len(path) > 0, "A* path verification failed after carving"
    return spawn, goal, path, {
        "connected_components_initial": initial_comp_count,
        "connected_components_final": len(_find_components(walkable)),
        "bridge_carved": bridge_carved,
        "a_star_reachable": True,
        "path_length": len(path),
    }


# ---------------------------------------------------------------------------
# Greedy Rectangular Collision Merging + Exact Coverage Verification
# ---------------------------------------------------------------------------

def merge_collision_rects(
    grid: np.ndarray, tile_size: int
) -> Tuple[List[CollisionRect], Dict[str, object]]:
    """Merge adjacent solid tiles into minimal axis-aligned bounding boxes with exact coverage check."""
    h, w = grid.shape
    solid = (grid == TILE_WALL) | (grid == TILE_PILLAR)
    visited = np.zeros((h, w), dtype=bool)
    rects: List[CollisionRect] = []

    for y in range(h):
        for x in range(w):
            if solid[y, x] and not visited[y, x]:
                # Expand horizontally
                rw = 1
                while x + rw < w and solid[y, x + rw] and not visited[y, x + rw]:
                    rw += 1
                # Expand vertically while full row slice is solid and unvisited
                rh = 1
                while y + rh < h:
                    row_solid = solid[y + rh, x : x + rw]
                    row_vis = visited[y + rh, x : x + rw]
                    if np.all(row_solid) and not np.any(row_vis):
                        rh += 1
                    else:
                        break
                visited[y : y + rh, x : x + rw] = True
                rects.append(
                    CollisionRect(
                        x=x,
                        y=y,
                        w=rw,
                        h=rh,
                        px_x=x * tile_size,
                        px_y=y * tile_size,
                        px_w=rw * tile_size,
                        px_h=rh * tile_size,
                    )
                )

    # Exact coverage verification: every solid tile covered exactly once, zero walkable overlap
    cov = np.zeros((h, w), dtype=np.int32)
    for r in rects:
        cov[r.y : r.y + r.h, r.x : r.x + r.w] += 1
    coverage_exact = bool(np.array_equal(cov == 1, solid) and np.all(cov <= 1))

    raw_solid_tiles = int(np.sum(solid))
    merged_count = len(rects)
    reduction_pct = (
        round((1.0 - merged_count / raw_solid_tiles) * 100.0, 2) if raw_solid_tiles > 0 else 0.0
    )

    return rects, {
        "raw_solid_tiles": raw_solid_tiles,
        "merged_rect_count": merged_count,
        "collider_reduction_pct": reduction_pct,
        "coverage_exact": coverage_exact,
    }


# ---------------------------------------------------------------------------
# Exporters: Tiled .tmx, Godot 4 .tscn, NavMesh JSON, PNG Minimap Preview
# ---------------------------------------------------------------------------

def export_tmx(
    path: Path,
    grid: np.ndarray,
    tile_size: int,
    rects: Sequence[CollisionRect],
    spawn: Tuple[int, int],
    goal: Tuple[int, int],
) -> None:
    """Export valid Tiled .tmx XML with CSV tile layer, merged Collision objectgroup, and markers."""
    h, w = grid.shape
    next_obj_id = len(rects) + 3

    map_el = ET.Element(
        "map",
        {
            "version": "1.10",
            "tiledversion": "1.10.2",
            "orientation": "orthogonal",
            "renderorder": "right-down",
            "width": str(w),
            "height": str(h),
            "tilewidth": str(tile_size),
            "tileheight": str(tile_size),
            "infinite": "0",
            "nextlayerid": "4",
            "nextobjectid": str(next_obj_id),
        },
    )

    # Embedded semantic tileset (must precede layers per Tiled TMX spec)
    tileset_el = ET.SubElement(
        map_el,
        "tileset",
        {
            "firstgid": "1",
            "name": "semantic_tiles",
            "tilewidth": str(tile_size),
            "tileheight": str(tile_size),
            "tilecount": str(len(ALL_TILES)),
            "columns": str(len(ALL_TILES)),
        },
    )
    for local_id, tid in enumerate(ALL_TILES):
        tile_el = ET.SubElement(
            tileset_el, "tile", {"id": str(local_id), "type": TILE_NAMES[tid]}
        )
        props = ET.SubElement(tile_el, "properties")
        ET.SubElement(
            props,
            "property",
            {
                "name": "walkable",
                "type": "bool",
                "value": "true" if tid in WALKABLE_TILES else "false",
            },
        )
        ET.SubElement(
            props,
            "property",
            {
                "name": "solid",
                "type": "bool",
                "value": "true" if tid in SOLID_TILES else "false",
            },
        )

    # CSV tile layer
    layer_el = ET.SubElement(
        map_el, "layer", {"id": "1", "name": "Ground", "width": str(w), "height": str(h)}
    )
    data_el = ET.SubElement(layer_el, "data", {"encoding": "csv"})
    csv_rows = [",".join(str(int(grid[y, x])) for x in range(w)) for y in range(h)]
    data_el.text = "\n" + ",\n".join(csv_rows) + "\n"

    # Merged collision rectangles
    coll_group = ET.SubElement(map_el, "objectgroup", {"id": "2", "name": "Collision"})
    obj_id = 1
    for idx, r in enumerate(rects):
        ET.SubElement(
            coll_group,
            "object",
            {
                "id": str(obj_id),
                "name": f"collider_{idx}",
                "type": "collision",
                "x": str(r.px_x),
                "y": str(r.px_y),
                "width": str(r.px_w),
                "height": str(r.px_h),
            },
        )
        obj_id += 1

    # Spawn & Goal markers
    marker_group = ET.SubElement(map_el, "objectgroup", {"id": "3", "name": "Markers"})
    for label, pt in (("spawn", spawn), ("goal", goal)):
        m_el = ET.SubElement(
            marker_group,
            "object",
            {
                "id": str(obj_id),
                "name": label,
                "type": label,
                "x": str(pt[0] * tile_size + tile_size // 2),
                "y": str(pt[1] * tile_size + tile_size // 2),
            },
        )
        ET.SubElement(m_el, "point")
        obj_id += 1

    ET.indent(map_el, space="  ")
    tree = ET.ElementTree(map_el)
    tree.write(path, encoding="utf-8", xml_declaration=True)


def export_godot_tscn(
    path: Path,
    grid: np.ndarray,
    tile_size: int,
    rects: Sequence[CollisionRect],
    spawn: Tuple[int, int],
    goal: Tuple[int, int],
) -> None:
    """Export Godot 4 format=3 .tscn with TileMapLayer, merged StaticBody2D colliders, and NavigationRegion2D."""
    h, w = grid.shape
    map_w_px = w * tile_size
    map_h_px = h * tile_size
    # load_steps = sub_resources (rects + 1 NavigationPolygon) + 1
    load_steps = len(rects) + 2

    lines: List[str] = [f'[gd_scene load_steps={load_steps} format=3]', ""]

    for idx, r in enumerate(rects):
        lines.append(f'[sub_resource type="RectangleShape2D" id="RectangleShape2D_{idx}"]')
        lines.append(f"size = Vector2({r.px_w}, {r.px_h})")
        lines.append("")

    # NavigationPolygon stub covering map bounds (ready to bake against StaticBody2D colliders)
    lines.append('[sub_resource type="NavigationPolygon" id="NavigationPolygon_main"]')
    lines.append(
        f"outlines = Array[PackedVector2Array]([PackedVector2Array("
        f"0, 0, {map_w_px}, 0, {map_w_px}, {map_h_px}, 0, {map_h_px})])"
    )
    lines.append("parsed_geometry_type = 1")
    lines.append("source_geometry_mode = 1")
    lines.append('source_geometry_group_name = &"navigation_polygon_source_group"')
    lines.append(f"agent_radius = {max(4.0, tile_size * 0.3):.1f}")
    lines.append("")

    lines.append('[node name="ProceduralLevel" type="Node2D"]')
    lines.append(f'metadata/grid_width = {w}')
    lines.append(f'metadata/grid_height = {h}')
    lines.append(f'metadata/tile_size = {tile_size}')
    lines.append("")

    # Godot 4.3+ TileMapLayer node (replaces deprecated TileMap)
    lines.append('[node name="TileMapLayer" type="TileMapLayer" parent="."]')
    lines.append('metadata/source_tmx = "level_map.tmx"')
    lines.append('metadata/navmesh_json = "level_navmesh.json"')
    lines.append("")

    # Merged StaticBody2D collision shapes (in navigation_polygon_source_group for one-click baking)
    lines.append(
        '[node name="CollisionBody" type="StaticBody2D" parent="." '
        'groups=["navigation_polygon_source_group"]]'
    )
    lines.append("")
    for idx, r in enumerate(rects):
        cx = r.px_x + r.px_w / 2.0
        cy = r.px_y + r.px_h / 2.0
        lines.append(
            f'[node name="Collider_{idx}" type="CollisionShape2D" parent="CollisionBody"]'
        )
        lines.append(f"position = Vector2({cx:.1f}, {cy:.1f})")
        lines.append(f'shape = SubResource("RectangleShape2D_{idx}")')
        lines.append("")

    # NavigationRegion2D stub
    lines.append('[node name="NavigationRegion2D" type="NavigationRegion2D" parent="."]')
    lines.append('navigation_polygon = SubResource("NavigationPolygon_main")')
    lines.append("")

    # Spawn & Goal Marker2D nodes
    sx = spawn[0] * tile_size + tile_size / 2.0
    sy = spawn[1] * tile_size + tile_size / 2.0
    gx = goal[0] * tile_size + tile_size / 2.0
    gy = goal[1] * tile_size + tile_size / 2.0
    lines.append('[node name="Spawn" type="Marker2D" parent="."]')
    lines.append(f"position = Vector2({sx:.1f}, {sy:.1f})")
    lines.append("")
    lines.append('[node name="Goal" type="Marker2D" parent="."]')
    lines.append(f"position = Vector2({gx:.1f}, {gy:.1f})")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def export_navmesh_json(
    path: Path,
    mode: str,
    seed: int,
    grid: np.ndarray,
    tile_size: int,
    rects: Sequence[CollisionRect],
    spawn: Tuple[int, int],
    goal: Tuple[int, int],
    a_star_coords: Sequence[Tuple[int, int]],
    metrics: Dict[str, object],
) -> Dict[str, object]:
    """Export engine-agnostic NavMesh, walkable grid, A* path, and merged collision rects."""
    h, w = grid.shape
    walkable = _walkable_mask(grid).astype(int)
    payload: Dict[str, object] = {
        "schema_version": "1.0",
        "mode": mode,
        "seed": seed,
        "width": w,
        "height": h,
        "tile_size": tile_size,
        "tile_legend": {str(k): v for k, v in TILE_NAMES.items()},
        "spawn": {
            "tile": [spawn[0], spawn[1]],
            "pixel": [spawn[0] * tile_size + tile_size // 2, spawn[1] * tile_size + tile_size // 2],
        },
        "goal": {
            "tile": [goal[0], goal[1]],
            "pixel": [goal[0] * tile_size + tile_size // 2, goal[1] * tile_size + tile_size // 2],
        },
        "a_star_reachable": bool(metrics["a_star_reachable"]),
        "path_length": int(metrics["path_length"]),
        "a_star_path": [[x, y] for x, y in a_star_coords],
        "collision_rects": [r.to_dict() for r in rects],
        "metrics": metrics,
        "walkable_grid": walkable.tolist(),
        "grid": grid.tolist(),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def export_preview_png(
    path: Path,
    grid: np.ndarray,
    rects: Sequence[CollisionRect],
    spawn: Tuple[int, int],
    goal: Tuple[int, int],
    a_star_coords: Sequence[Tuple[int, int]],
    mode: str,
    seed: int,
    metrics: Dict[str, object],
) -> None:
    """Render a clean top-down minimap showing tiles, merged collider outlines, spawn/goal, and A* path."""
    h, w = grid.shape
    cell_px = max(12, min(24, 768 // max(w, h)))
    footer_h = 34
    img_w = w * cell_px
    img_h = h * cell_px + footer_h

    img = Image.new("RGB", (img_w, img_h), (24, 27, 34))
    draw = ImageDraw.Draw(img)

    for y in range(h):
        for x in range(w):
            tid = int(grid[y, x])
            color = TILE_COLORS.get(tid, (128, 128, 128))
            x0, y0 = x * cell_px, y * cell_px
            x1, y1 = x0 + cell_px - 1, y0 + cell_px - 1
            draw.rectangle([x0, y0, x1, y1], fill=color)
            if tid in WALKABLE_TILES:
                # Subtle tile grid border
                grid_col = tuple(max(0, c - 18) for c in color)
                draw.rectangle([x0, y0, x1, y1], outline=grid_col)
            elif tid == TILE_PILLAR:
                pad = max(2, cell_px // 5)
                draw.rectangle(
                    [x0 + pad, y0 + pad, x1 - pad, y1 - pad],
                    fill=(112, 122, 142),
                    outline=(45, 50, 62),
                )

    # Merged collision rectangle outlines (coral red)
    for r in rects:
        rx0 = r.x * cell_px + 1
        ry0 = r.y * cell_px + 1
        rx1 = (r.x + r.w) * cell_px - 2
        ry1 = (r.y + r.h) * cell_px - 2
        if rx1 > rx0 and ry1 > ry0:
            draw.rectangle([rx0, ry0, rx1, ry1], outline=(255, 89, 94), width=1)

    # A* shortest path polyline (bright cyan)
    if len(a_star_coords) >= 2:
        pts = [
            (px * cell_px + cell_px // 2, py * cell_px + cell_px // 2)
            for px, py in a_star_coords
        ]
        draw.line(pts, fill=(0, 229, 200), width=max(2, cell_px // 5))

    # Spawn (emerald) & Goal (gold/amber) markers
    rad = max(4, cell_px // 3)
    for pt, fill_col in ((spawn, (46, 204, 113)), (goal, (255, 195, 0))):
        cx = pt[0] * cell_px + cell_px // 2
        cy = pt[1] * cell_px + cell_px // 2
        draw.ellipse(
            [cx - rad, cy - rad, cx + rad, cy + rad],
            fill=fill_col,
            outline=(255, 255, 255),
            width=2,
        )

    # Footer bar
    footer_y = h * cell_px
    draw.rectangle([0, footer_y, img_w, img_h], fill=(20, 23, 30))
    status = (
        f"MODE: {mode.upper()} | SEED: {seed} | {w}x{h} | "
        f"A* PATH: {metrics['path_length']} | "
        f"COLLIDERS: {metrics['raw_solid_tiles']}->{metrics['merged_rect_count']} "
        f"(-{metrics['collider_reduction_pct']}%)"
    )
    draw.text((10, footer_y + 10), status, fill=(230, 235, 242))

    img.save(path, format="PNG")


# ---------------------------------------------------------------------------
# Main Pipeline & CLI
# ---------------------------------------------------------------------------

def run_generate(
    output_dir: Path,
    mode: str = "wfc",
    width: int = 32,
    height: int = 24,
    tile_size: int = 32,
    seed: int = 42,
) -> Dict[str, object]:
    if width < 8 or height < 8:
        raise ValueError("width and height must each be >= 8")
    if tile_size < 4:
        raise ValueError("tile_size must be >= 4")

    output_dir.mkdir(parents=True, exist_ok=True)

    if mode == "wfc":
        grid, gen_meta = generate_wfc_grid(width, height, seed)
    elif mode == "dungeon":
        grid, gen_meta = generate_bsp_dungeon(width, height, seed)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    spawn, goal, path_coords, play_meta = ensure_playability(grid)
    rects, coll_meta = merge_collision_rects(grid, tile_size)

    walkable_tiles = int(np.sum(_walkable_mask(grid)))
    metrics: Dict[str, object] = {
        **gen_meta,
        **play_meta,
        **coll_meta,
        "walkable_tiles": walkable_tiles,
        "walkable_ratio": round(walkable_tiles / float(width * height), 4),
    }

    tmx_path = output_dir / "level_map.tmx"
    tscn_path = output_dir / "level_map.tscn"
    json_path = output_dir / "level_navmesh.json"
    png_path = output_dir / "level_preview.png"

    export_tmx(tmx_path, grid, tile_size, rects, spawn, goal)
    export_godot_tscn(tscn_path, grid, tile_size, rects, spawn, goal)
    export_navmesh_json(
        json_path, mode, seed, grid, tile_size, rects, spawn, goal, path_coords, metrics
    )
    export_preview_png(png_path, grid, rects, spawn, goal, path_coords, mode, seed, metrics)

    return {
        "mode": mode,
        "seed": seed,
        "width": width,
        "height": height,
        "tile_size": tile_size,
        "files": {
            "tmx": str(tmx_path),
            "tscn": str(tscn_path),
            "navmesh_json": str(json_path),
            "preview_png": str(png_path),
        },
        "metrics": metrics,
    }


def run_self_test() -> int:
    results: Dict[str, object] = {}
    with tempfile.TemporaryDirectory(prefix="wfc_level_selftest_") as tmp:
        tmp_root = Path(tmp)
        for mode in ("wfc", "dungeon"):
            out_dir = tmp_root / mode
            res = run_generate(
                output_dir=out_dir,
                mode=mode,
                width=32,
                height=24,
                tile_size=32,
                seed=42,
            )
            metrics = res["metrics"]
            assert isinstance(metrics, dict)

            # 1. Verify valid .tmx XML parsing & structure
            tmx_file = Path(res["files"]["tmx"])
            tree = ET.parse(tmx_file)
            root = tree.getroot()
            assert root.tag == "map", f"{mode}: root tag is not <map>"
            assert root.find("tileset") is not None, f"{mode}: missing <tileset>"
            layer = root.find("layer")
            assert layer is not None and layer.find("data") is not None, f"{mode}: missing <layer>/<data>"
            assert layer.find("data").attrib.get("encoding") == "csv"
            coll_grp = root.find("./objectgroup[@name='Collision']")
            assert coll_grp is not None and len(list(coll_grp)) == metrics["merged_rect_count"]

            # 2. Verify valid Godot 4 .tscn header & required nodes
            tscn_text = Path(res["files"]["tscn"]).read_text(encoding="utf-8")
            assert tscn_text.startswith("[gd_scene ") and "format=3]" in tscn_text.splitlines()[0]
            assert 'type="TileMapLayer"' in tscn_text
            assert 'type="StaticBody2D"' in tscn_text
            assert 'type="NavigationRegion2D"' in tscn_text

            # 3. Verify NavMesh JSON & playability
            nav_data = json.loads(Path(res["files"]["navmesh_json"]).read_text(encoding="utf-8"))
            assert nav_data["a_star_reachable"] is True, f"{mode}: a_star_reachable is False"
            assert nav_data["path_length"] > 0, f"{mode}: path_length <= 0"

            # 4. Verify greedy collision rect merger reduces count with 100% exact coverage
            assert metrics["coverage_exact"] is True, f"{mode}: coverage_exact is False"
            assert metrics["merged_rect_count"] < metrics["raw_solid_tiles"], (
                f"{mode}: merger did not reduce rect count"
            )

            # 5. Verify PNG preview exists and opens cleanly
            with Image.open(res["files"]["preview_png"]) as im:
                assert im.size[0] > 0 and im.size[1] > 0

            results[mode] = {
                "a_star_reachable": nav_data["a_star_reachable"],
                "path_length": nav_data["path_length"],
                "raw_solid_tiles": metrics["raw_solid_tiles"],
                "merged_rect_count": metrics["merged_rect_count"],
                "collider_reduction_pct": metrics["collider_reduction_pct"],
                "coverage_exact": metrics["coverage_exact"],
                "walkable_ratio": metrics["walkable_ratio"],
                "tmx_valid": True,
                "tscn_valid": True,
            }

    print("SELF-TEST PASSED")
    print(json.dumps(results, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Deterministic 2D/2.5D WFC + BSP Dungeon Level & NavMesh Generator"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="Generate level tilemap, merged colliders, navmesh & preview")
    gen.add_argument("--output-dir", type=Path, required=True, help="Output directory")
    gen.add_argument("--mode", choices=("wfc", "dungeon"), default="wfc", help="Generation algorithm")
    gen.add_argument("--width", type=int, default=32, help="Map width in tiles")
    gen.add_argument("--height", type=int, default=24, help="Map height in tiles")
    gen.add_argument("--tile-size", type=int, default=32, help="Tile size in pixels")
    gen.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")

    sub.add_parser("self-test", help="Run automated verification on both wfc and dungeon modes")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "self-test":
        return run_self_test()
    if args.command == "generate":
        res = run_generate(
            output_dir=args.output_dir,
            mode=args.mode,
            width=args.width,
            height=args.height,
            tile_size=args.tile_size,
            seed=args.seed,
        )
        print(json.dumps(res, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
