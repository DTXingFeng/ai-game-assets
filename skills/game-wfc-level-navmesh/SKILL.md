---
name: game-wfc-level-navmesh
description: Deterministic 2D/2.5D procedural level generator (Wave Function Collapse + BSP Dungeon) with A* playability guarantee, greedy rectangular collision merging, and multi-engine export for Godot 4 (TileMapLayer .tscn + NavigationRegion2D), Tiled (.tmx XML), and Unity/generic NavMesh JSON. Use when the user wants to procedurally generate 2D dungeons or WFC levels, guarantee walkable A* spawn-to-goal connectivity, merge tilemap wall colliders into minimal AABBs, or export Godot 4 / Tiled / Unity level maps and navmeshes (程序化关卡生成, 波函数坍缩WFC, BSP地牢生成, A*可达性保证, 碰撞体贪心合并, Godot 4 TileMapLayer场景导出, Tiled TMX地图导出, 2D导航网格NavMesh).
---

# Game WFC Level & NavMesh Pipeline (`game-wfc-level-navmesh`)

Deterministic pure-Python procedural level generator combining **Wave Function Collapse (WFC)** and **Binary Space Partitioning (BSP) Dungeon** synthesis with guaranteed **A\*** spawn-to-goal solvability, **greedy rectangular collision merging**, and ready-to-import exports for **Godot 4**, **Tiled**, and **Unity/generic engines**.

## Semantic Tile Taxonomy

| GID (`firstgid=1`) | Semantic Type | Walkable | Solid Collider | Role |
| :---: | :--- | :---: | :---: | :--- |
| `1` | `wall` | No | Yes | Perimeter & room dividers |
| `2` | `floor` | Yes | No | Open walkable room interiors |
| `3` | `corridor` | Yes | No | Connecting passages & carved bridges |
| `4` | `water` | No | No | Non-walkable hazard / basin |
| `5` | `pillar` | No | Yes | Interior room obstacle |
| `6` | `door` | Yes | No | Room-to-corridor transition |

## Core Algorithms

1. **Wave Function Collapse (`--mode wfc`)**:
   - Maintains a bitmask wave over all 6 semantic tiles with solid perimeter walls pre-collapsed.
   - Selects the uncollapsed cell with minimum **Shannon entropy** $H(S) = \ln(\sum w_i) - \frac{\sum w_i \ln w_i}{\sum w_i}$ plus deterministic tie-breaking jitter.
   - Runs queue-based AC-3 constraint propagation across 4-connected neighbors with state-snapshot **backtracking** on contradiction.
2. **BSP Dungeon (`--mode dungeon`)**:
   - Recursively partitions the interior space into aspect-balanced leaves, carves randomized rooms with optional symmetric pillars/water basins, and links sibling subtrees via L-shaped corridors with `door` transitions.
3. **Playability & Connectivity Guarantee**:
   - Extracts 4-connected walkable components via BFS, bridges significant disconnected islands into the largest component, selects maximally separated `spawn` and `goal` via double-BFS, and verifies a shortest **A\*** path (automatically carving a guaranteed walkable link if disconnected).
4. **Greedy Rectangular Collision Merging**:
   - Scans solid tiles (`wall` + `pillar`) in row-major order, expanding maximally along X then Y into axis-aligned bounding boxes (typically reducing collider count by **60-85%**).
   - Verifies **100% exact coverage** (`coverage_exact == true`): every solid tile covered exactly once, zero walkable overlap.

## CLI Usage

```bash
# Generate a WFC level (default 32x24, 32px tiles, seed 42)
python3 scripts/wfc_level_navmesh.py generate \
  --output-dir ./out_wfc \
  --mode wfc \
  --width 32 --height 24 --tile-size 32 --seed 42

# Generate a BSP dungeon
python3 scripts/wfc_level_navmesh.py generate \
  --output-dir ./out_dungeon \
  --mode dungeon \
  --width 32 --height 24 --tile-size 32 --seed 42

# Run automated self-test (validates both WFC and BSP modes)
python3 scripts/wfc_level_navmesh.py self-test
```

## Outputs

- `level_map.tmx`: Tiled XML (`version="1.10"`, embedded `<tileset firstgid="1">`, CSV `<layer name="Ground">`, merged `<objectgroup name="Collision">` AABBs, and `<objectgroup name="Markers">` point objects for `spawn` & `goal`).
- `level_map.tscn`: Godot 4 (`format=3`) scene containing `TileMapLayer`, `StaticBody2D` (`CollisionBody`) with merged `CollisionShape2D` (`RectangleShape2D`) children in `navigation_polygon_source_group`, a `NavigationRegion2D` (`NavigationPolygon`) stub ready for one-click baking, and `Marker2D` nodes for `Spawn` and `Goal`.
- `level_navmesh.json`: Engine-agnostic JSON containing `grid`, `walkable_grid`, `spawn`, `goal`, verified `a_star_path`, `collision_rects`, and QA metrics.
- `level_preview.png`: Top-down minimap showing semantic tiles, coral merged collider outlines, cyan A* path, and emerald/gold `spawn`/`goal` markers.

## Engine Integration

- **Godot 4.3+**: Copy `level_map.tscn` into `res://levels/`, assign a `TileSet` to `TileMapLayer` (or import `level_map.tmx` via YATI/Tiled Importer), select `NavigationRegion2D`, and click **Bake NavigationPolygon** to carve the merged `StaticBody2D` colliders automatically.
- **Tiled**: Open `level_map.tmx` directly; bind your art tileset to the 6 semantic tile IDs (`1..6`) and inspect merged collision rectangles in the `Collision` object layer.
- **Unity / Custom Engines**: Parse `level_navmesh.json` to instantiate `BoxCollider2D` components directly from `collision_rects` and feed `walkable_grid` / `a_star_path` into your A* or NavMeshSurface pipeline.

## Verified Reference Specifications

- Tiled TMX Map Format: https://doc.mapeditor.org/en/stable/reference/tmx-map-format/
- Godot 4 `TileMapLayer` Class Reference: https://docs.godotengine.org/en/4.4/classes/class_tilemaplayer.html
- Godot 4 `NavigationRegion2D` Class Reference: https://docs.godotengine.org/en/4.4/classes/class_navigationregion2d.html
- Godot 4 TSCN Text Scene Format: https://docs.godotengine.org/en/4.4/contributing/development/file_formats/tscn.html
- Maxim Gumin  -  WaveFunctionCollapse Reference Implementation: https://github.com/mxgmn/WaveFunctionCollapse
