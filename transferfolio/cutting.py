"""Guillotine cutting plans and return-factory verification for a 3x3 colour sheet.

The single sheet holds nine cells in three rows and three columns. A plan only
cuts along the grid edges between cells. Every cut is taken on one held piece:
the blade enters at its outer boundary, follows grid edges and leaves at the
outer boundary, splitting that piece into exactly two connected pieces. A
straight cut is free; an L-shaped cut turns once at an interior grid corner and
consumes one special mat. At most one mat is available for the whole order.

Marked original pairs are adjacent cells the customer wants kept on one paper.
A pair may be split into two singles if it cannot be preserved, but cells are
never glued and no other cells are joined.
"""
from collections import deque

import numpy as np
from PIL import Image, ImageDraw

from .colour import rgb_luma
from .values import InputError, integer

ROWS = COLUMNS = 3
CELL_COUNT = ROWS * COLUMNS
MAT_LIMIT = 1

# Public, stable colour names so saved plans stay readable after a refresh.
CELL_NAMES = ("A1", "B1", "C1", "A2", "B2", "C2", "A3", "B3", "C3")
NAME_TO_INDEX = {name: index for index, name in enumerate(CELL_NAMES)}


# --------------------------------------------------------------------------- #
# Grid geometry
# --------------------------------------------------------------------------- #

def row_col(index):
    return divmod(index, COLUMNS)


def are_neighbours(first, second):
    row_a, col_a = row_col(first)
    row_b, col_b = row_col(second)
    return abs(row_a - row_b) + abs(col_a - col_b) == 1


def edge_between(first, second):
    return (min(first, second), max(first, second))


ALL_EDGES = tuple(
    edge_between(first, second)
    for first in range(CELL_COUNT)
    for second in range(first + 1, CELL_COUNT)
    if are_neighbours(first, second)
)
EDGE_TO_INDEX = {edge: position for position, edge in enumerate(ALL_EDGES)}


def _grid_lines():
    vertical = {x: [] for x in (1, 2)}
    horizontal = {y: [] for y in (1, 2)}
    for edge in ALL_EDGES:
        first, second = edge
        row_a, col_a = row_col(first)
        row_b, col_b = row_col(second)
        if row_a == row_b:  # side-by-side cells share a vertical grid line
            vertical[max(col_a, col_b)].append((row_a, edge))
        else:               # stacked cells share a horizontal grid line
            horizontal[max(row_a, row_b)].append((col_b, edge))
    vertical = {key: tuple(edge for _, edge in sorted(items)) for key, items in vertical.items()}
    horizontal = {key: tuple(edge for _, edge in sorted(items)) for key, items in horizontal.items()}
    return vertical, horizontal


VERTICAL_LINES, HORIZONTAL_LINES = _grid_lines()
GRID_LINES = (*VERTICAL_LINES.values(), *HORIZONTAL_LINES.values())


def parse_pairs(payload):
    """Validate the customer-marked adjacent pairs; each cell joins at most one."""
    if not isinstance(payload, (list, tuple)) or isinstance(payload, (str, bytes)):
        raise InputError("Marked original pairs must be a list of cell pairs.")
    if not 0 <= len(payload) <= 4:
        raise InputError("A 3x3 sheet allows at most four marked pairs.")
    pairs = []
    used = set()
    for item in payload:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise InputError("Each marked pair must name two cells.")
        try:
            first = NAME_TO_INDEX[str(item[0]).strip().upper()]
            second = NAME_TO_INDEX[str(item[1]).strip().upper()]
        except (KeyError, AttributeError):
            raise InputError("Use cell labels A1..C3 for the marked pairs.") from None
        if first == second or not are_neighbours(first, second):
            raise InputError(f"{CELL_NAMES[first]} and {CELL_NAMES[second]} are not adjacent grid cells.")
        edge = edge_between(first, second)
        if edge in pairs:
            raise InputError("Do not mark the same pair twice.")
        if first in used or second in used:
            raise InputError("Each cell belongs to at most one marked pair.")
        used.update((first, second))
        pairs.append(edge)
    return tuple(sorted(pairs))


def parse_grid(options):
    """First-cell centre (x0,y0), horizontal pitch px and vertical pitch py."""
    x0 = integer(options.get("first_cell_x"), "First cell centre x", 0, 100000)
    y0 = integer(options.get("first_cell_y"), "First cell centre y", 0, 100000)
    pitch_x = integer(options.get("pitch_x"), "Horizontal grid pitch", 1, 100000)
    pitch_y = integer(options.get("pitch_y"), "Vertical grid pitch", 1, 100000)
    return x0, y0, pitch_x, pitch_y


def cell_centres(grid):
    x0, y0, pitch_x, pitch_y = grid
    return [(x0 + col * pitch_x, y0 + row * pitch_y) for row in range(ROWS) for col in range(COLUMNS)]


def edge_midpoint(edge, grid):
    centres = cell_centres(grid)
    first, second = edge
    ax, ay = centres[first]
    bx, by = centres[second]
    return ((ax + bx) // 2, (ay + by) // 2)


def edge_geometry(edge, grid):
    """Return the line (axis, fixed coordinate, low, high) crossing one edge."""
    x0, y0, pitch_x, pitch_y = grid
    first, second = edge
    row_a, col_a = row_col(first)
    row_b, col_b = row_col(second)
    if row_a == row_b:  # vertical cut line between two columns
        x = x0 + (max(col_a, col_b) - 0.5) * pitch_x
        return {"axis": "x", "fixed": int(round(x)),
                "low": int(round(y0 + (row_a - 0.5) * pitch_y)),
                "high": int(round(y0 + (row_a + 0.5) * pitch_y))}
    y = y0 + (max(row_a, row_b) - 0.5) * pitch_y
    return {"axis": "y", "fixed": int(round(y)),
            "low": int(round(x0 + (col_a - 0.5) * pitch_x)),
            "high": int(round(x0 + (col_a + 0.5) * pitch_x))}


def grid_outline(grid):
    """Four outer corners of the 3x3 sheet in pixel coordinates."""
    x0, y0, pitch_x, pitch_y = grid
    left, top = int(round(x0 - 0.5 * pitch_x)), int(round(y0 - 0.5 * pitch_y))
    right = int(round(x0 + (COLUMNS - 0.5) * pitch_x))
    bottom = int(round(y0 + (ROWS - 0.5) * pitch_y))
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


# --------------------------------------------------------------------------- #
# Connectivity and cut enumeration on cell sets
# --------------------------------------------------------------------------- #

def connected(cells):
    cells = set(cells)
    if not cells:
        return False
    seen = {next(iter(cells))}
    queue = deque(seen)
    while queue:
        current = queue.popleft()
        for first, second in ALL_EDGES:
            partner = second if first == current else first if second == current else None
            if partner is not None and partner in cells and partner not in seen:
                seen.add(partner)
                queue.append(partner)
    return seen == cells


def split_piece(piece, cut_edges):
    severed = set(cut_edges)
    start = next(iter(piece))
    seen = {start}
    queue = deque([start])
    while queue:
        current = queue.popleft()
        for first, second in ALL_EDGES:
            if (first, second) in severed:
                continue
            partner = second if first == current else first if second == current else None
            if partner is not None and partner in piece and partner not in seen:
                seen.add(partner)
                queue.append(partner)
    return frozenset(seen), frozenset(set(piece) - seen)


def _straight_runs(piece):
    held = set(piece)
    for line in GRID_LINES:
        run = []
        for edge in line:
            if edge[0] in held and edge[1] in held:
                run.append(edge)
            elif run:
                yield frozenset(run)
                run = []
        if run:
            yield frozenset(run)


def _ray(piece, line, start, step):
    run = []
    position = start
    while 0 <= position < len(line):
        edge = line[position]
        if edge[0] not in piece or edge[1] not in piece:
            break
        run.append(edge)
        position += step
    return run


def _elbow_runs(piece):
    held = set(piece)
    for x in (1, 2):
        for y in (1, 2):
            vertical_runs = [run for run in (
                _ray(held, VERTICAL_LINES[x], y - 1, -1),
                _ray(held, VERTICAL_LINES[x], y, 1),
            ) if run]
            horizontal_runs = [run for run in (
                _ray(held, HORIZONTAL_LINES[y], x - 1, -1),
                _ray(held, HORIZONTAL_LINES[y], x, 1),
            ) if run]
            for vertical in vertical_runs:
                for horizontal in horizontal_runs:
                    edges = frozenset(vertical) | frozenset(horizontal)
                    if len(edges) == len(vertical) + len(horizontal):
                        yield edges, (x, y)


def enumerate_cuts(piece, mats_used, mat_cap):
    for edges in _straight_runs(piece):
        left, right = split_piece(piece, edges)
        if left and right and connected(left) and connected(right):
            yield {"kind": "straight", "edges": edges, "mat": 0, "bend": None,
                   "split": (left, right)}
    if mats_used < mat_cap:
        for edges, bend in _elbow_runs(piece):
            left, right = split_piece(piece, edges)
            if left and right and connected(left) and connected(right):
                yield {"kind": "elbow", "edges": edges, "mat": 1, "bend": bend,
                       "split": (left, right)}


def is_terminal(components, pairs):
    for component in components:
        if len(component) == 1:
            continue
        if len(component) == 2 and edge_between(*component) in pairs:
            continue
        return False
    return True


def kept_pair_edges(components, pairs):
    return frozenset(
        edge for edge in pairs
        if any(edge[0] in component and edge[1] in component for component in components)
    )


def solve(pairs, mat_cap=MAT_LIMIT):
    """All reachable (mats used, kept pairs) outcomes with an executable order."""
    pairs = frozenset(pairs)
    whole = (frozenset(range(CELL_COUNT)),)
    memo = {}

    def search(components, mats):
        state = (components, mats)
        if state in memo:
            return memo[state]
        if is_terminal(components, pairs):
            memo[state] = {(mats, kept_pair_edges(components, pairs)): []}
            return memo[state]
        leaves = {}
        for piece in components:
            for cut in enumerate_cuts(piece, mats, mat_cap):
                left, right = cut["split"]
                remaining = tuple(sorted(
                    [block for block in components if block != piece] + [left, right],
                    key=lambda block: min(block),
                ))
                step = {"piece": piece, **cut}
                for leaf, suffix in search(remaining, mats + cut["mat"]).items():
                    leaves.setdefault(leaf, [step] + suffix)
        memo[state] = leaves
        return leaves

    return search(whole, 0)


def label_cells(cells):
    return [CELL_NAMES[index] for index in sorted(cells)]


def describe_cut(cut, grid):
    """Pixel-precise blade path, ordered from one outer boundary to the other."""
    pieces = label_cells(cut["piece"])
    left, right = cut["split"]
    geometries = [edge_geometry(edge, grid) for edge in cut["edges"]]
    if cut["kind"] == "straight":
        line = geometries[0]
        path = [[line["fixed"], line["low"]], [line["fixed"], line["high"]]] if line["axis"] == "x" else \
               [[line["low"], line["fixed"]], [line["high"], line["fixed"]]]
    else:
        x_grid, y_grid = cut["bend"]
        x0, y0, pitch_x, pitch_y = grid
        corner = (int(round(x0 + (x_grid - 0.5) * pitch_x)),
                  int(round(y0 + (y_grid - 0.5) * pitch_y)))
        vertical = next(geom for geom in geometries if geom["axis"] == "x")
        horizontal = next(geom for geom in geometries if geom["axis"] == "y")
        v_end = vertical["low"] if vertical["low"] != corner[1] else vertical["high"]
        h_end = horizontal["low"] if horizontal["low"] != corner[0] else horizontal["high"]
        path = [[vertical["fixed"], v_end], list(corner), [h_end, horizontal["fixed"]]]
    return {
        "kind": cut["kind"],
        "mat_used": cut["mat"],
        "piece_cells": pieces,
        "severed_edges": [
            {"edge": [CELL_NAMES[edge[0]], CELL_NAMES[edge[1]]], "index": EDGE_TO_INDEX[edge],
             "midpoint": list(edge_midpoint(edge, grid)), **edge_geometry(edge, grid)}
            for edge in sorted(cut["edges"])
        ],
        "blade_path_xy": path,
        "bend_corner_xy": list(corner) if cut["kind"] == "elbow" else None,
        "produces": [label_cells(left), label_cells(right)],
    }


def build_plans(frame, options):
    grid = parse_grid(options)
    pairs = parse_pairs(options.get("marked_pairs", []))
    height, width = frame.shape
    centres = cell_centres(grid)
    if any(not (0 <= x < width and 0 <= y < height) for x, y in centres):
        raise InputError("All nine cell centres must lie inside the photographed sheet.")
    outline = grid_outline(grid)
    if not (0 <= outline[0][0] and 0 <= outline[0][1] and outline[2][0] < width and outline[2][1] < height):
        raise InputError("The 3x3 grid outline must stay inside the photographed sheet.")
    outcomes = solve(pairs, MAT_LIMIT)

    plans = []
    for (mats, kept), cuts in outcomes.items():
        orders = [describe_cut(cut, grid) for cut in cuts]
        plans.append({
            "mats_used": mats,
            "kept_pairs": [[CELL_NAMES[edge[0]], CELL_NAMES[edge[1]]] for edge in sorted(kept)],
            "split_pairs": [[CELL_NAMES[edge[0]], CELL_NAMES[edge[1]]] for edge in sorted(frozenset(pairs) - kept)],
            "cut_count": len(orders),
            "cuts": orders,
        })
    plans.sort(key=lambda plan: (plan["mats_used"], -len(plan["kept_pairs"]), plan["cut_count"]))

    straight_only = [plan for plan in plans if plan["mats_used"] == 0]
    max_kept_straight = max((len(plan["kept_pairs"]) for plan in straight_only), default=0)
    max_kept_overall = max((len(plan["kept_pairs"]) for plan in plans), default=0)
    # The adopted plan uses the fewest mats; among those it keeps the most
    # original pairs. Equivalent alternatives are kept separately for choosing.
    minimum_mats = min((plan["mats_used"] for plan in plans), default=0)
    adopted_candidates = [plan for plan in plans
                          if plan["mats_used"] == minimum_mats and len(plan["kept_pairs"]) == max_kept_straight]
    adopted = adopted_candidates[0]
    alternatives = [plan for plan in plans
                    if plan is not adopted
                    and plan["mats_used"] == adopted["mats_used"]
                    and len(plan["kept_pairs"]) == len(adopted["kept_pairs"])]

    statistics = {
        "marked_pairs": len(pairs),
        "cells_to_deliver": CELL_COUNT,
        "mat_limit": MAT_LIMIT,
        "straight_only_max_kept_pairs": max_kept_straight,
        "best_kept_pairs": max_kept_overall,
        "saving_the_mat_loses_pairs": _lost_without_mat(pairs, straight_only),
        "mat_can_save_one_more_pair": max_kept_overall > max_kept_straight,
        "adopted_mats_used": adopted["mats_used"],
        "adopted_kept_pairs": len(adopted["kept_pairs"]),
        "equivalent_plan_count": 1 + len(alternatives),
    }
    guidance = {
        "schema": "transfer-paper-cut-plan-v1",
        "grid": list(frame.shape),
        "orientation": frame.metadata.orientation,
        "source_scale_mm": frame.metadata.mm_per_pixel,
        "first_cell_x": grid[0], "first_cell_y": grid[1],
        "pitch_x": grid[2], "pitch_y": grid[3],
        "cell_names": list(CELL_NAMES),
        "marked_pairs": [[CELL_NAMES[edge[0]], CELL_NAMES[edge[1]]] for edge in pairs],
        "mat_limit": MAT_LIMIT,
        "adopted_kept_pairs": adopted["kept_pairs"],
        "adopted_split_pairs": adopted["split_pairs"],
        "adopted_mats_used": adopted["mats_used"],
        "adopted_cuts": adopted["cuts"],
        "alternative_plans": alternatives,
    }
    report = {
        "title": "Transfer paper cutting order",
        "annotation": outline,
        "statistics": statistics,
        "cell_layout": [
            {"cell": CELL_NAMES[index], "centre_xy": list(centre)}
            for index, centre in enumerate(centres)
        ],
        "marked_pair_edges": [[CELL_NAMES[edge[0]], CELL_NAMES[edge[1]]] for edge in pairs],
        "adopted_plan": adopted,
        "alternative_plans": alternatives,
        "all_plans": plans,
        "guidance": guidance,
        "legend": "Each cut enters and leaves the held piece along grid edges. "
                  "Straight cuts are free; one right-angle turn consumes the single mat.",
    }
    return report, grid, pairs


def _lost_without_mat(pairs, straight_plans):
    if not straight_plans:
        return [[CELL_NAMES[edge[0]], CELL_NAMES[edge[1]]] for edge in sorted(pairs)]
    best = max(straight_plans, key=lambda plan: len(plan["kept_pairs"]))
    kept = {edge_between(NAME_TO_INDEX[pair[0]], NAME_TO_INDEX[pair[1]]) for pair in best["kept_pairs"]}
    return [[CELL_NAMES[edge[0]], CELL_NAMES[edge[1]]] for edge in sorted(frozenset(pairs) - kept)]


# --------------------------------------------------------------------------- #
# Saved-finding arrays and drawing
# --------------------------------------------------------------------------- #

def plan_planes(frame, grid, pairs, adopted):
    height, width = frame.shape
    support = np.zeros((height, width), dtype=bool)
    outline = grid_outline(grid)
    left, top = outline[0]
    right, bottom = outline[2]
    support[top:bottom + 1, left:right + 1] = True
    main = np.full((height, width), np.nan)
    light = rgb_luma(frame.rgb)
    main[support] = light[support]
    selection = np.zeros((height, width), dtype=bool)  # the blade paths
    for cut in adopted["cuts"]:
        for edge in cut["severed_edges"]:
            midpoint = edge["midpoint"]
            selection[max(0, midpoint[1] - 1):midpoint[1] + 2,
                      max(0, midpoint[0] - 1):midpoint[0] + 2] = True
    path = np.zeros((height, width), dtype=bool)
    for cut in adopted["cuts"]:
        points = cut["blade_path_xy"]
        for start, end in zip(points, points[1:]):
            _mark_segment(path, start, end)
    unusual = np.zeros((height, width), dtype=bool)  # bend corner of the L-cut
    for cut in adopted["cuts"]:
        if cut["bend_corner_xy"]:
            x, y = cut["bend_corner_xy"]
            unusual[max(0, y - 2):y + 3, max(0, x - 2):x + 3] = True
    return {"main": main, "support": support, "selection": selection,
            "path": path, "unusual": unusual}


def _mark_segment(mask, start, end):
    x0, y0 = start
    x1, y1 = end
    if x0 == x1:
        for y in range(min(y0, y1), max(y0, y1) + 1):
            mask[y, x0] = True
    elif y0 == y1:
        for x in range(min(x0, x1), max(x0, x1) + 1):
            mask[y0, x] = True


def draw_plan_png(frame, grid, pairs, adopted):
    """Annotated original photo with grid, marked pairs, cuts and cut order."""
    base = frame.rgb.copy()
    image = Image.fromarray(base)
    draw = ImageDraw.Draw(image, "RGBA")
    centres = cell_centres(grid)
    outline = grid_outline(grid)
    draw.polygon([tuple(point) for point in outline], outline=(255, 255, 255, 220))
    for row in range(1, ROWS):
        y = int(round(grid[1] + (row - 0.5) * grid[3]))
        draw.line((outline[0][0], y, outline[2][0], y), fill=(255, 255, 255, 110), width=1)
    for col in range(1, COLUMNS):
        x = int(round(grid[0] + (col - 0.5) * grid[2]))
        draw.line((x, outline[0][1], x, outline[2][1]), fill=(255, 255, 255, 110), width=1)
    pair_set = set(pairs)
    for edge in ALL_EDGES:
        if edge not in pair_set:
            continue
        first, second = edge
        ax, ay = centres[first]
        bx, by = centres[second]
        draw.line((ax, ay, bx, by), fill=(250, 209, 92, 235), width=3)
        mx, my = (ax + bx) // 2, (ay + by) // 2
        draw.ellipse((mx - 4, my - 4, mx + 4, my + 4), fill=(250, 209, 92, 255))
    palette = {"straight": (120, 226, 214, 255), "elbow": (233, 158, 91, 255)}
    for order, cut in enumerate(adopted["cuts"], start=1):
        points = [tuple(point) for point in cut["blade_path_xy"]]
        draw.line(points, fill=palette[cut["kind"]], width=2)
        entry = points[0]
        draw.ellipse((entry[0] - 5, entry[1] - 5, entry[0] + 5, entry[1] + 5),
                     fill=palette[cut["kind"]])
        draw.text((entry[0] + 6, entry[1] - 6), str(order), fill=(20, 26, 30, 255))
        if cut["bend_corner_xy"]:
            x, y = cut["bend_corner_xy"]
            draw.rectangle((x - 4, y - 4, x + 4, y + 4), outline=(255, 255, 255, 255), width=2)
    for index, (x, y) in enumerate(centres):
        draw.text((x - 8, y - 8), CELL_NAMES[index], fill=(255, 255, 255, 235))
    from .render import png_bytes
    return png_bytes(np.asarray(image))


# --------------------------------------------------------------------------- #
# Return-factory verification
# --------------------------------------------------------------------------- #

def _red_threshold(options):
    return integer(options.get("red_gap", 55), "Original red-dot channel gap", 1, 240)


def read_seam(frame, edge, grid, red_gap):
    """Read the dye seam at an internal edge midpoint; red means cut.

    The cut verdict uses the original red-dot gap on the midpoint pixel itself,
    matching the saved threshold. A supported 3x3 neighbourhood median is kept
    only as corroborating context; it never overrides the midpoint reading.
    """
    x, y = edge_midpoint(edge, grid)
    height, width = frame.shape
    x = min(max(x, 0), width - 1)
    y = min(max(y, 0), height - 1)
    if not frame.valid[y, x]:
        return {"edge": [CELL_NAMES[edge[0]], CELL_NAMES[edge[1]]], "edge_index": EDGE_TO_INDEX[edge],
                "midpoint_xy": [x, y], "supported": False, "cut": None,
                "reason": "The seam midpoint is covered by the acquisition mask and cannot be read."}
    centre = frame.rgb[y, x].astype(int)
    centre_score = int(centre[0]) - max(int(centre[1]), int(centre[2]))
    samples = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            px, py = x + dx, y + dy
            if 0 <= px < width and 0 <= py < height and frame.valid[py, px]:
                samples.append(frame.rgb[py, px])
    median = np.median(np.asarray(samples, dtype=int), axis=0).astype(int)
    median_score = int(median[0]) - max(int(median[1]), int(median[2]))
    is_cut = centre_score >= red_gap
    return {"edge": [CELL_NAMES[edge[0]], CELL_NAMES[edge[1]]], "edge_index": EDGE_TO_INDEX[edge],
            "midpoint_xy": [x, y], "supported": True, "cut": bool(is_cut),
            "red_score": centre_score, "neighbourhood_red_score": median_score,
            "threshold": red_gap, "centre_rgb": [int(value) for value in centre],
            "median_rgb": [int(value) for value in median]}


def expected_piece_count(kept_pair_count):
    """Nine cells, each preserved pair removes one boundary between pieces."""
    return CELL_COUNT - kept_pair_count


def verify_return(frame, options):
    guide = options.get("cut_finding")
    if not isinstance(guide, dict) or guide.get("schema") != "transfer-paper-cut-plan-v1":
        raise InputError("Choose the saved cutting order for this sheet.")
    if guide.get("grid") != list(frame.shape) or guide.get("orientation") != frame.metadata.orientation:
        raise InputError("Verify the return against the same original sheet grid and orientation.")
    if abs(float(guide.get("source_scale_mm", 0)) / frame.metadata.mm_per_pixel - 1) > 0.005:
        raise InputError("Keep the calibrated grid spacing of the original sheet.")
    grid = (integer(guide.get("first_cell_x"), "Saved first cell x", 0, 100000),
            integer(guide.get("first_cell_y"), "Saved first cell y", 0, 100000),
            integer(guide.get("pitch_x"), "Saved horizontal pitch", 1, 100000),
            integer(guide.get("pitch_y"), "Saved vertical pitch", 1, 100000))
    red_gap = _red_threshold(options)
    observed_count = integer(options.get("observed_piece_count"), "Independently counted pieces", 1, CELL_COUNT)
    pairs = parse_pairs(guide.get("marked_pairs", []))
    seams = [read_seam(frame, edge, grid, red_gap) for edge in ALL_EDGES]
    readable = [seam for seam in seams if seam["supported"]]
    covered = [seam for seam in seams if not seam["supported"]]
    cut_edges = {EDGE_TO_INDEX[tuple(NAME_TO_INDEX[label] for label in seam["edge"])]
                 for seam in readable if seam["cut"]}
    joined_edges = {EDGE_TO_INDEX[tuple(NAME_TO_INDEX[label] for label in seam["edge"])]
                    for seam in readable if not seam["cut"]}
    components = _components_from_cuts(cut_edges)
    measured_piece_count = len(components)
    expected_kept = {edge_between(NAME_TO_INDEX[pair[0]], NAME_TO_INDEX[pair[1]])
                     for pair in guide.get("adopted_kept_pairs", [])}
    measured_kept = kept_pair_edges(components, frozenset(pairs))
    pair_edges_set = frozenset(pairs)

    pair_results = []
    for edge in pairs:
        seam = next(item for item in seams if item["edge_index"] == EDGE_TO_INDEX[edge])
        if not seam["supported"]:
            status = "unreadable"
        elif edge in measured_kept:
            status = "still_joined"
        else:
            status = "split"
        pair_results.append({
            "pair": [CELL_NAMES[edge[0]], CELL_NAMES[edge[1]]],
            "promised_kept": edge in expected_kept,
            "observed": status,
        })
    # A covered promised seam is neither confirmed joined nor broken; it is
    # handled by the covered-edge hold rule rather than counted as a broken pair.
    promised_broken = any(
        item["promised_kept"] and item["observed"] == "split" for item in pair_results
    )
    non_paired_joined = [
        [CELL_NAMES[edge[0]], CELL_NAMES[edge[1]]]
        for edge in ALL_EDGES
        if edge not in pair_edges_set and EDGE_TO_INDEX[edge] in joined_edges
    ]
    only_pairs_or_singles = is_terminal(components, pair_edges_set)
    count_matches = measured_piece_count == observed_count
    mat_consistent = guide.get("adopted_mats_used", 0) <= guide.get("mat_limit", MAT_LIMIT)
    # The measured cut set must itself be executable with the promised mat count.
    feasible = _feasible_with_budget(cut_edges, guide.get("adopted_mats_used", 0))

    conflicts = []
    if not count_matches:
        conflicts.append(
            f"Seam readings give {measured_piece_count} pieces but the workshop independently counted "
            f"{observed_count}.")
    if non_paired_joined:
        conflicts.append("Cells without a marked pair are still joined: " + ", ".join(
            f"{a}-{b}" for a, b in non_paired_joined) + ".")
    decision = _decision(covered, conflicts, promised_broken, only_pairs_or_singles,
                         feasible, mat_consistent)
    report = {
        "title": "Transfer paper return verification",
        "annotation": grid_outline(grid),
        "statistics": {
            "internal_edges": len(ALL_EDGES), "readable_edges": len(readable),
            "covered_edges": len(covered), "measured_piece_count": measured_piece_count,
            "observed_piece_count": observed_count, "piece_counts_agree": count_matches,
            "promised_pairs_kept": len(expected_kept & measured_kept),
            "promised_pair_total": len(expected_kept),
            "mat_limit": guide.get("mat_limit", MAT_LIMIT),
            "adopted_mats_used": guide.get("adopted_mats_used", 0),
            "cut_set_executable_with_adopted_mats": feasible,
        },
        "seams": seams,
        "pair_results": pair_results,
        "measured_components": [label_cells(component) for component in components],
        "decision": decision,
        "legend": "Red at an internal edge midpoint means the seam was cut; supported paper white means joined. "
                  "Covered midpoints are reported separately and never guessed.",
    }
    support = np.zeros(frame.shape, dtype=bool)
    outline = grid_outline(grid)
    support[outline[0][1]:outline[2][1] + 1, outline[0][0]:outline[2][0] + 1] = True
    main = np.full(frame.shape, np.nan)
    light = rgb_luma(frame.rgb)
    main[support] = light[support]
    selection = np.zeros(frame.shape, dtype=bool)
    unusual = np.zeros(frame.shape, dtype=bool)
    for seam in seams:
        x, y = seam["midpoint_xy"]
        if not seam["supported"]:
            unusual[y, x] = True
        elif seam["cut"]:
            selection[y, x] = True
    return report, {"main": main, "support": support, "selection": selection,
                    "unusual": unusual, "path": np.zeros(frame.shape, dtype=bool)}


def _components_from_cuts(cut_edge_indices):
    open_edges = [edge for edge in ALL_EDGES if EDGE_TO_INDEX[edge] not in cut_edge_indices]
    remaining = set(range(CELL_COUNT))
    components = []
    while remaining:
        start = remaining.pop()
        seen = {start}
        queue = deque([start])
        while queue:
            current = queue.popleft()
            for first, second in open_edges:
                partner = second if first == current else first if second == current else None
                if partner is not None and partner in remaining:
                    remaining.remove(partner)
                    seen.add(partner)
                    queue.append(partner)
        components.append(frozenset(seen))
    return tuple(sorted(components, key=lambda block: min(block)))


def _feasible_with_budget(target, budget):
    """Can exactly this severed-edge set be produced using at most budget mats?

    A plan stops as soon as every remaining piece is a single cell or one
    intact marked pair, so the terminal state is reached when none of the edges
    still joining cells belong to the target set. Reaching that state having
    severed exactly the target edges proves an executable order exists.
    """
    target = frozenset(target)
    whole = (frozenset(range(CELL_COUNT)),)
    memo = {}

    def search(components, mats, severed):
        if not severed <= target:
            return False
        state = (components, mats)
        if state in memo:
            return memo[state]
        joinable = {
            EDGE_TO_INDEX[edge]
            for component in components if len(component) > 1
            for edge in ALL_EDGES
            if edge[0] in component and edge[1] in component
        }
        if not (joinable & target):
            memo[state] = severed == target
            return memo[state]
        for piece in components:
            # enumerate_cuts only offers an elbow while mats < budget, so the
            # search covers every order using zero..budget mats.
            for cut in enumerate_cuts(piece, mats, budget):
                new_severed = severed | {EDGE_TO_INDEX[e] for e in cut["edges"]}
                if not new_severed <= target:
                    continue
                left, right = cut["split"]
                remaining = tuple(sorted(
                    [block for block in components if block != piece] + [left, right],
                    key=lambda block: min(block)))
                if search(remaining, mats + cut["mat"], new_severed):
                    memo[state] = True
                    return True
        memo[state] = False
        return False

    if budget > MAT_LIMIT or budget < 0:
        return False
    return search(whole, 0, frozenset())


def _decision(covered, conflicts, promised_broken, only_pairs_or_singles, feasible, mat_consistent):
    reasons = list(conflicts)
    if not feasible:
        reasons.append("The observed cut edges cannot be produced with the adopted number of mats.")
    if not mat_consistent:
        reasons.append("The adopted plan exceeds the single-mat limit.")
    if covered:
        reasons.append(f"{len(covered)} internal edge midpoint(s) are covered and need another photograph.")
    if not only_pairs_or_singles:
        reasons.append("Some joined cells are not a marked pair; pieces must be singles or marked pairs.")
    if promised_broken:
        reasons.append("At least one promised original pair is no longer joined on the paper.")
    # Covered edges alone, with every readable seam and the piece count matching,
    # hold the batch for a supplementary photo rather than passing or failing it.
    blocking = [reason for reason in reasons if "covered" not in reason]
    if covered and not blocking:
        return {"status": "hold", "usable": None,
                "reason": "Readable seams and the piece count agree, but covered edges require a supplementary photo."}
    if not reasons:
        return {"status": "verify", "usable": True,
                "reason": "Every piece reads as a marked pair or single, counts agree and all promised pairs remain joined."}
    if covered and blocking:
        return {"status": "hold", "usable": None,
                "reason": " ".join(reasons) + " Resolve the conflict and supply the missing photo."}
    return {"status": "reject", "usable": False, "reason": " ".join(reasons)}


# --------------------------------------------------------------------------- #
# Operation entry points (signatures match the workbench operation dispatch)
# --------------------------------------------------------------------------- #

def cutting_order(frame, options):
    report, grid, pairs = build_plans(frame, options)
    adopted = report["adopted_plan"]
    arrays = plan_planes(frame, grid, pairs, adopted)
    return report, arrays


def cutting_repeat(frame, options):
    report, arrays = verify_return(frame, options)
    return report, arrays


def draw_saved_plan_png(frame, guide):
    """Redraw the exact adopted order stored in a saved cutting finding."""
    if guide.get("grid") != list(frame.shape) or guide.get("orientation") != frame.metadata.orientation:
        raise InputError("Redraw the cutting plan on its original sheet grid.")
    grid = (integer(guide.get("first_cell_x"), "Saved first cell x", 0, 100000),
            integer(guide.get("first_cell_y"), "Saved first cell y", 0, 100000),
            integer(guide.get("pitch_x"), "Saved horizontal pitch", 1, 100000),
            integer(guide.get("pitch_y"), "Saved vertical pitch", 1, 100000))
    pairs = parse_pairs(guide.get("marked_pairs", []))
    adopted = {"cuts": guide.get("adopted_cuts", [])}
    return draw_plan_png(frame, grid, pairs, adopted)
