"""Ordered 2x3 halftone screen fitting from hand-corrected red ink tone samples.

The proofing press accepts one inking order for six numbered screen sites.
At stage k exactly the first k sites of that order carry red ink; a printed
site never returns to paper white.  Three tone samples (stages 1-3) are
inspected here; the later stages have no originals.  Readings that the
detector did not measure stay explicitly unknown and never count as an error.
"""
from itertools import permutations
from math import factorial

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .ink_transfer import box_for, checked_box, same_grid
from .render import png_bytes
from .spatial import image_points
from .values import InputError, integer, sequence, text_value


def _png_bytes(rgb):
    return png_bytes(rgb.astype(np.uint8))


ROWS, COLS = 2, 3
SITE_COUNT = ROWS * COLS
STAGE_LIMIT = 3
RED_DOT, PAPER_WHITE, UNMEASURED = "red", "white", "unmeasured"

# Composite ledger plate geometry, kept on the same raster as the source frame.
PANEL_GAP = 8
PANEL_PAD = 8
TITLE_BAND = 30
CELL_W, CELL_H = 40, 34
PANEL_W = COLS * CELL_W + 2 * PANEL_PAD
PANEL_H = ROWS * CELL_H + 2 * PANEL_PAD
INK_COLOR = (196, 52, 47)
WHITE_COLOR = (246, 242, 229)
UNMEASURED_COLOR = (158, 166, 174)
PANEL_BG = (228, 226, 214)
TEXT_COLOR = (38, 44, 40)


def _default_sites(frame, bounds):
    left, top, right, bottom = bounds
    width, height = right - left, bottom - top
    return [
        [round(left + width * (col + 0.5) / COLS), round(top + height * (row + 0.5) / ROWS)]
        for row in range(ROWS)
        for col in range(COLS)
    ]


def screen_sites(frame, bounds, options):
    raw = options.get("screen_sites")
    if raw is None:
        points = _default_sites(frame, bounds)
    else:
        points = np.rint(image_points(raw, frame.shape, "Screen register sites", SITE_COUNT, SITE_COUNT)).astype(int).tolist()
    left, top, right, bottom = bounds
    distinct = {tuple(p) for p in points}
    if len(distinct) != SITE_COUNT:
        raise InputError("Use six independent original sites for the 2x3 screen.")
    if any(not left <= x <= right or not top <= y <= bottom for x, y in points):
        raise InputError("Keep each of the six screen sites inside the marked window.")
    return points


def red_gap(options):
    return integer(options.get("screen_red_gap", 55), "Red separation gap", 1, 240)


def read_stage(frame, sites, separation):
    """Read red ink / paper white at each site; unsupported sites stay unknown."""
    readings = []
    for index, (x, y) in enumerate(sites, start=1):
        observed = bool(frame.valid[y, x])
        rgb = frame.rgb[y, x].astype(int).tolist() if observed else None
        if observed:
            active = rgb[0] - max(rgb[1], rgb[2]) >= separation
            state = RED_DOT if active else PAPER_WHITE
        else:
            active = None
            state = UNMEASURED
        readings.append(
            {"site": index, "x": int(x), "y": int(y), "observed": observed,
             "rgb": rgb, "red_active": active, "state": state}
        )
    return readings


def order_errors(order, stages):
    """Count mismatches against original solid cells for one inking order."""
    extra_white, missing_red, details = 0, 0, []
    for stage_index, readings in enumerate(stages, start=1):
        printed = set(order[:stage_index])
        for reading in readings:
            if not reading["observed"]:
                details.append({"site": reading["site"], "stage": stage_index,
                                "state": UNMEASURED, "error": None})
                continue
            site = reading["site"]
            if reading["state"] == PAPER_WHITE and site in printed:
                extra_white += 1
                error = "highlight_printed_early"
            elif reading["state"] == RED_DOT and site not in printed:
                missing_red += 1
                error = "midtone_dot_missing"
            else:
                error = None
            details.append({"site": site, "stage": stage_index,
                            "state": reading["state"], "error": error})
    return extra_white + missing_red, extra_white, missing_red, details


def fit_orders(stages):
    """Enumerate every permutation and retain only the minimum-error orders."""
    candidates = []
    best = None
    for order in permutations(range(1, SITE_COUNT + 1)):
        total, extra, missing, details = order_errors(order, stages)
        record = {
            "order": list(order), "total_errors": total,
            "highlight_paper_white_printed_early": extra,
            "midtone_solid_dots_missing": missing, "cell_errors": details,
        }
        if best is None or total < best:
            best = total
            candidates = [record]
        elif total == best:
            candidates.append(record)
    return best, candidates


def chosen_order(options, candidates):
    raw = options.get("selected_order")
    if raw is None:
        return candidates[0]["order"], False
    order = sequence(raw, "Saved inking order", SITE_COUNT, SITE_COUNT)
    order = [integer(value, "Inking position", 1, SITE_COUNT) for value in order]
    if len(set(order)) != SITE_COUNT:
        raise InputError("The saved inking order must use each of the six sites once.")
    if not any(item["order"] == order for item in candidates):
        raise InputError("Choose one of the minimum-error inking orders for the actual screen.")
    return order, True


def _font(size=12):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _draw_cell(draw, origin, fill, label, order_label, font):
    x0, y0 = origin
    draw.rectangle([x0, y0, x0 + CELL_W - 1, y0 + CELL_H - 1], fill=fill, outline=(96, 102, 96))
    draw.text((x0 + 4, y0 + 3), str(label), fill=TEXT_COLOR, font=font)
    if order_label is not None:
        draw.text((x0 + CELL_W - 15, y0 + CELL_H - 16), str(order_label), fill=(70, 52, 12), font=font)


def _legend(draw, y, font):
    draw.text((14, y), "Cell label = screen site · small number = inking position · grey = not measured",
              fill=(72, 78, 72), font=font)


def stage_state_matrix(stages):
    matrix = np.zeros((STAGE_LIMIT, SITE_COUNT), dtype=np.int32)
    for stage_index, readings in enumerate(stages):
        for reading in readings:
            if reading["state"] == RED_DOT:
                matrix[stage_index, reading["site"] - 1] = stage_index + 1
    return matrix


def ledger_image(shape, stages, order):
    """One single composite screen plate: all three original stages side by side."""
    height, width = shape
    canvas = Image.new("RGB", (width, height), (244, 243, 236))
    draw = ImageDraw.Draw(canvas)
    title_font, font, small = _font(14), _font(10), _font(9)
    draw.text((14, 8), "Ordered 2x3 red ink screen · original stages 1-3", fill=TEXT_COLOR, font=title_font)
    _legend(draw, 28, small)
    order_at = {site: position + 1 for position, site in enumerate(order)}
    total_w = STAGE_LIMIT * PANEL_W + (STAGE_LIMIT - 1) * PANEL_GAP
    start_x = max(8, (width - total_w) // 2)
    start_y = TITLE_BAND + 26
    for stage_index, readings in enumerate(stages):
        px = start_x + stage_index * (PANEL_W + PANEL_GAP)
        draw.rectangle([px, start_y, px + PANEL_W - 1, start_y + PANEL_H - 1], fill=PANEL_BG, outline=(120, 124, 112))
        draw.text((px + PANEL_PAD, start_y - 12), f"Stage {stage_index + 1}", fill=TEXT_COLOR, font=font)
        by_site = {reading["site"]: reading for reading in readings}
        for site in range(1, SITE_COUNT + 1):
            row, col = divmod(site - 1, COLS)
            reading = by_site[site]
            fill = {"red": INK_COLOR, "white": WHITE_COLOR, "unmeasured": UNMEASURED_COLOR}[reading["state"]]
            origin = (px + PANEL_PAD + col * CELL_W, start_y + PANEL_PAD + row * CELL_H)
            _draw_cell(draw, origin, fill, site, order_at[site], font)
    return np.asarray(canvas)


def repeat_image(shape, readings, order, conflicts):
    height, width = shape
    canvas = Image.new("RGB", (width, height), (244, 243, 236))
    draw = ImageDraw.Draw(canvas)
    title_font, font, small = _font(14), _font(10), _font(9)
    draw.text((14, 8), "Test-print repeat · observed red dots against saved screen", fill=TEXT_COLOR, font=title_font)
    _legend(draw, 28, small)
    order_at = {site: position + 1 for position, site in enumerate(order)}
    grid_w = COLS * CELL_W + 2 * PANEL_PAD
    px = max(8, (width - grid_w) // 2)
    py = TITLE_BAND + 30
    draw.rectangle([px, py, px + grid_w - 1, py + PANEL_H - 1], fill=PANEL_BG, outline=(120, 124, 112))
    conflicted = {entry["site"] for entry in conflicts}
    for reading in readings:
        site = reading["site"]
        row, col = divmod(site - 1, COLS)
        fill = INK_COLOR if reading["state"] == RED_DOT else (
            UNMEASURED_COLOR if reading["state"] == UNMEASURED else WHITE_COLOR)
        origin = (px + PANEL_PAD + col * CELL_W, py + PANEL_PAD + row * CELL_H)
        _draw_cell(draw, origin, fill, site, order_at[site], font)
        if site in conflicted:
            x0, y0 = origin
            draw.rectangle([x0, y0, x0 + CELL_W - 1, y0 + CELL_H - 1], outline=(200, 40, 30), width=3)
    return np.asarray(canvas)


def _check_common_grid(frames):
    for frame in frames[1:]:
        same_grid(frame, frames[0])


def screen_ledger(frames, options):
    if len(frames) != STAGE_LIMIT:
        raise InputError("Choose the three original red ink tone samples for stages 1, 2 and 3.")
    _check_common_grid(frames)
    base = frames[0]
    bounds = box_for(base, options)
    sites = screen_sites(base, bounds, options)
    separation = red_gap(options)
    stages = [read_stage(frame, sites, separation) for frame in frames]
    minimum, candidates = fit_orders(stages)
    order, explicitly_chosen = chosen_order(options, candidates)

    observed = sum(reading["observed"] for readings in stages for reading in readings)
    red_dots = sum(reading["state"] == RED_DOT for readings in stages for reading in readings)
    paper_whites = sum(reading["state"] == PAPER_WHITE for readings in stages for reading in readings)
    unmeasured = SITE_COUNT * STAGE_LIMIT - observed
    label = text_value(options.get("worksheet_label", "Ordered 2x3 screen"), "Screen note", 60)

    selected = next(item for item in candidates if item["order"] == order)
    state_matrix = stage_state_matrix(stages)
    shape = base.shape
    main = np.full(shape, np.nan, dtype=np.float32)
    support = np.zeros(shape, dtype=bool)
    red_mask, white_mask, unknown_mask = (np.zeros(shape, dtype=bool) for _ in range(3))
    for stage_index, readings in enumerate(stages):
        for reading in readings:
            y, x = reading["y"], reading["x"]
            support[y, x] = True
            if reading["state"] == RED_DOT:
                main[y, x] = stage_index + 1
                red_mask[y, x] = True
            elif reading["state"] == PAPER_WHITE:
                main[y, x] = 0.0
                white_mask[y, x] = True
            else:
                unknown_mask[y, x] = True

    guidance = {
        "worksheet_label": label, "grid": list(shape), "orientation": base.metadata.orientation,
        "source_scale_mm": base.metadata.mm_per_pixel, "bounds_xyxy": bounds,
        "screen_sites": sites, "screen_red_gap": separation,
        "stages_observed": STAGE_LIMIT, "stages_without_original": [4, 5, 6],
        "saved_order": order, "minimum_errors": minimum,
        "ordering_ties": len(candidates) > 1, "candidate_count": len(candidates),
        "state_matrix": state_matrix.astype(int).tolist(),
    }
    report = {
        "title": "Transfer paper screen ledger",
        "statistics": {
            "measured_cells": observed, "actual_red_dots": red_dots, "paper_white_cells": paper_whites,
            "unmeasured_cells": unmeasured, "minimum_order_errors": minimum,
            "minimum_error_orders": len(candidates),
        },
        "stage_readings": stages,
        "best_orders": candidates,
        "selected_order": {
            "order": order, "explicitly_chosen": explicitly_chosen,
            "highlight_paper_white_printed_early": selected["highlight_paper_white_printed_early"],
            "midtone_solid_dots_missing": selected["midtone_solid_dots_missing"],
            "cell_errors": selected["cell_errors"],
        },
        "guidance": guidance,
        "legend": (
            "Each minimum-error order is shown with its early-printed highlight whites and missing "
            "midtone dots. Unmeasured original cells never count as an error; stages 4-6 have no originals."
        ),
    }
    arrays = {
        "main": main, "support": support, "screen_red": red_mask,
        "screen_blank": white_mask, "screen_unknown": unknown_mask,
    }
    artifacts = {"screen.png": _png_bytes(ledger_image(shape, stages, order))}
    return report, arrays, artifacts


def physical_ordering(readings):
    """Derive every physical ordering constraint from the repeat photo alone."""
    red_sites = {r["site"] for r in readings if r["state"] == RED_DOT}
    white_sites = {r["site"] for r in readings if r["state"] == PAPER_WHITE}
    edges = {(red, white) for red in red_sites for white in white_sites}
    adjacency = {site: set() for site in range(1, SITE_COUNT + 1)}
    for earlier, later in edges:
        adjacency[earlier].add(later)

    def reaches(start, target):
        seen, todo = set(), [start]
        while todo:
            current = todo.pop()
            for nxt in adjacency[current]:
                if nxt not in seen:
                    seen.add(nxt)
                    todo.append(nxt)
        return target in seen

    cycle = [target for target in adjacency if reaches(target, target)]
    if cycle:
        return {"achievable": False, "edges": sorted(edges), "pair_relations": {},
                "topological_orders": [], "reason": "The repeat photo contains an ordering cycle, so no single inking order can produce it."}

    relations = {}
    for first in range(1, SITE_COUNT + 1):
        for second in range(1, SITE_COUNT + 1):
            if first == second:
                continue
            if reaches(first, second):
                relations[f"{first}>{second}"] = "before"
            elif reaches(second, first):
                relations[f"{first}>{second}"] = "after"
            else:
                relations[f"{first}>{second}"] = "indeterminate"

    # Kahn topological orders; six sites allow at most 6! = 720 permutations.
    order_limit = factorial(SITE_COUNT)
    indegree = {site: 0 for site in adjacency}
    for earlier, later in edges:
        indegree[later] += 1
    available = sorted(site for site, degree in indegree.items() if degree == 0)
    orders = []

    def extend(tail, remaining_indegree, ready):
        if len(orders) >= order_limit:
            return
        if len(tail) == SITE_COUNT:
            orders.append(list(tail))
            return
        for site in list(ready):
            next_ready = [item for item in ready if item != site]
            degrees = dict(remaining_indegree)
            for nxt in adjacency[site]:
                degrees[nxt] -= 1
                if degrees[nxt] == 0:
                    next_ready.append(nxt)
            extend(tail + [site], degrees, sorted(next_ready))

    extend([], indegree, available)
    truncated = len(orders) >= order_limit
    return {"achievable": True, "edges": sorted(edges), "pair_relations": relations,
            "topological_orders": orders, "truncated": truncated, "reason": None}


def screen_repeat(frame, options):
    guide = options.get("screen_finding")
    if guide is None:
        raise InputError("Choose the saved 2x3 screen ledger for this repeat.")
    if guide.get("grid") != list(frame.shape) or guide.get("orientation") != frame.metadata.orientation:
        raise InputError("Measure the repeat on the same original screen grid and orientation.")
    if abs(float(guide.get("source_scale_mm", 0)) / frame.metadata.mm_per_pixel - 1) > 0.005:
        raise InputError("Keep the calibrated register spacing of the saved screen.")
    bounds = checked_box(frame, guide.get("bounds_xyxy"))
    sites = guide.get("screen_sites")
    if not isinstance(sites, list) or len(sites) != SITE_COUNT:
        raise InputError("The saved screen ledger does not contain six register sites.")
    separation = integer(guide.get("screen_red_gap", 55), "Red separation gap", 1, 240)
    order = guide.get("saved_order")
    if not isinstance(order, list) or len(order) != SITE_COUNT or len(set(order)) != SITE_COUNT:
        raise InputError("The saved screen ledger has no valid inking order.")

    readings = read_stage(frame, sites, separation)
    if not any(reading["observed"] for reading in readings):
        raise InputError("The repeat photo has no measured screen sites.")
    first = integer(options.get("query_first", 1), "First queried site", 1, SITE_COUNT)
    second = integer(options.get("query_second", 5), "Second queried site", 1, SITE_COUNT)
    if first == second:
        raise InputError("Choose two different screen sites for the ordering question.")

    physics = physical_ordering(readings)
    # The repeat is one actual plate; compare its red set against each prefix of
    # the saved order while ignoring sites the detector could not measure.
    observed_red = {reading["site"] for reading in readings if reading["state"] == RED_DOT}
    measured = {reading["site"] for reading in readings if reading["observed"]}
    per_stage, matching_prefix = [], None
    for stage_index in range(1, STAGE_LIMIT + 1):
        prefix = set(order[:stage_index])
        stage_conflicts = []
        for site in measured:
            is_red = site in observed_red
            should_be_red = site in prefix
            if is_red != should_be_red:
                stage_conflicts.append({"site": site, "observed": RED_DOT if is_red else PAPER_WHITE,
                                        "saved_order_position": order.index(site) + 1, "stage": stage_index})
        per_stage.append(stage_conflicts)
        if not stage_conflicts:
            matching_prefix = stage_index
    explains = matching_prefix is not None
    # The plate corresponds to one press stage; at the fitting stage every measured
    # site agrees. When no prefix fits, keep the closest stage's conflicts as the
    # evidence, so each measured site is reported at most once.
    if explains:
        conflicts = []
    else:
        closest = min(per_stage, key=len)
        conflicts = sorted(closest, key=lambda entry: entry["site"])

    relation_key = f"{first}>{second}"
    photo_relation = physics["pair_relations"].get(relation_key)
    saved_relation = "before" if order.index(first) < order.index(second) else "after"
    if not physics["achievable"]:
        relation = "contradiction"
        usable = False
        reason = physics["reason"]
    elif not explains:
        relation = "contradiction" if photo_relation not in ("before", "after") or photo_relation != saved_relation else "unexplained"
        usable = False
        if relation == "contradiction":
            reason = (
                f"The repeat photo contradicts the saved order: {len(conflicts)} measured site(s) cannot occur "
                "under a press that only adds one inked site per stage."
            )
        else:
            reason = "The queried pair is resolved, but the saved order cannot reproduce the full repeat plate."
    elif photo_relation == "indeterminate":
        relation = "indeterminate"
        usable = False
        reason = (
            f"The repeat photo cannot separate sites {first} and {second}: both fillings of the missing "
            "order remain physically possible, so the work order cannot resolve the ambiguity."
        )
    elif photo_relation != saved_relation:
        relation = photo_relation
        usable = False
        reason = f"The saved order is contradicted by the repeat photo at sites {first} and {second}."
    else:
        relation = saved_relation
        usable = True
        reason = (
            f"The saved order explains the repeat photo and the photo itself excludes the reverse ordering "
            f"between sites {first} and {second}."
        )

    shape = frame.shape
    main = np.full(shape, np.nan, dtype=np.float32)
    support = np.zeros(shape, dtype=bool)
    red_mask, white_mask, unknown_mask = (np.zeros(shape, dtype=bool) for _ in range(3))
    for reading in readings:
        y, x = reading["y"], reading["x"]
        support[y, x] = True
        if reading["state"] == RED_DOT:
            main[y, x] = 1.0
            red_mask[y, x] = True
        elif reading["state"] == PAPER_WHITE:
            main[y, x] = 0.0
            white_mask[y, x] = True
        else:
            unknown_mask[y, x] = True

    report = {
        "title": "Transfer paper screen repeat",
        "decision": {"usable": usable, "reason": reason},
        "statistics": {
            "measured_cells": len(measured), "actual_red_dots": len(observed_red),
            "paper_white_cells": sum(reading["state"] == PAPER_WHITE for reading in readings),
            "unmeasured_cells": sum(not reading["observed"] for reading in readings),
            "saved_order_conflicts": len(conflicts), "physical_orders_fitting_photo": len(physics["topological_orders"]),
        },
        "screen_readings": readings,
        "ordering_query": {
            "first_site": first, "second_site": second, "relation": relation,
            "photo_relation": photo_relation, "saved_relation": saved_relation,
            "saved_order_explains_repeat": explains, "matching_prefix_stage": matching_prefix,
            "signable": usable,
        },
        "physical_constraints": {"edges": physics["edges"], "topological_orders": physics["topological_orders"],
                                 "truncated": physics.get("truncated", False),
                                 "achievable": physics["achievable"]},
        "saved_order_conflicts": conflicts,
        "legend": (
            "Ordering is first derived from the repeat photo itself. Verify finding is only accepted when the "
            "saved order explains the plate and the photo excludes the reverse relation for the queried pair."
        ),
    }
    arrays = {
        "main": main, "support": support, "screen_red": red_mask,
        "screen_blank": white_mask, "screen_unknown": unknown_mask,
    }
    artifacts = {"screen.png": _png_bytes(repeat_image(shape, readings, order, conflicts))}
    return report, arrays, artifacts
