"""Two-separation spot-colour reprint tickets and repeat-run acceptance.

A work card photographs one row of five swatches under each light booth:
paper white, the solid X ink, the solid Y ink, the solid X+Y overprint and the
legacy museum colour that the reprint must follow.  The two print separations
are independent stochastic screens whose actual coverage can each be tuned
continuously from zero to full.  At one pair of coverages (fx, fy) the finished
sheet splits into four ground colours with area shares

    paper white  (1-fx)(1-fy)   X only  fx(1-fy)
    Y only       (1-fx)fy       overprint fx fy

and the finished colour is the area-weighted mixture of the four measured
grounds in linear light, converted back to camera sRGB codes and compared
channel by channel with the legacy swatch photographed under the same booth.
Whole missing cells stay missing: no substitute colour is invented.
"""

import numpy as np

from .colour import linear_to_srgb, srgb_to_linear
from .ink_transfer import box_for, box_members, checked_box, same_grid
from .values import InputError, integer, mapping, member, rounded, sequence, text_value


SWATCHES = ("paper_white", "x_solid", "y_solid", "overprint", "legacy")
GROUNDS = ("paper_white", "x_solid", "y_solid", "overprint")
DEFAULT_HALF_CODE = 2
DEFAULT_TOLERANCE = 1
DEFAULT_RESOLUTION = 32


def _step(half_code):
    return 2 * integer(half_code, "Camera half-code quantisation", 1, 64)


def quantize(rgb, step):
    """Quantise an sRGB colour (or pixel array) onto the work-card code grid."""
    values = np.asarray(rgb, dtype=float)
    max_index = 255 // step
    indices = np.clip(np.floor(np.rint(values / step)).astype(int), 0, max_index)
    return indices * step, indices


def code_departure(actual_rgb, predicted_rgb, step):
    """Per-channel code-index difference and the largest of the three."""
    _, actual_index = quantize(actual_rgb, step)
    _, predicted_index = quantize(predicted_rgb, step)
    delta = np.abs(actual_index.astype(int) - predicted_index.astype(int))
    return delta, int(delta.max())


def _cell_key(x, y):
    return f"{x},{y}"


def _parse_cell_key(key):
    if not isinstance(key, str) or "," not in key:
        raise InputError("Work-card cells must be written as \"column,row\" grid keys.")
    left, right = key.split(",", 1)
    try:
        return int(left.strip()), int(right.strip())
    except ValueError as exc:
        raise InputError("Work-card cell coordinates must be whole numbers.") from exc


def _cell_origins(shape, cell_px):
    height, width = shape
    return [y for y in range(0, height, cell_px)], [x for x in range(0, width, cell_px)]


def _default_card(bounds, cell_px, shape):
    """Five equal horizontal bands inside the bounds, one swatch per band."""
    left, top, right, bottom = bounds
    rows, cols = _cell_origins(shape, cell_px)
    band_height = (bottom - top + 1) / len(SWATCHES)
    card = {}
    for band, name in enumerate(SWATCHES):
        centre_y = top + (band + .5) * band_height
        row_origin = min(rows, key=lambda y: abs(y + cell_px / 2 - centre_y))
        picked = []
        for fraction in (.15, .5, .85):
            target_x = left + (right - left + 1) * fraction
            x_origin = min(cols, key=lambda x: abs(x + cell_px / 2 - target_x))
            picked.append(_cell_key(x_origin, row_origin))
        card[name] = picked
    return card


def _normalise_card(raw_card, bounds, cell_px, shape):
    if raw_card is None:
        return _default_card(bounds, cell_px, shape)
    data = mapping(raw_card, "Work-card colour cells")
    rows, cols = _cell_origins(shape, cell_px)
    valid_origins = {(x, y) for y in rows for x in cols}
    left, top, right, bottom = bounds
    card = {}
    for name in SWATCHES:
        keys = sequence(data.get(name, []), f"Work-card {name} cells", 1, 12)
        normalised = []
        for key in keys:
            x, y = _parse_cell_key(key)
            if (x, y) not in valid_origins:
                raise InputError(f"Cell {key} is not on the {cell_px} px work-card grid.")
            if not (left <= x and x + cell_px - 1 <= right and top <= y and y + cell_px - 1 <= bottom):
                raise InputError(f"Cell {key} lies outside the marked work-card window.")
            normalised.append(_cell_key(x, y))
        card[name] = list(dict.fromkeys(normalised))
    return card


def _control_card(raw_cells, bounds, cell_px, shape):
    if not raw_cells:
        return []
    rows, cols = _cell_origins(shape, cell_px)
    valid_origins = {(x, y) for y in rows for x in cols}
    left, top, right, bottom = bounds
    result = []
    for key in sequence(raw_cells, "X-only control strip cells", 1, 12):
        x, y = _parse_cell_key(key)
        if (x, y) not in valid_origins:
            raise InputError(f"Control cell {key} is not on the {cell_px} px work-card grid.")
        if not (left <= x and x + cell_px - 1 <= right and top <= y and y + cell_px - 1 <= bottom):
            raise InputError(f"Control cell {key} lies outside the marked work-card window.")
        result.append(_cell_key(x, y))
    return list(dict.fromkeys(result))


def read_card(frame, bounds, card, cell_px):
    """Median measured colour of every named cell, keeping whole-cell gaps."""
    readings = {name: [] for name in SWATCHES}
    cell_info = {}
    for name, keys in card.items():
        for key in keys:
            x, y = _parse_cell_key(key)
            patch = np.s_[y:y + cell_px, x:x + cell_px]
            pixels = frame.rgb[patch][frame.valid[patch]]
            if not len(pixels):
                cell_info[key] = {"cell": key, "observed_sites": 0, "rgb": None}
                continue
            median = np.median(pixels.astype(float), axis=0)
            cell_info[key] = {
                "cell": key, "observed_sites": int(len(pixels)),
                "rgb": [int(round(value)) for value in median],
            }
            readings[name].append(median)
    swatches = {}
    for name in SWATCHES:
        measured = readings[name]
        if not measured:
            swatches[name] = {"cells": card[name], "measured_cells": 0, "rgb": None,
                              "linear": None, "code": None}
            continue
        rgb = np.median(np.stack(measured), axis=0)
        swatches[name] = {
            "cells": card[name], "measured_cells": len(measured),
            "rgb": [rounded(value, 3) for value in rgb],
            "linear": [rounded(value, 6) for value in srgb_to_linear(rgb)], "code": None,
        }
    return swatches, cell_info


def _swatch_codes(swatches, step):
    result = {}
    for name, entry in swatches.items():
        if entry["rgb"] is None:
            result[name] = None
        else:
            code, _ = quantize(np.asarray(entry["rgb"], dtype=float), step)
            result[name] = [int(value) for value in code]
    return result


def ground_linear(swatches):
    grounds = []
    for name in GROUNDS:
        entry = swatches[name]
        if entry["linear"] is None:
            return None
        grounds.append(np.asarray(entry["linear"], dtype=float))
    return np.stack(grounds)


def mixture(grounds, fx, fy):
    """Area-share weighted mixture of the four grounds in linear light."""
    fx = np.asarray(fx, dtype=float)
    fy = np.asarray(fy, dtype=float)
    shares = np.stack([
        (1 - fx) * (1 - fy),
        fx * (1 - fy),
        (1 - fx) * fy,
        fx * fy,
    ], axis=-1)
    return np.einsum("...g,gk->...k", shares, grounds), shares


def x_only_mixture(grounds, fx):
    """Control strip colour: paper white and solid X only, at coverage fx."""
    fx = np.asarray(fx, dtype=float)
    return (1 - fx)[..., None] * grounds[0] + fx[..., None] * grounds[1]


def _grid(resolution):
    values = np.linspace(0.0, 1.0, resolution + 1)
    fy, fx = np.meshgrid(values, values)
    return fx, fy


def _booth_label(frame, index):
    kind = "standard viewing booth" if index == 0 else f"loan booth {index}"
    return text_value(frame.metadata.name, "Booth capture name", 104) or kind


def evaluate_booth(swatches, step, tolerance, resolution):
    legacy = swatches["legacy"]
    grounds = ground_linear(swatches)
    missing = [name for name in SWATCHES if swatches[name]["rgb"] is None]
    if grounds is None or legacy["rgb"] is None:
        return {"status": "missing", "missing_swatches": missing, "feasible": [],
                "feasible_envelope": None, "legacy_code": None}
    fx_grid, fy_grid = _grid(resolution)
    predicted_linear, _ = mixture(grounds, fx_grid, fy_grid)
    predicted_rgb = linear_to_srgb(predicted_linear)
    legacy_rgb = np.asarray(legacy["rgb"], dtype=float)
    delta = np.abs(
        np.rint(predicted_rgb / step).astype(int) - np.rint(legacy_rgb / step).astype(int)
    )
    worst = delta.max(axis=-1)
    passed = worst <= tolerance
    fx_flat, fy_flat, worst_flat = fx_grid[passed], fy_grid[passed], worst[passed]
    order = np.lexsort((fy_flat, fx_flat, worst_flat))
    sample_limit = 64
    feasible = [
        {"fx": rounded(float(fx_flat[i]), 5), "fy": rounded(float(fy_flat[i]), 5),
         "max_code_delta": int(worst_flat[i])}
        for i in order[:sample_limit]
    ]
    envelope = None
    if feasible:
        envelope = {
            "fx_min": rounded(float(fx_flat.min()), 5), "fx_max": rounded(float(fx_flat.max()), 5),
            "fy_min": rounded(float(fy_flat.min()), 5), "fy_max": rounded(float(fy_flat.max()), 5),
            "total_feasible_points": int(passed.sum()),
        }
    return {
        "status": "feasible" if feasible else "infeasible",
        "missing_swatches": missing, "feasible": feasible, "feasible_envelope": envelope,
        "legacy_code": _swatch_codes(swatches, step)["legacy"],
        "delta_grid": delta, "passed_grid": passed,
    }


def _ratio_prediction(grounds, fx, fy, step):
    linear, shares = mixture(grounds, np.asarray(fx), np.asarray(fy))
    rgb = linear_to_srgb(linear)
    code, _ = quantize(rgb, step)
    return rgb, code, [rounded(float(value), 5) for value in shares]


def _cell_pixel_mask(shape, keys, cell_px):
    mask = np.zeros(shape, dtype=bool)
    for key in keys:
        x, y = _parse_cell_key(key)
        mask[y:y + cell_px, x:x + cell_px] = True
    return mask


def spot_colour_ledger(frames, options):
    if not 2 <= len(frames) <= 3:
        raise InputError("Photograph the colour card under the standard booth and one or two loan booths.")
    reference = frames[0]
    for frame in frames[1:]:
        same_grid(reference, frame)
    cell_px = integer(options.get("cell_px", 14), "Work-card cell size (px)", 3, 120)
    half_code = integer(options.get("half_code", DEFAULT_HALF_CODE), "Camera half-code quantisation", 1, 64)
    step = _step(half_code)
    tolerance = integer(options.get("code_tolerance", DEFAULT_TOLERANCE), "Allowed camera code difference", 0, 32)
    resolution = integer(options.get("ratio_resolution", DEFAULT_RESOLUTION), "Coverage grid resolution", 8, 48)
    bounds = checked_box(reference, options["bounds_xyxy"]) if options.get("bounds_xyxy") else box_for(reference, options)
    card = _normalise_card(options.get("swatch_cells"), bounds, cell_px, reference.shape)
    control_cells = _control_card(options.get("control_cells"), bounds, cell_px, reference.shape)

    booths = []
    all_cards = []
    for index, frame in enumerate(frames):
        swatches, cell_info = read_card(frame, bounds, card, cell_px)
        for entry in swatches.values():
            entry["code"] = _swatch_codes({"v": entry}, step)["v"]
        evaluation = evaluate_booth(swatches, step, tolerance, resolution)
        booths.append({"booth": _booth_label(frame, index), "kind": "standard" if index == 0 else "loan",
                       "swatches": swatches, "evaluation": evaluation, "cells": cell_info})
        all_cards.append(swatches)

    standard = booths[0]["evaluation"]
    standard_grounds = ground_linear(all_cards[0])
    usable = standard["status"] == "feasible"
    recommended = None
    base_shares = []
    if usable:
        fx_grid, fy_grid = _grid(resolution)
        score = np.zeros_like(fx_grid, dtype=float)
        for weight, booth in zip([2] + [1] * (len(booths) - 1), booths):
            evaluation = booth["evaluation"]
            if evaluation["status"] == "missing":
                continue
            score += weight * evaluation["delta_grid"].sum(axis=-1)
        score += np.where(standard["passed_grid"], 0.0, 1e6)
        best = np.unravel_index(np.argmin(score), score.shape)
        fx_best, fy_best = float(fx_grid[best]), float(fy_grid[best])
        recommended = {"fx": rounded(fx_best, 5), "fy": rounded(fy_best, 5)}
        _, _, base_shares = _ratio_prediction(standard_grounds, fx_best, fy_best, step)
        base_shares = [{"ground": name, "area_share": value} for name, value in zip(GROUNDS, base_shares)]
        reason = "The standard booth match is achievable; review the loan-booth delivery choices before saving."
    else:
        reason = ("The standard viewing booth cannot match its own legacy colour at any coverage pair; "
                  "do not open this reprint ticket.")

    deliverable, drift, booth_rows = [], [], []
    for index, booth in enumerate(booths):
        evaluation = booth["evaluation"]
        row = {
            "booth": booth["booth"], "kind": booth["kind"], "status": evaluation["status"],
            "missing_swatches": evaluation["missing_swatches"],
            "feasible_coverage_points": evaluation["feasible_envelope"]["total_feasible_points"]
            if evaluation["feasible_envelope"] else 0,
            "feasible_envelope": evaluation.get("feasible_envelope"),
        }
        if recommended is not None and evaluation["status"] != "missing":
            grounds = ground_linear(all_cards[index])
            rgb, code, _ = _ratio_prediction(grounds, recommended["fx"], recommended["fy"], step)
            channel_delta, worst = code_departure(np.asarray(booth["swatches"]["legacy"]["rgb"], dtype=float), rgb, step)
            row.update({
                "predicted_code": [int(v) for v in code], "legacy_code": evaluation["legacy_code"],
                "channel_code_delta": [int(v) for v in channel_delta],
                "max_code_delta": worst, "within_tolerance": bool(worst <= tolerance),
            })
            if worst <= tolerance:
                deliverable.append(booth["booth"])
            else:
                drift.append({"booth": booth["booth"], "kind": booth["kind"],
                              "channel_code_delta": [int(v) for v in channel_delta], "max_code_delta": worst})
        elif evaluation["status"] == "missing":
            drift.append({"booth": booth["booth"], "kind": booth["kind"],
                          "channel_code_delta": None, "max_code_delta": None,
                          "missing_swatches": evaluation["missing_swatches"]})
        booth_rows.append(row)

    known_names = [booth["booth"] for booth in booths]
    booth_grounds = []
    for swatches in all_cards:
        grounds = ground_linear(swatches)
        booth_grounds.append(None if grounds is None else [[rounded(float(v), 6) for v in row] for row in grounds])
    if options.get("promised_booths") is not None:
        promised = sequence(options.get("promised_booths"), "Promised delivery booths", 1, len(booths))
        for name in promised:
            member(name, known_names, "Promised delivery booth")
        if booths[0]["booth"] not in promised:
            raise InputError("The workshop standard booth must always be a promised delivery booth.")
    else:
        promised = [name for name in known_names if name == known_names[0] or name in deliverable]

    guidance = {
        "title": text_value(options.get("worksheet_label", "Spot-colour reprint card"), "Work card note", 104),
        "bounds_xyxy": bounds, "grid": list(reference.shape), "orientation": reference.metadata.orientation,
        "scale_mm": reference.metadata.mm_per_pixel, "cell_px": cell_px, "half_code": half_code,
        "code_step": step, "code_tolerance": tolerance, "ratio_resolution": resolution,
        "swatch_cells": card, "control_cells": control_cells,
        "booth_names": known_names, "booth_grounds_linear": booth_grounds,
        "promised_booths": promised, "recommended_ratio": recommended,
    }
    swatch_tables = [
        {"booth": booth["booth"], "swatch": name,
         "measured_cells": booth["swatches"][name]["measured_cells"],
         "camera_code": _swatch_codes(booth["swatches"], step)[name]}
        for booth in booths for name in SWATCHES
    ]
    missing_cells = sum(
        1 for booth in booths for name in SWATCHES for key in card[name]
        if booth["cells"][key]["observed_sites"] == 0
    )
    report = {
        "title": "Transfer paper spot-colour ledger",
        "annotation": box_members(reference.shape, bounds)[1],
        "legend": ("Coverage pairs mix the four measured ground colours by area share in linear light; "
                   "whole unmeasured cells stay missing and never borrow substitute colours."),
        "statistics": {
            "light_booths": len(booths),
            "assessable_booths": sum(b["evaluation"]["status"] != "missing" for b in booths),
            "missing_cell_count": missing_cells, "code_step": step, "allowed_code_delta": tolerance,
            "standard_feasible_points": standard["feasible_envelope"]["total_feasible_points"]
            if standard["feasible_envelope"] else 0,
            "recommended_fx": recommended["fx"] if recommended else None,
            "recommended_fy": recommended["fy"] if recommended else None,
            "deliverable_booth_count": len(deliverable),
        },
        "booths": booth_rows, "swatch_readings": swatch_tables, "base_shares": base_shares,
        "recommended_ratio": recommended, "deliverable_booths": deliverable, "loan_drift": drift,
        "decision": {"usable": usable, "reason": reason}, "guidance": guidance,
    }
    arrays = _ledger_planes(reference, card, cell_px, all_cards[0], standard_grounds,
                            recommended, step, tolerance)
    return report, arrays


def _ledger_planes(frame, card, cell_px, standard_swatches, grounds, recommended, step, tolerance):
    legacy_region = _cell_pixel_mask(frame.shape, card["legacy"], cell_px)
    measured = legacy_region & frame.valid
    main = np.full(frame.shape, np.nan)
    selection = np.zeros(frame.shape, dtype=bool)
    unusual = np.zeros(frame.shape, dtype=bool)
    gaps = np.zeros(frame.shape, dtype=bool)
    for name, keys in card.items():
        if standard_swatches[name]["rgb"] is None:
            gaps |= _cell_pixel_mask(frame.shape, keys, cell_px) & ~frame.valid
    if recommended is not None and grounds is not None:
        rgb, _, _ = _ratio_prediction(grounds, recommended["fx"], recommended["fy"], step)
        delta, _ = code_departure(frame.rgb.astype(float), rgb, step)
        worst = delta.max(axis=-1)
        main[measured] = worst[measured]
        selection[measured] = worst[measured] <= tolerance
        unusual[measured] = worst[measured] > tolerance
    else:
        main[measured] = 0.0
        selection[measured] = True
    return {"main": main, "support": measured, "selection": selection, "unusual": unusual, "gaps": gaps}


def _read_control_strip(frame, control_cells, cell_px):
    medians = []
    for key in control_cells:
        x, y = _parse_cell_key(key)
        patch = np.s_[y:y + cell_px, x:x + cell_px]
        pixels = frame.rgb[patch][frame.valid[patch]]
        if len(pixels):
            medians.append(np.median(pixels.astype(float), axis=0))
    if not medians:
        return None
    return np.median(np.stack(medians), axis=0)


def spot_colour_repeat(frames, options):
    guide = mapping(options.get("spot_colour_finding"), "Saved spot-colour ticket")
    grid = sequence(guide.get("grid"), "Saved work-card grid", 2, 2)
    if not 1 <= len(frames) <= 3:
        raise InputError("Accept the return with the standard booth capture and any promised loan booth captures.")
    for frame in frames:
        if list(frame.shape) != grid or frame.metadata.orientation != guide.get("orientation"):
            raise InputError("Use the same work-card raster and orientation as the saved ticket.")
        if abs(frame.metadata.mm_per_pixel / float(guide.get("scale_mm", 0)) - 1) > .005:
            raise InputError("Keep the saved work-card pixel spacing for the return capture.")
    cell_px = integer(guide.get("cell_px", 14), "Saved work-card cell size", 3, 120)
    step = integer(guide.get("code_step", 2 * int(guide.get("half_code", DEFAULT_HALF_CODE))),
                   "Saved camera code step", 2, 128)
    tolerance = integer(guide.get("code_tolerance", DEFAULT_TOLERANCE), "Saved allowed code difference", 0, 32)
    resolution = integer(guide.get("ratio_resolution", DEFAULT_RESOLUTION), "Saved coverage resolution", 8, 48)
    bounds = checked_box(frames[0], guide.get("bounds_xyxy"))
    card = _normalise_card(guide.get("swatch_cells"), bounds, cell_px, frames[0].shape)
    control_cells = _control_card(guide.get("control_cells"), bounds, cell_px, frames[0].shape)
    if not control_cells:
        raise InputError("The saved work card has no X-only control strip cells to accept the return.")
    all_booth_names = sequence(guide.get("booth_names"), "Saved booth names", 1, 3)
    if len(frames) > len(all_booth_names):
        raise InputError("More return captures than the booths recorded on the saved ticket.")
    booth_names = all_booth_names[:len(frames)]
    promised = sequence(guide.get("promised_booths"), "Promised delivery booths", 1, 3)
    all_grounds = sequence(guide.get("booth_grounds_linear"), "Saved work-card ink grounds",
                           len(all_booth_names), len(all_booth_names))
    stored_grounds = all_grounds[:len(frames)]
    fx_grid, fy_grid = _grid(resolution)
    fx_axis = fx_grid[:, 0]

    booth_results = []
    for index, frame in enumerate(frames):
        swatches, _ = read_card(frame, bounds, card, cell_px)
        for entry in swatches.values():
            if entry["rgb"] is not None:
                code, _ = quantize(np.asarray(entry["rgb"], dtype=float), step)
                entry["code"] = [int(v) for v in code]
        if stored_grounds[index] is None:
            booth_results.append({
                "booth": booth_names[index], "kind": "standard" if index == 0 else "loan",
                "status": "incomplete",
                "missing_swatches": ["work-card ground colours were not all measured"],
                "control_readable": False,
            })
            continue
        grounds = np.asarray(stored_grounds[index], dtype=float)
        legacy_rgb = None if swatches["legacy"]["rgb"] is None else np.asarray(swatches["legacy"]["rgb"], dtype=float)
        control_pixels = _read_control_strip(frame, control_cells, cell_px)
        if legacy_rgb is None or control_pixels is None:
            booth_results.append({
                "booth": booth_names[index], "kind": "standard" if index == 0 else "loan",
                "status": "incomplete",
                "missing_swatches": [] if legacy_rgb is not None else ["finished patch"],
                "control_readable": control_pixels is not None,
            })
            continue
        predicted_linear, _ = mixture(grounds, fx_grid, fy_grid)
        predicted_rgb = linear_to_srgb(predicted_linear)
        patch_delta = np.abs(
            np.rint(predicted_rgb / step).astype(int) - np.rint(legacy_rgb / step).astype(int)
        ).max(axis=-1)
        patch_passed = patch_delta <= tolerance
        strip_rgb = linear_to_srgb(x_only_mixture(grounds, fx_axis))
        strip_delta = np.abs(
            np.rint(strip_rgb / step).astype(int) - np.rint(control_pixels / step).astype(int)
        ).max(axis=-1)
        strip_passed = strip_delta <= tolerance
        strip_fx = fx_axis[strip_passed]
        joint = patch_passed & strip_passed.reshape(-1, 1)
        candidates = [
            {"fx": rounded(float(fx_grid[i, j]), 5), "fy": rounded(float(fy_grid[i, j]), 5),
             "patch_code_delta": int(patch_delta[i, j]), "strip_code_delta": int(strip_delta[i])}
            for i, j in zip(*np.nonzero(joint))
        ]
        patch_alone = [
            {"fx": rounded(float(fx_grid[i, j]), 5), "fy": rounded(float(fy_grid[i, j]), 5)}
            for i, j in zip(*np.nonzero(patch_passed))
        ]
        best_strip = int(strip_delta.argmin())
        booth_results.append({
            "booth": booth_names[index], "kind": "standard" if index == 0 else "loan",
            "status": "assessed", "missing_swatches": [],
            "strip_best_fx": rounded(float(fx_axis[best_strip]), 5),
            "strip_min_code_delta": int(strip_delta[best_strip]),
            "strip_explained": bool(strip_passed.any()),
            "strip_fx_range": [rounded(float(strip_fx.min()), 5), rounded(float(strip_fx.max()), 5)]
            if strip_fx.size else None,
            "patch_explained": bool(patch_passed.any()),
            "same_run_candidates": candidates, "patch_alone_candidates": patch_alone,
            "control_code": quantize(control_pixels, step)[0].astype(int).tolist(),
            "finished_patch_code": quantize(legacy_rgb, step)[0].astype(int).tolist(),
        })

    outcome, reason, usable = _classify_outcome(booth_results, promised)
    candidate_ratios = _shared_candidates(booth_results)
    report = {
        "title": "Transfer paper spot-colour repeat",
        "annotation": box_members(frames[0].shape, bounds)[1],
        "legend": ("The finished patch and the X-only control strip must both be explained by one achievable "
                   "coverage pair under every promised booth before the reprint can be verified."),
        "statistics": {
            "return_booths": len(frames), "code_step": step, "allowed_code_delta": tolerance,
            "explanatory_ratio_count": len(candidate_ratios), "outcome": outcome,
        },
        "booth_checks": booth_results, "candidate_ratios": candidate_ratios,
        "saved_recommended_ratio": guide.get("recommended_ratio"),
        "decision": {"usable": usable, "reason": reason, "outcome": outcome},
    }
    arrays = _repeat_planes(frames[0], card, control_cells, cell_px, booth_results,
                            step, tolerance, stored_grounds[0])
    return report, arrays


def _classify_outcome(results, promised):
    if any(row["status"] == "incomplete" for row in results):
        return ("incomplete-evidence",
                "A required solid patch or work-card cell is unmeasured; more return evidence is needed before deciding.",
                False)
    for row in results:
        if not row["strip_explained"] or not row["patch_explained"]:
            return ("colour-drift",
                    f"Under {row['booth']} no achievable coverage reproduces the printed patches within the code tolerance; "
                    "the run has drifted from the ticket.",
                    False)
    for row in results:
        if not row["same_run_candidates"]:
            low, high = row["strip_fx_range"]
            return ("inconsistent-run",
                    f"Under {row['booth']} the finished patch and the X-only strip imply different X coverages "
                    f"(strip fx {low} to {high}); the two patches do not look like one print run.",
                    False)
    captured = {row["booth"] for row in results}
    unpromised = captured - set(promised)
    if unpromised:
        return ("colour-drift",
                f"Captured booth {sorted(unpromised)[0]} is not among the promised delivery booths and still had to pass.",
                False)
    return ("accepted",
            "One or more achievable coverage pairs explain both return patches under the standard booth and every captured promised loan booth.",
            True)


def _shared_candidates(results):
    assessed = [row for row in results if row.get("same_run_candidates")]
    if not assessed:
        return []
    common = {(c["fx"], c["fy"]) for c in assessed[0]["same_run_candidates"]}
    for row in assessed[1:]:
        common &= {(c["fx"], c["fy"]) for c in row["same_run_candidates"]}
    return [{"fx": fx, "fy": fy} for fx, fy in sorted(common)]


def _repeat_planes(frame, card, control_cells, cell_px, booth_results, step, tolerance, standard_grounds):
    standard = next((row for row in booth_results if row["kind"] == "standard"), None)
    region = _cell_pixel_mask(frame.shape, card["legacy"] + control_cells, cell_px)
    measured = region & frame.valid
    main = np.zeros(frame.shape)
    main[~measured] = np.nan
    selection = np.zeros(frame.shape, dtype=bool)
    unusual = np.zeros(frame.shape, dtype=bool)
    gaps = region & ~frame.valid
    if standard is not None and standard["status"] == "assessed" and standard["same_run_candidates"]:
        chosen = standard["same_run_candidates"][0]
        if standard_grounds is not None:
            grounds = np.asarray(standard_grounds, dtype=float)
            predicted_rgb, _, _ = _ratio_prediction(grounds, chosen["fx"], chosen["fy"], step)
            delta, _ = code_departure(frame.rgb.astype(float), predicted_rgb, step)
            worst = delta.max(axis=-1)
            main[measured] = worst[measured]
            selection[measured] = worst[measured] <= tolerance
            unusual[measured] = worst[measured] > tolerance
    else:
        unusual[measured] = True
    return {"main": main, "support": measured, "selection": selection, "unusual": unusual, "gaps": gaps}
