"""Procedural two-separation spot-colour work cards and press return sheets."""
from datetime import datetime, timedelta, timezone

import numpy as np

from .colour import linear_to_srgb
from .frame import Frame, Scene
from .spot_colour import GROUNDS, SWATCHES, mixture, x_only_mixture


WIDTH, HEIGHT = 360, 300
SPOT_SOURCE = "transferfolio-spot-colour-t19-v1"
SPOT_LABEL = "T-19 · Two-ink spot-colour reprint cards"
CELL_PX = 20
CARD_LEFT, CARD_TOP, CARD_RIGHT, CARD_BOTTOM = 20, 20, 339, 239
CONTROL_ROW = 5
# The press actually ran slightly off the ledger's recommended pair, but both
# pairs remain achievable inside the work-card code tolerance.
TICKET_FX, TICKET_FY = 0.35, 0.60
RETURN_FX, RETURN_FY = 0.40, 0.55


def _base_linear_colours():
    """Linear-light ground colours measured under the standard booth."""
    return {
        "paper_white": np.array([0.86, 0.83, 0.74]),
        "x_solid": np.array([0.34, 0.12, 0.10]),
        "y_solid": np.array([0.14, 0.26, 0.38]),
        "overprint": np.array([0.045, 0.040, 0.050]),
    }


def _booth_transforms():
    """Per-booth diagonal gains and offsets applied in linear light."""
    return {
        "standard": (np.array([1.00, 1.00, 1.00]), np.array([0.000, 0.000, 0.000])),
        "loan-a": (np.array([1.05, 1.00, 0.92]), np.array([0.004, 0.002, 0.000])),
        "loan-b": (np.array([0.95, 1.03, 1.08]), np.array([0.000, 0.003, 0.006])),
    }


def _scene(name, when, kind, part):
    return Scene.read({
        "name": name, "captured_at": when.isoformat(),
        "orientation": "upright", "light_mode": "reflected",
        "instrument": "T-19 registered colour camera",
        "specimen_kind": kind, "specimen_part": part, "mm_per_pixel": .08,
        "notes": "Procedurally generated spot-colour swatch card with separate detector support.",
    }, synthetic=True)


def _cell_keys():
    """Five work-card swatch bands of three cells each, plus a return strip row."""
    columns = (60, 180, 280)
    rows = tuple(20 + band * 40 for band in range(6))
    card = {}
    for band, name in enumerate(SWATCHES):
        card[name] = [f"{x},{rows[band]}" for x in columns]
    control = [f"{x},{rows[CONTROL_ROW]}" for x in columns]
    return card, control, rows


def _paint_cells(canvas, keys, cell_px, rgb_value):
    for key in keys:
        x_text, y_text = key.split(",")
        x, y = int(x_text), int(y_text)
        canvas[y:y + cell_px, x:x + cell_px] = np.rint(rgb_value).clip(0, 255)


def _booth_colour(base_linear, transform):
    gain, offset = transform
    return linear_to_srgb(np.clip(base_linear * gain + offset, 0, 1))


def work_card_frame(booth_key, transform, base, when):
    card, _, _ = _cell_keys()
    canvas = np.full((HEIGHT, WIDTH, 3), 245, dtype=np.uint8)
    grounds = np.stack([base[name] for name in GROUNDS])
    legacy_linear, _ = mixture(grounds, TICKET_FX, TICKET_FY)
    colours = {name: _booth_colour(base[name], transform) for name in GROUNDS}
    colours["legacy"] = _booth_colour(legacy_linear, transform)
    for name in SWATCHES:
        _paint_cells(canvas, card[name], CELL_PX, colours[name])
    label = {
        "standard": "T-19 · Standard booth work card",
        "loan-a": "T-19 · Loan gallery A booth work card",
        "loan-b": "T-19 · Loan gallery B booth work card",
    }[booth_key]
    scene = _scene(label, when, "transfer-paper", "whole-specimen")
    return Frame(canvas, np.ones((HEIGHT, WIDTH), dtype=bool), scene)


def return_frame(booth_key, transform, base, when):
    card, control, rows = _cell_keys()
    canvas = np.full((HEIGHT, WIDTH, 3), 245, dtype=np.uint8)
    grounds = np.stack([base[name] for name in GROUNDS])
    finished_linear, _ = mixture(grounds, RETURN_FX, RETURN_FY)
    strip_linear = x_only_mixture(grounds, RETURN_FX)
    finished_rgb = _booth_colour(finished_linear, transform)
    strip_rgb = _booth_colour(strip_linear, transform)
    patch_keys = card["legacy"]
    _paint_cells(canvas, patch_keys, CELL_PX, finished_rgb)
    _paint_cells(canvas, control, CELL_PX, strip_rgb)
    label = {
        "standard": "T-19 · Standard booth return sheet",
        "loan-a": "T-19 · Loan gallery A return sheet",
        "loan-b": "T-19 · Loan gallery B return sheet",
    }[booth_key]
    scene = _scene(label, when, "print-receipt", "whole-specimen")
    return Frame(canvas, np.ones((HEIGHT, WIDTH), dtype=bool), scene)


def spot_colour_frames():
    base = _base_linear_colours()
    transforms = _booth_transforms()
    start = datetime(2026, 11, 29, 9, 0, tzinfo=timezone.utc)
    frames = []
    for index, booth_key in enumerate(("standard", "loan-a", "loan-b")):
        when = start + timedelta(minutes=index * 7)
        frames.append(work_card_frame(booth_key, transforms[booth_key], base, when))
    for index, booth_key in enumerate(("standard", "loan-a", "loan-b")):
        when = start + timedelta(minutes=45 + index * 7)
        frames.append(return_frame(booth_key, transforms[booth_key], base, when))
    return frames


def spot_colour_card_config():
    card, control, _ = _cell_keys()
    return {
        "cell_px": CELL_PX,
        "bounds_xyxy": [CARD_LEFT, CARD_TOP, CARD_RIGHT, CARD_BOTTOM],
        "swatch_cells": card, "control_cells": control,
        "half_code": 2, "code_tolerance": 1, "ratio_resolution": 20,
    }
