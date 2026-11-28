"""Procedural dot transfer plates and independent press receipts."""
from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image, ImageDraw

from .frame import Frame, Scene


WIDTH, HEIGHT = 466, 288
TRAINING_SOURCE = "transferfolio-register-t11-v1"
TRAINING_LABEL = "T-11 · Pigment registers and press receipts"

# 2x3 ordered red-ink screen demo register.
SCREEN_COLUMNS = (150, 233, 316)
SCREEN_ROWS = (104, 188)
SCREEN_CENTERS = [(x, y) for y in SCREEN_ROWS for x in SCREEN_COLUMNS]
SCREEN_RED = (201, 47, 43)
SCREEN_PAPER = (236, 231, 214)
SCREEN_UNMEASURED = (148, 156, 163)
# Saved inking order fitting the hand-corrected stages (one of six tied candidates).
SCREEN_ORDER = (2, 1, 5, 6, 3, 4)


def register_photo(index):
    y, x = np.indices((HEIGHT, WIDTH))
    chart = np.full((HEIGHT, WIDTH, 3), [55, 63, 60], dtype=float)
    sheet = (x >= 42) & (x <= 427) & (y >= 39) & (y <= 248)
    grain = 2.1 * np.sin(x / 12) + 3.3 * np.cos((x + y) / 17) + 2 * np.cos(y / 15)
    chart[sheet] = [210, 207, 191]
    chart[sheet] += grain[sheet, None]
    donors = (2, 1, 1) if index == 0 else (0, 0, 1) if index == 1 else (1, 0, 0)
    receivers = (0, 0, 0) if index == 0 else (1, 1, 1)
    contacts = ((True, True, False), (False, False, True), (False, False, True))
    red, green, blank = [207, 59, 54], [49, 198, 62], [140, 140, 138]
    for col, donor, receiver, row in zip((175,201,227), donors, receivers, contacts):
        for py, count in ((90,donor),(186,receiver)):
            chart[(x >= col-6) & (x <= col+7) & (abs(y-py) <= 4)] = [139, 137, 128]
            for site in range(2):
                chart[(x == col+site) & (y == py)] = red if site < count else blank
        for c, flag in enumerate(row):
            chart[(x == col+c) & (y == 130)] = green if flag else blank
    dark = (x - 79) ** 2 + (y - 188) ** 2 < 70
    chart[dark] = [64, 65, 58]
    for col, color in ((76, [53, 101, 152]), (387, [163, 91, 61]), (409, [101, 140, 114])):
        chart[(abs(x - col) < 8) & (y >= 52) & (y <= 61)] = color
    result = Image.fromarray(np.rint(chart.clip(0, 255)).astype(np.uint8))
    draw = ImageDraw.Draw(result)
    draw.text((85, 49), "T-11 / PIGMENT REGISTER", fill=(69, 73, 60))
    draw.text((105, 220), "DONOR DOTS    /    CONTACT CARD    /    IMPRESSIONS", fill=(69, 73, 60))
    return np.asarray(result)


def screen_photo(stage_index, observed, unmeasured_sites, label):
    """One hand-corrected red ink tone sample on the shared 2x3 screen register."""
    y, x = np.indices((HEIGHT, WIDTH))
    chart = np.full((HEIGHT, WIDTH, 3), [52, 58, 55], dtype=float)
    sheet = (x >= 58) & (x <= 408) & (y >= 48) & (y <= 246)
    grain = 1.8 * np.sin(x / 11) + 2.4 * np.cos((x + y) / 19)
    chart[sheet] = [214, 210, 196]
    chart[sheet] += grain[sheet, None]
    valid = np.ones((HEIGHT, WIDTH), dtype=bool)
    for index, (cx, cy) in enumerate(SCREEN_CENTERS, start=1):
        box = (abs(x - cx) <= 11) & (abs(y - cy) <= 9)
        chart[box] = SCREEN_RED if observed[index - 1] else SCREEN_PAPER
        if index in unmeasured_sites:
            chart[box] = SCREEN_UNMEASURED
            valid[box] = False
    result = Image.fromarray(np.rint(chart.clip(0, 255)).astype(np.uint8))
    draw = ImageDraw.Draw(result)
    draw.text((74, 58), "T-11 / RED INK SCREEN · " + label, fill=(62, 66, 56))
    for index, (cx, cy) in enumerate(SCREEN_CENTERS, start=1):
        draw.text((cx - 4, cy + 12), str(index), fill=(62, 66, 56))
    return np.asarray(result), valid


def screen_frames(when):
    # Hand-corrected originals: stages 1-3, with one unmeasured cell each.
    # The three observed red sets admit exactly six zero-error inking orders,
    # so the inspector must choose the actual screen from the tied candidates.
    plans = (
        (1, (False, True, False, False, False, False), {4}),
        (2, (True, True, False, False, True, False), {5}),
        (3, (True, True, False, False, True, False), {6}),
    )
    frames = []
    for offset, (stage, observed, gaps) in enumerate(plans):
        label = f"STAGE {stage} ORIGINAL"
        photo, valid = screen_photo(stage, observed, gaps, label)
        scene = Scene.read({
            "name": f"T-11 · Red ink tone sample stage {stage}",
            "captured_at": (when + timedelta(minutes=24 + offset * 5)).isoformat(),
            "orientation": "upright", "light_mode": "reflected",
            "instrument": "T-11 registered pigment camera",
            "specimen_kind": "transfer-paper", "specimen_part": "paper-patch",
            "mm_per_pixel": .1,
            "notes": "Hand-corrected red ink tone sample on the shared ordered screen register.",
        }, synthetic=True)
        frames.append(Frame(photo, valid, scene))

    # Test-print repeat: same-direction tone strip, six observed sites.
    # The first two sites of the saved order are inked; the photo must itself
    # exclude the reverse ordering for the queried pair (sites 1 and 5).
    repeat_observed = tuple(site in SCREEN_ORDER[:2] for site in range(1, 7))
    photo, valid = screen_photo(2, repeat_observed, set(), "TEST PRINT REPEAT")
    scene = Scene.read({
        "name": "T-11 · Screen test-print repeat",
        "captured_at": (when + timedelta(minutes=42)).isoformat(),
        "orientation": "upright", "light_mode": "reflected",
        "instrument": "T-11 registered pigment camera",
        "specimen_kind": "print-receipt", "specimen_part": "paper-patch",
        "mm_per_pixel": .1,
        "notes": "Independent test-print plate for checking the saved inking order.",
    }, synthetic=True)
    frames.append(Frame(photo, valid, scene))
    return frames


def survey_frames():
    when = datetime(2026, 11, 28, 9, 0, tzinfo=timezone.utc)
    labels = ("T-11 · Original donor register", "T-11 · Full press receipt",
              "T-11 · Review press receipt", "T-11 · Paper stock reference")
    frames = []
    for index, name in enumerate(labels):
        native = np.ones((HEIGHT, WIDTH), dtype=bool)
        if index in (1, 2):
            native[226:230, 61 + index * 13:73 + index * 13] = False
        scene = Scene.read({
            "name": name, "captured_at": (when + timedelta(minutes=index * 5)).isoformat(),
            "orientation": "upright", "light_mode": "reflected", "instrument": "T-11 registered pigment camera",
            "specimen_kind": "donor-register" if index == 0 else "print-receipt" if index < 3 else "transfer-paper",
            "specimen_part": "transfer-field", "mm_per_pixel": .1,
            "notes": "Procedurally generated visible whole pigment dots and separate detector support.",
        }, synthetic=True)
        frames.append(Frame(register_photo(index), native, scene))
    frames.extend(screen_frames(when))
    return frames
