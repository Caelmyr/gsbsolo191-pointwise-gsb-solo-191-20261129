"""Original pigment-dot and contact-map readings for small transparent transfer cards."""
import numpy as np

from .colour import luminance_from_frame
from .cover import share
from .spatial import image_points, rectangle
from .values import InputError, integer, sequence, text_value


def box_for(frame, options):
    height, width = frame.shape
    bounds = options.get("points") or [[width * .17, height * .18], [width * .83, height * .82]]
    ys, xs = rectangle(bounds, frame.shape)
    return [int(xs.start), int(ys.start), int(xs.stop) - 1, int(ys.stop) - 1]


def box_members(shape, bounds):
    left, top, right, bottom = bounds
    mask = np.zeros(shape, dtype=bool)
    mask[top:bottom + 1, left:right + 1] = True
    return mask, [[left, top], [right, top], [right, bottom], [left, bottom]]


def checked_box(frame, raw):
    left, top, right, bottom = sequence(raw, "Saved detector bounds", 4, 4)
    height, width = frame.shape
    left = integer(left, "Original left", 0, width - 1)
    top = integer(top, "Original top", 0, height - 1)
    right = integer(right, "Original right", left, width - 1)
    bottom = integer(bottom, "Original bottom", top, height - 1)
    return [left, top, right, bottom]


def same_grid(current, reference):
    if current.shape != reference.shape or current.metadata.orientation != reference.metadata.orientation:
        raise InputError("Use the same transfer receipt raster and orientation.")
    if abs(current.metadata.mm_per_pixel / reference.metadata.mm_per_pixel - 1) > .005:
        raise InputError("Use the same calibrated register spacing in both captures.")


def scope_planes(frame, bounds):
    scope, outline = box_members(frame.shape, bounds)
    light, valid = luminance_from_frame(frame)
    return scope, outline, light, scope & valid


def coverage(scope, observed):
    return {"window_pixels": int(scope.sum()), "observed_pixels": int(observed.sum()),
            "original_coverage": share(observed.sum(), scope.sum())}


def native_pixel(frame, light, x, y):
    valid = bool(frame.valid[y, x])
    return {"x": x, "y": y, "original": valid,
            "rgb": frame.rgb[y, x].astype(int).tolist() if valid else None,
            "linear_light": float(light[y, x]) if valid else None}


def original_points(frame, bounds, raw, count, description):
    left, top, right, bottom = bounds
    parsed = np.rint(image_points(raw, frame.shape, description, count, count)).astype(int).tolist()
    if len({tuple(p) for p in parsed}) != len(parsed):
        raise InputError("Use independent original points for the marked dots.")
    if any(not left <= x <= right or not top <= y <= bottom for x, y in parsed):
        raise InputError("Keep each register site in the original marked window.")
    return parsed


def default_panels(bounds):
    left, top, right, bottom = bounds
    width, height = right - left, bottom - top

    def sites(x_fraction, y_fraction, count):
        x, y = round(left + width * x_fraction), round(top + height * y_fraction)
        return [[x + dx, y] for dx in range(count)]

    return {"donor_sites": [sites(x, .20, 2) for x in (.22,.42,.62)],
            "receiver_sites": [sites(x, .72, 2) for x in (.22,.42,.62)],
            "contact_sites": [sites(x, .45, 3) for x in (.22,.42,.62)]}


def station_sites(frame, bounds, options, field, count):
    options_for_field = options.get(field) or default_panels(bounds)[field]
    return [original_points(frame, bounds, sites, count, "Original register sites")
            for sites in sequence(options_for_field, "Three named register cells", 3, 3)]


def coded_sites(frame, light, positions, channel, separation):
    result = []
    for x, y in positions:
        sample = native_pixel(frame, light, x, y)
        color = sample["rgb"]
        active = color[channel] - max(c for i, c in enumerate(color) if i != channel) >= separation if color else None
        result.append({**sample, "active": active})
    return result


def cells(frame, light, site_rows, names, separation):
    result = []
    for name, locations in zip(names, site_rows):
        points = coded_sites(frame, light, locations, 0, separation)
        result.append({"cell": name, "dots_read": sum(r["original"] for r in points),
                       "actual_ink_dots": sum(r["active"] is True for r in points),
                       "points": points})
    return result


def select_records(shape, records):
    mask = np.zeros(shape,dtype=bool)
    for group in records:
        for point in group["points"]:
            mask[point["y"],point["x"]] = point["active"] is True
    return mask


def complete_counts(groups):
    return [rec["actual_ink_dots"] if rec["dots_read"] == len(rec["points"]) else None for rec in groups]


def transfer_ledger(frame, options):
    bounds = box_for(frame, options)
    scope, outline, light, measured = scope_planes(frame, bounds)
    donor_sites = station_sites(frame, bounds, options, "donor_sites", 2)
    receiver_sites = station_sites(frame, bounds, options, "receiver_sites", 2)
    contact_sites = station_sites(frame, bounds, options, "contact_sites", 3)
    separation = integer(options.get("ink_red_gap", 55), "Pigment detector tag separation", 1, 240)
    donors = cells(frame, light, donor_sites, "ABC", separation)
    contact = []
    for label, sites in zip("ABC", contact_sites):
        control_rows = coded_sites(frame, light, sites, 1, separation)
        contact.append({"donor": label, "points": [{**rec,"receiver": dst} for dst,rec in zip("XYZ",control_rows)]})
    label = text_value(options.get("worksheet_label", "Transfer register"), "Register note", 60)
    guide = {"worksheet_label": label, "bounds_xyxy": bounds, "grid": list(frame.shape), "orientation": frame.metadata.orientation,
             "source_scale_mm": frame.metadata.mm_per_pixel, "donor_sites": donor_sites,
             "receiver_sites": receiver_sites, "contact_sites": contact_sites, "ink_red_gap": separation,
             "original_donor_dots": complete_counts(donors),
             "original_contact_map": [[site["active"] for site in row["points"]] for row in contact]}
    return {
        "title": "Pigment transfer ledger", "annotation": outline, "donors": donors, "contact": contact,
        "statistics": {**coverage(scope, measured),"recorded_donor_dots":sum(row["actual_ink_dots"] for row in donors),
                       "measured_contact_marks":sum(site["original"] for row in contact for site in row["points"])},
        "guidance": guide,
        "legend": "Records original pigment transfer dots and the separately marked permissible contacts.",
    }, {"main":np.where(measured,light,np.nan),"support":measured,
        "selection":select_records(frame.shape,[*donors,*contact]),"uncertain":scope&~measured}


def balance_receipt(frame, options):
    guide = options.get("transfer_finding")
    if guide:
        if guide.get("grid") != list(frame.shape) or guide.get("orientation") != frame.metadata.orientation:
            raise InputError("Choose the original saved plate with this receipt raster.")
        if abs(float(guide.get("source_scale_mm", 0)) / frame.metadata.mm_per_pixel - 1) > .005:
            raise InputError("Keep the receipt scale of the registered plate.")
    bounds = checked_box(frame, guide["bounds_xyxy"]) if guide else box_for(frame, options)
    config = guide or options
    scope, outline, light, measured = scope_planes(frame, bounds)
    separation = integer(config.get("ink_red_gap",55),"Pigment detector tag separation",1,240)
    donor = cells(frame, light, station_sites(frame,bounds,config,"donor_sites",2), "ABC", separation)
    printed = cells(frame, light, station_sites(frame,bounds,config,"receiver_sites",2), "XYZ", separation)
    remaining = complete_counts(donor)
    start = guide.get("original_donor_dots") if guide else None
    missing = [before - after if before is not None and after is not None else None
               for before, after in zip(start, remaining)] if start else [None,None,None]
    for row,loss in zip(donor,missing):
        row["observed_donor_loss"] = loss
    known_total_loss = sum(missing) if all(n is not None for n in missing) else None
    return {
        "title":"Transfer balance receipt","annotation":outline,"remaining_donors":donor,"receivers":printed,
        "statistics":{**coverage(scope,measured),"observed_total_donor_loss":known_total_loss,
                      "remaining_ink_dots_read":sum(v["actual_ink_dots"] for v in donor),
                      "printed_ink_dots_read":sum(v["actual_ink_dots"] for v in printed),
                      "native_receipt_sites":sum(v["dots_read"] for v in [*donor,*printed])},
        "legend":"Reads the photographed remaining dots and prints. Before and after totals retain their acquisition support.",
    }, {"main":np.where(measured,light,np.nan),"support":measured,
        "selection":select_records(frame.shape,[*donor,*printed]),"uncertain":scope&~measured}


def native_ink_row(frame, options):
    bounds = box_for(frame, options)
    left, top, right, bottom = bounds
    row = integer(options.get("row", (top + bottom) // 2), "Original register row", top, bottom)
    scope, outline, light, measured = scope_planes(frame, [left,row,right,row])
    return {
        "title":"Native pigment row","annotation":outline,"statistics":coverage(scope,measured),
        "profile":[native_pixel(frame,light,x,row) for x in range(left,right+1)],
        "legend":"Displays original pigment receipt points and independently measured support.",
    }, {"main":np.where(measured,light,np.nan),"support":measured,"selection":measured,
        "uncertain":scope&~measured}
