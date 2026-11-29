"""Positioning-hole comb reconstruction and finished-tape delivery checks.

An old paper-feed table overlaps a hole comb with its same-hole copy tape,
shifting station by station from the zero position and counting only truly
overlapping transparent holes; beyond the tape ends nothing shows through and
the tapes never wrap.  The old comb is lost, but its per-shift count chart
survives (zero shift is the total hole count).  ``plan_comb`` finds every
punch layout on the registered stock stations that reproduces those counts
and keeps the most whole original prints.  ``verify_comb`` checks a finished
tape from the independent product self-overlap card and the known check-comb
count card before a delivery is accepted.
"""

from .values import InputError, integer, mapping, member, sequence, text_value, value_range


MAX_STATIONS = 64
SOLUTION_LIMIT = 4096
NODE_BUDGET = 1000000
LISTED_TAPE_LIMIT = 64
DIRECTIONS = ("forward", "reverse")
SCALE_TOLERANCE = 0.005


def autocorrelation(holes, n):
    """Per-shift overlap counts of a hole set with its own copy, no wraparound."""
    bits = [1 if i in holes else 0 for i in range(n)]
    return [sum(bits[i] * bits[i + s] for i in range(n - s)) for s in range(n)]


def _solve(n, self_targets, check_targets, check_bits, allowed):
    """Every hole set matching the photographed per-shift counts.

    ``self_targets[s]`` is the required self-overlap count at shift ``s`` and
    ``check_targets[s]`` the required overlap with the known check comb shifted
    one station right per step; ``None`` marks a shift that was not
    photographed.  Returns the sorted hole tuples and whether the search was
    cut short by the solution or node budget.
    """
    g = check_bits or [0] * n
    g_suffix = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        g_suffix[i] = g_suffix[i + 1] + g[i]
    self_shifts = [s for s, t in enumerate(self_targets) if t is not None]
    check_shifts = [] if check_targets is None else [s for s, t in enumerate(check_targets) if t is not None]
    bits = [0] * n
    decided_self = [0] * n
    decided_check = [0] * n
    solutions = []
    state = {"nodes": 0, "cut": False}

    def decide(k, placed):
        if len(solutions) >= SOLUTION_LIMIT or state["nodes"] >= NODE_BUDGET:
            state["cut"] = True
            return
        state["nodes"] += 1
        if k == n:
            solutions.append(tuple(i for i, b in enumerate(bits) if b))
            return
        for v in ((1, 0) if allowed[k] else (0,)):
            bits[k] = v
            if v:
                for s in range(k + 1):
                    if bits[k - s]:
                        decided_self[s] += 1
                    if g[k - s]:
                        decided_check[s] += 1
            placed += v
            ok = True
            total = self_targets[0]
            if total is not None and (placed > total or placed + (n - 1 - k) < total):
                ok = False
            if ok:
                for s in self_shifts:
                    target = self_targets[s]
                    decided = decided_self[s]
                    undecided = (n - 1 - k) if s <= k else (n - s)
                    if decided > target or decided + undecided < target:
                        ok = False
                        break
            if ok:
                for s in check_shifts:
                    target = check_targets[s]
                    decided = decided_check[s]
                    lo = max(0, k - s + 1)
                    undecided = g_suffix[lo] - g_suffix[n - s] if lo <= n - s else 0
                    if decided > target or decided + undecided < target:
                        ok = False
                        break
            if ok:
                decide(k + 1, placed)
            if v:
                for s in range(k + 1):
                    if bits[k - s]:
                        decided_self[s] -= 1
                    if g[k - s]:
                        decided_check[s] -= 1
            placed -= v
            bits[k] = 0
            if state["cut"]:
                return

    decide(0, 0)
    return sorted(set(solutions)), state["cut"]


def _register(raw, n):
    colours = []
    for colour in sequence(raw, "Station colour register", n, n):
        colours.append(None if colour is None else text_value(colour, "Station colour", 40))
    return colours


def _chart(raw, n, label, pitch):
    """One photographed count card: per-shift count, feed direction and grid scale.

    A station left out or recorded with an empty count was not photographed;
    only a measured zero is stored as zero.
    """
    targets = [None] * n
    if raw is None:
        return targets, None
    direction = None
    seen = set()
    for item in sequence(raw, label, 0, n):
        point = mapping(item, label + " point")
        station = integer(point.get("station"), label + " station", 0, n - 1)
        if station in seen:
            raise InputError(f"Each shift appears once on a {label.lower()}.")
        seen.add(station)
        way = member(point.get("direction", "forward"), DIRECTIONS, label + " feed direction")
        scale = point.get("scale")
        if scale is not None:
            measured = value_range(scale, label + " grid scale", 0.001, 50)
            if abs(measured / pitch - 1) > SCALE_TOLERANCE:
                raise InputError(f"A {label.lower()} point uses a grid scale that differs from the ordered station pitch.")
        count = point.get("count")
        if count is None:
            continue
        if direction is None:
            direction = way
        elif direction != way:
            raise InputError(f"One {label.lower()} session reads the same tape in a single feed direction.")
        targets[station] = integer(count, label + " count", 0, n)
    return targets, direction


def _kept_patterns(colours, holes):
    punched = sorted({colours[i] for i in holes if colours[i] is not None})
    kept = sorted({c for c in colours if c is not None} - set(punched))
    return kept, punched


def plan_comb(options):
    """Punch layouts that reproduce the old comb counts on the registered stock.

    Returns ``None`` when no comb data is supplied so the plain paper ledger
    keeps its original behaviour.
    """
    counts_raw = options.get("comb_counts")
    colours_raw = options.get("station_colours")
    if counts_raw is None and colours_raw is None:
        return None
    if counts_raw is None or colours_raw is None:
        raise InputError("Give the old comb count chart and the station colour register together.")
    counts = [integer(v, "Old comb count", 0, MAX_STATIONS)
              for v in sequence(counts_raw, "Old comb count chart", 2, MAX_STATIONS)]
    n = len(counts)
    colours = _register(colours_raw, n)
    pitch = value_range(options.get("station_pitch_mm", 1.0), "Comb station pitch (mm)", 0.001, 50)
    allowed = [colour is not None for colour in colours]
    solutions, cut = _solve(n, counts, None, None, allowed)
    patterns = sorted({c for c in colours if c is not None})
    scored = []
    for holes in solutions:
        kept, punched = _kept_patterns(colours, holes)
        scored.append({"holes": list(holes), "preserved_patterns": kept, "punched_patterns": punched})
    best = max((len(row["preserved_patterns"]) for row in scored), default=None)
    optima = [row for row in scored if len(row["preserved_patterns"]) == best] if best is not None else []
    choice = integer(options.get("comb_choice", 0), "Comb alternative", 0, max(len(optima) - 1, 0)) if optima else None
    adopted = optima[choice] if optima else None
    comb = {
        "stations": n,
        "registered_stations": sum(allowed),
        "station_pitch_mm": pitch,
        "order_counts": counts,
        "station_colours": colours,
        "solution_total": len(solutions),
        "enumeration_complete": not cut,
        "pattern_total": len(patterns),
        "best_preserved": best,
        "choice": choice,
        "holes": adopted["holes"] if adopted else [],
        "reproduced_counts": autocorrelation(adopted["holes"], n) if adopted else None,
        "preserved_patterns": adopted["preserved_patterns"] if adopted else [],
        "punched_patterns": adopted["punched_patterns"] if adopted else [],
    }
    alternatives = [
        {**row, "choice": index, "adopted": adopted is not None and index == choice}
        for index, row in enumerate(optima[:LISTED_TAPE_LIMIT])
    ]
    statistics = {
        "comb_stations": n,
        "registered_stations": comb["registered_stations"],
        "comb_holes": counts[0],
        "comb_tapes": len(solutions),
        "patterns_total": len(patterns),
        "patterns_preserved": len(adopted["preserved_patterns"]) if adopted else None,
    }
    order = None
    decision = None
    if adopted is None:
        decision = {"usable": False,
                    "reason": "No punch layout on the registered stations reproduces the photographed old-comb counts."}
    elif cut:
        decision = {"usable": False,
                    "reason": "The count chart admits more punch layouts than the ledger can enumerate; narrow the station register."}
    else:
        order = {
            "stations": n,
            "station_pitch_mm": pitch,
            "comb_counts": counts,
            "station_colours": colours,
            "holes": adopted["holes"],
            "preserved_patterns": adopted["preserved_patterns"],
            "punched_patterns": adopted["punched_patterns"],
        }
    return {"comb": comb, "alternatives": alternatives, "statistics": statistics,
            "order": order, "decision": decision}


def _read_order(raw):
    order = mapping(raw, "Saved comb order")
    n = integer(order.get("stations"), "Comb order station count", 2, MAX_STATIONS)
    counts = [integer(v, "Comb order count", 0, n)
              for v in sequence(order.get("comb_counts"), "Comb order counts", n, n)]
    colours = _register(order.get("station_colours"), n)
    holes = tuple(sorted({integer(h, "Comb order hole", 0, n - 1)
                          for h in sequence(order.get("holes"), "Comb order holes", 0, n)}))
    promised = sorted({text_value(c, "Comb order promised pattern", 40)
                       for c in sequence(order.get("preserved_patterns"), "Comb order promised patterns", 0, n)})
    pitch = value_range(order.get("station_pitch_mm", 1.0), "Comb order station pitch", 0.001, 50)
    return {"stations": n, "comb_counts": counts, "station_colours": colours,
            "holes": holes, "promised_patterns": promised, "station_pitch_mm": pitch}


def _classify(holes, order):
    colours = order["station_colours"]
    off_register = [i for i in holes if colours[i] is None]
    reproduces = autocorrelation(holes, order["stations"]) == order["comb_counts"]
    punched = {colours[i] for i in holes if colours[i] is not None}
    broken = [c for c in order["promised_patterns"] if c in punched]
    row = {
        "holes": list(holes),
        "on_register": not off_register,
        "reproduces_comb": reproduces,
        "keeps_promises": not broken,
        "broken_promises": broken,
        "off_register_holes": off_register,
    }
    row["deliverable"] = row["on_register"] and row["reproduces_comb"] and row["keeps_promises"]
    return row


def verify_comb(order_raw, options):
    """Delivery check of a finished tape against the saved comb order.

    The received count cards come from the independent finished-product
    self-overlap session and the known check-comb session; only hole sets that
    explain both actual readings are considered, never the ordered drawing.
    """
    order = _read_order(order_raw)
    n = order["stations"]
    pitch = order["station_pitch_mm"]
    product_targets, _ = _chart(options.get("product_chart"), n, "Product self-overlap card", pitch)
    check_bits = None
    check_stations = None
    raw_comb = options.get("check_comb")
    if raw_comb is not None:
        listed = [integer(h, "Check comb hole station", 0, n - 1)
                  for h in sequence(raw_comb, "Check comb holes", 1, n)]
        if len(set(listed)) != len(listed):
            raise InputError("List each known check-comb hole station once.")
        check_stations = sorted(listed)
        check_bits = [1 if i in check_stations else 0 for i in range(n)]
    check_targets, direction = _chart(options.get("check_chart"), n, "Check-comb count card", pitch)
    product_readings = sum(t is not None for t in product_targets)
    check_readings = sum(t is not None for t in check_targets)
    if check_readings and check_bits is None:
        raise InputError("Give the known check-comb holes with the check-comb count card.")
    readings = product_readings + check_readings
    check = {
        "order_holes": list(order["holes"]),
        "promised_patterns": order["promised_patterns"],
        "check_comb_holes": check_stations,
        "check_direction": direction,
        "product_readings": product_readings,
        "check_readings": check_readings,
        "readings": readings,
    }
    if readings == 0:
        check.update({"verdict": "unmeasured", "readings_consistent": None,
                      "consistent_tapes": None, "deliverable_tapes": None, "enumeration_complete": None})
        return {"check": check, "tapes": [], "decision": None,
                "statistics": {"comb_readings": 0, "consistent_tapes": None,
                               "deliverable_tapes": None, "comb_verdict": "unmeasured"}}
    solutions, cut = _solve(n, product_targets, check_targets, check_bits or [0] * n, [True] * n)
    if direction == "reverse":
        solutions = sorted(tuple(sorted(n - 1 - i for i in holes)) for holes in solutions)
    rows = [_classify(holes, order) for holes in solutions]
    deliverable = sum(row["deliverable"] for row in rows)
    if not rows:
        verdict = "inconsistent"
        decision = {"usable": False,
                    "reason": "The self-overlap card and the check-comb card cannot be read from one finished tape."}
    elif cut:
        verdict = "pending"
        decision = {"usable": False,
                    "reason": "More tapes match the received count cards than the check can enumerate; the delivery stays undecided."}
    elif deliverable == 0:
        verdict = "unqualified"
        decision = {"usable": False,
                    "reason": "No tape matching the received count cards can be delivered against the saved comb order."}
    elif deliverable == len(rows):
        verdict = "deliverable"
        decision = {"usable": True,
                    "reason": "Every tape matching the received count cards reproduces the ordered comb and keeps the promised prints."}
    else:
        verdict = "pending"
        decision = {"usable": False,
                    "reason": "Some tapes matching the received count cards fail the saved order; the delivery stays undecided."}
    check.update({
        "verdict": verdict,
        "readings_consistent": bool(rows),
        "consistent_tapes": len(rows),
        "deliverable_tapes": deliverable,
        "enumeration_complete": not cut,
    })
    statistics = {
        "comb_readings": readings,
        "consistent_tapes": len(rows),
        "deliverable_tapes": deliverable,
        "comb_verdict": verdict,
    }
    return {"check": check, "tapes": rows[:LISTED_TAPE_LIMIT], "decision": decision, "statistics": statistics}
