"""Unit checks for the two-separation spot-colour ledger and repeat tools."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from transferfolio.colour import linear_to_srgb, srgb_to_linear
from transferfolio.spot_colour import (
    DEFAULT_RESOLUTION, GROUNDS, SWATCHES, code_departure, mixture,
    quantize, spot_colour_ledger, spot_colour_repeat, x_only_mixture,
)
from transferfolio.spot_demo import (
    RETURN_FX, RETURN_FY, TICKET_FX, TICKET_FY, _base_linear_colours,
    _booth_transforms, return_frame, spot_colour_card_config, spot_colour_frames,
    work_card_frame,
)
from transferfolio.values import InputError


class QuantisationTests(unittest.TestCase):
    def test_half_code_step_and_boundary(self):
        # half_code 2 -> step 4; values round to the nearest 4-code, capped at 252.
        code, index = quantize(np.array([0, 1, 2, 3, 4, 254]), 4)
        self.assertEqual(code.tolist(), [0, 0, 0, 4, 4, 252])
        self.assertEqual(index.tolist(), [0, 0, 0, 1, 1, 63])

    def test_departure_counts_code_indices_not_raw_units(self):
        delta, worst = code_departure(np.array([8, 8, 8]), np.array([12, 16, 20]), 4)
        # indices 8/4->2 vs 12/4->3 (1), 16/4->4 (2), 20/4->5 (3)
        self.assertEqual(delta.tolist(), [1, 2, 3])
        self.assertEqual(worst, 3)

    def test_boundary_difference_qualifies(self):
        delta, worst = code_departure(np.array([4]), np.array([8]), 4)  # indices 1 vs 2, one code apart
        self.assertEqual(worst, 1)


class MixtureModelTests(unittest.TestCase):
    def test_area_shares_sum_to_one(self):
        grounds = np.stack([np.asarray(_base_linear_colours()[n]) for n in GROUNDS])
        _, shares = mixture(grounds, np.array(0.35), np.array(0.6))
        self.assertAlmostEqual(float(shares.sum()), 1.0, places=9)
        self.assertAlmostEqual(float(shares[3]), 0.35 * 0.6, places=9)
        self.assertAlmostEqual(float(shares[0]), 0.65 * 0.4, places=9)

    def test_zero_coverage_returns_paper_white(self):
        base = _base_linear_colours()
        grounds = np.stack([np.asarray(base[n]) for n in GROUNDS])
        mixed, _ = mixture(grounds, 0.0, 0.0)
        np.testing.assert_allclose(mixed, grounds[0])

    def test_full_coverage_returns_overprint(self):
        base = _base_linear_colours()
        grounds = np.stack([np.asarray(base[n]) for n in GROUNDS])
        mixed, _ = mixture(grounds, 1.0, 1.0)
        np.testing.assert_allclose(mixed, grounds[3])

    def test_control_strip_uses_only_x_axis(self):
        base = _base_linear_colours()
        grounds = np.stack([np.asarray(base[n]) for n in GROUNDS])
        strip = x_only_mixture(grounds, np.array(0.4))
        expected = 0.6 * grounds[0] + 0.4 * grounds[1]
        np.testing.assert_allclose(strip, expected)
        # Only paper white and solid X enter the strip: Y grounds never appear.
        self.assertEqual(strip.shape[-1], 3)


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.frames = spot_colour_frames()
        self.cards = self.frames[:3]
        self.returns = self.frames[3:]
        self.cfg = spot_colour_card_config()

    def test_ledger_recovers_ticket_ratio_and_booths(self):
        report, arrays = spot_colour_ledger(self.cards, dict(self.cfg))
        self.assertTrue(report["decision"]["usable"])
        self.assertEqual(report["recommended_ratio"], {"fx": TICKET_FX, "fy": TICKET_FY})
        self.assertEqual(report["statistics"]["light_booths"], 3)
        self.assertEqual(report["statistics"]["missing_cell_count"], 0)
        self.assertEqual(len(report["deliverable_booths"]), 3)
        self.assertEqual(arrays["support"].shape, self.cards[0].shape)
        self.assertTrue(np.isfinite(arrays["main"][arrays["support"]]).all())

    def test_guidance_travels_with_ticket(self):
        report, _ = spot_colour_ledger(self.cards, dict(self.cfg))
        guide = report["guidance"]
        self.assertEqual(len(guide["booth_grounds_linear"]), 3)
        for grounds in guide["booth_grounds_linear"]:
            self.assertEqual(len(grounds), 4)
            self.assertEqual(len(grounds[0]), 3)
        self.assertIn(guide["booth_names"][0], guide["promised_booths"])

    def test_missing_cell_stays_missing(self):
        frames = [f for f in self.cards]
        damaged = frames[0]
        x, y = (int(v) for v in self.cfg["swatch_cells"]["y_solid"][0].split(","))
        rgb = damaged.rgb.copy()
        valid = damaged.valid.copy()
        valid[y:y + self.cfg["cell_px"], x:x + self.cfg["cell_px"]] = False
        from transferfolio.frame import Frame
        frames[0] = Frame(rgb, valid, damaged.metadata)
        # All three cells of y_solid must be removed for the whole swatch to gap.
        for key in self.cfg["swatch_cells"]["y_solid"]:
            x, y = (int(v) for v in key.split(","))
            valid[y:y + self.cfg["cell_px"], x:x + self.cfg["cell_px"]] = False
        report, _ = spot_colour_ledger(frames, dict(self.cfg))
        standard = report["booths"][0]
        self.assertEqual(standard["status"], "missing")
        self.assertIn("y_solid", standard["missing_swatches"])
        self.assertFalse(report["decision"]["usable"])
        self.assertIsNone(report["recommended_ratio"])

    def test_standard_booth_unmatchable_blocks_ticket(self):
        # Force the standard-booth legacy colour far outside any mixture.
        frames = [f for f in self.cards]
        standard = frames[0]
        rgb = standard.rgb.copy()
        for key in self.cfg["swatch_cells"]["legacy"]:
            x, y = (int(v) for v in key.split(","))
            rgb[y:y + self.cfg["cell_px"], x:x + self.cfg["cell_px"]] = [0, 255, 0]
        from transferfolio.frame import Frame
        frames[0] = Frame(rgb, standard.valid, standard.metadata)
        report, _ = spot_colour_ledger(frames, dict(self.cfg))
        self.assertFalse(report["decision"]["usable"])
        self.assertEqual(report["booths"][0]["status"], "infeasible")

    def test_loan_drift_reported_but_standard_still_open(self):
        transforms = _booth_transforms()
        base = _base_linear_colours()
        from datetime import datetime, timezone
        when = datetime(2026, 11, 29, 10, tzinfo=timezone.utc)
        harsh = (np.array([1.35, 0.8, 1.25]), np.array([0.02, 0.0, 0.01]))
        drifted_loan = work_card_frame("loan-a", harsh, base, when)
        frames = [self.cards[0], drifted_loan]
        cfg = dict(self.cfg)
        report, _ = spot_colour_ledger(frames, cfg)
        self.assertTrue(report["decision"]["usable"])
        self.assertEqual(report["booths"][0]["status"], "feasible")
        self.assertIn(report["booths"][0]["booth"], report["deliverable_booths"])
        self.assertTrue(any(row["kind"] == "loan" for row in report["loan_drift"]))

    def test_promised_booths_must_include_standard(self):
        report, _ = spot_colour_ledger(self.cards, dict(self.cfg))
        names = report["guidance"]["booth_names"]
        with self.assertRaises(InputError):
            spot_colour_ledger(self.cards, {**self.cfg, "promised_booths": [names[1]]})

    def test_requires_two_to_three_booths(self):
        with self.assertRaises(InputError):
            spot_colour_ledger(self.cards[:1], dict(self.cfg))


class RepeatTests(unittest.TestCase):
    def setUp(self):
        self.frames = spot_colour_frames()
        self.cfg = spot_colour_card_config()
        self.ledger, _ = spot_colour_ledger(self.frames[:3], dict(self.cfg))
        self.guide = self.ledger["guidance"]

    def test_acceptance_passes_with_achievable_alternative_ratio(self):
        report, arrays = spot_colour_repeat(self.frames[3:6], {"spot_colour_finding": self.guide})
        self.assertEqual(report["decision"]["outcome"], "accepted")
        self.assertTrue(report["decision"]["usable"])
        # The actual press ratio differs from the ticket recommendation but is allowed.
        self.assertNotEqual((RETURN_FX, RETURN_FY), (TICKET_FX, TICKET_FY))
        ratios = {(c["fx"], c["fy"]) for c in report["candidate_ratios"]}
        self.assertIn((RETURN_FX, RETURN_FY), ratios)
        for row in report["booth_checks"]:
            self.assertEqual(row["strip_best_fx"], RETURN_FX)
        self.assertTrue(np.isfinite(arrays["main"][arrays["support"]]).all())

    def test_standard_only_return_uses_workshop_booth(self):
        report, _ = spot_colour_repeat(self.frames[3:4], {"spot_colour_finding": self.guide})
        self.assertEqual(report["statistics"]["return_booths"], 1)
        self.assertTrue(report["decision"]["usable"])

    def test_colour_drift_detected(self):
        from transferfolio.frame import Frame
        drifted = []
        for frame in self.frames[3:6]:
            rgb = frame.rgb.copy()
            # Push the finished patch to a colour no mixture can reach.
            for key in self.cfg["swatch_cells"]["legacy"]:
                x, y = (int(v) for v in key.split(","))
                rgb[y:y + self.cfg["cell_px"], x:x + self.cfg["cell_px"]] = [255, 0, 255]
            drifted.append(Frame(rgb, frame.valid, frame.metadata))
        report, _ = spot_colour_repeat(drifted, {"spot_colour_finding": self.guide})
        self.assertEqual(report["decision"]["outcome"], "colour-drift")
        self.assertFalse(report["decision"]["usable"])

    def test_inconsistent_run_detected(self):
        from transferfolio.frame import Frame
        inconsistent = []
        for frame in self.frames[3:6]:
            rgb = frame.rgb.copy()
            # Repaint the control strip to a coverage far from the finished patch.
            grounds = np.stack([np.asarray(_base_linear_colours()[n]) for n in GROUNDS])
            gain, offset = _booth_transforms()[
                "standard" if "Standard" in frame.metadata.name
                else "loan-a" if "A" in frame.metadata.name else "loan-b"
            ]
            strip_linear = x_only_mixture(grounds, np.array(0.95))
            strip_rgb = linear_to_srgb(np.clip(strip_linear * gain + offset, 0, 1))
            for key in self.cfg["control_cells"]:
                x, y = (int(v) for v in key.split(","))
                rgb[y:y + self.cfg["cell_px"], x:x + self.cfg["cell_px"]] = strip_rgb
            inconsistent.append(Frame(rgb, frame.valid, frame.metadata))
        report, _ = spot_colour_repeat(inconsistent, {"spot_colour_finding": self.guide})
        self.assertEqual(report["decision"]["outcome"], "inconsistent-run")
        self.assertFalse(report["decision"]["usable"])

    def test_incomplete_evidence_detected(self):
        from transferfolio.frame import Frame
        frame = self.frames[3]
        valid = frame.valid.copy()
        for key in self.cfg["control_cells"]:
            x, y = (int(v) for v in key.split(","))
            valid[y:y + self.cfg["cell_px"], x:x + self.cfg["cell_px"]] = False
        stripped = Frame(frame.rgb, valid, frame.metadata)
        report, _ = spot_colour_repeat([stripped], {"spot_colour_finding": self.guide})
        self.assertEqual(report["decision"]["outcome"], "incomplete-evidence")
        self.assertFalse(report["decision"]["usable"])

    def test_rejects_wrong_raster(self):
        from transferfolio.frame import Frame
        frame = self.frames[3]
        resized = Frame(frame.rgb[:-4, :], frame.valid[:-4, :], frame.metadata)
        with self.assertRaises(InputError):
            spot_colour_repeat([resized], {"spot_colour_finding": self.guide})

    def test_rejects_unpromised_extra_booth(self):
        guide = dict(self.guide)
        guide["promised_booths"] = guide["booth_names"][:2]
        report, _ = spot_colour_repeat(self.frames[3:6], {"spot_colour_finding": guide})
        self.assertFalse(report["decision"]["usable"])
        self.assertEqual(report["decision"]["outcome"], "colour-drift")


class DeterminismTests(unittest.TestCase):
    def test_ledger_and_repeat_reproduce_identically(self):
        frames = spot_colour_frames()
        cfg = spot_colour_card_config()
        first, arrays_first = spot_colour_ledger(frames[:3], dict(cfg))
        second, arrays_second = spot_colour_ledger(frames[:3], dict(cfg))
        self.assertEqual(first, second)
        for key in arrays_first:
            np.testing.assert_array_equal(arrays_first[key], arrays_second[key])
        r1, _ = spot_colour_repeat(frames[3:6], {"spot_colour_finding": first["guidance"]})
        r2, _ = spot_colour_repeat(frames[3:6], {"spot_colour_finding": second["guidance"]})
        self.assertEqual(r1["decision"], r2["decision"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
