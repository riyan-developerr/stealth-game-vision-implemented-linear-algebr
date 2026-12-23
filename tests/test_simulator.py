"""
Automated verification tests for ES205 Stealth Vision & Cover Simulator
Covers both desktop Python versions (v1 & v2) and validates the Web Edition assets.

Run with:
    python -m unittest discover -s tests -v
"""

import json
import os
import sys
import unittest
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

import stealth_vision_sim as sim_v1
import stealth_vision_sim_v2 as sim_v2


class TestLinearAlgebraModules(unittest.TestCase):
    """Verify exact Linear Algebra formulas across both v1 and v2."""

    def test_module1_orthogonality_and_unit_norm(self):
        for mod in (sim_v1, sim_v2):
            for deg in (0, 35, 45, 90, 135, 180, 225, 300, 360):
                res = mod.module1_rotate_guard(deg)
                self.assertLess(res["ortho_error"], 1e-12)
                self.assertAlmostEqual(res["f_norm"], 1.0, places=12)
                self.assertTrue(np.allclose(res["R_T_R"], np.eye(2), atol=1e-12))

    def test_v1_v2_formula_parity(self):
        test_cases = [
            (0.0, [4.0, 3.0], [1.0, 2.0], 1.2),
            (0.0, [5.0, 0.0], [1.0, 2.0], 1.2),
            (90.0, [5.0, 0.0], [1.0, 2.0], 1.2),
            (45.0, [6.0, 5.0], [7.0, 6.0], 1.0),
            (0.0, [0.0, 0.0], [1.0, 1.0], 1.5),
        ]
        for ang, pl, pil, rad in test_cases:
            p_vec = np.array(pl, dtype=float)
            c_vec = np.array(pil, dtype=float)
            m1_a, m1_b = sim_v1.module1_rotate_guard(ang), sim_v2.module1_rotate_guard(ang)
            m2_a = sim_v1.module2_check_vision_cone(sim_v1.GUARD_POS, m1_a["f"], p_vec)
            m2_b = sim_v2.module2_check_vision_cone(sim_v2.GUARD_POS, m1_b["f"], p_vec)
            m3_a = sim_v1.module3_check_pillar_cover(sim_v1.GUARD_POS, p_vec, c_vec, rad)
            m3_b = sim_v2.module3_check_pillar_cover(sim_v2.GUARD_POS, p_vec, c_vec, rad)

            self.assertTrue(np.allclose(m1_a["f"], m1_b["f"]))
            self.assertAlmostEqual(m2_a["dot_val"], m2_b["dot_val"], places=12)
            self.assertAlmostEqual(m3_a["t"], m3_b["t"], places=12)
            self.assertAlmostEqual(m3_a["perp_dist"], m3_b["perp_dist"], places=12)
            self.assertEqual(m3_a["is_blocked"], m3_b["is_blocked"])

    def test_three_verification_presets(self):
        # Preset 1: Hidden
        p1 = sim_v2.PRESETS["preset1"]
        r1 = sim_v2.run_detection_pipeline(
            p1["angle_deg"], p1["player_pos"],
            [{"pos": p1["pillar_pos"], "radius": p1["pillar_radius"]}],
        )
        self.assertTrue(np.allclose(r1["m2"]["d"], [4.0, 3.0]))
        self.assertAlmostEqual(r1["m2"]["dist"], 5.0)
        self.assertAlmostEqual(r1["m2"]["dot_val"], 0.8)
        self.assertAlmostEqual(r1["m3_list"][0]["t"], 0.4)
        self.assertAlmostEqual(r1["m3_list"][0]["perp_dist"], 1.0)
        self.assertEqual(r1["verdict"], "HIDDEN (Blocked by P1)")

        # Preset 2: Spotted
        p2 = sim_v2.PRESETS["preset2"]
        r2 = sim_v2.run_detection_pipeline(
            p2["angle_deg"], p2["player_pos"],
            [{"pos": p2["pillar_pos"], "radius": p2["pillar_radius"]}],
        )
        self.assertAlmostEqual(r2["m2"]["dot_val"], 1.0)
        self.assertAlmostEqual(r2["m3_list"][0]["perp_dist"], 2.0)
        self.assertEqual(r2["verdict"], "SPOTTED!")

        # Preset 3: Outside Cone
        p3 = sim_v2.PRESETS["preset3"]
        r3 = sim_v2.run_detection_pipeline(
            p3["angle_deg"], p3["player_pos"],
            [{"pos": p3["pillar_pos"], "radius": p3["pillar_radius"]}],
        )
        self.assertTrue(np.allclose(r3["m1"]["f"], [0.0, 1.0]))
        self.assertAlmostEqual(r3["m2"]["dot_val"], 0.0)
        self.assertEqual(r3["verdict"], "SAFE (Outside Vision Cone)")


class TestV2FeaturesAndEdgeCases(unittest.TestCase):
    """Verify v2 overlap rules, angle wrapping, multi-pillar blocking, and panel output."""

    def test_angle_wrapping(self):
        self.assertAlmostEqual(sim_v2.wrap_angle_deg(0.0 - 60.0), 300.0)
        self.assertAlmostEqual(sim_v2.wrap_angle_deg(350.0 + 60.0), 50.0)
        self.assertAlmostEqual(sim_v2.wrap_angle_deg(360.0), 0.0)

    def test_overlap_protection(self):
        guard = np.array([0.0, 0.0])
        player = np.array([4.0, 3.0])

        ov_g, who_g = sim_v2.pillar_overlaps_actor(np.array([0.5, 0.5]), 1.2, guard, player)
        self.assertTrue(ov_g)
        self.assertEqual(who_g, "Guard")

        ov_p, who_p = sim_v2.pillar_overlaps_actor(np.array([4.2, 3.1]), 1.2, guard, player)
        self.assertTrue(ov_p)
        self.assertEqual(who_p, "Player")

        # Valid Preset 1 position must pass
        ov_ok, _ = sim_v2.pillar_overlaps_actor(np.array([1.0, 2.0]), 1.2, guard, player)
        self.assertFalse(ov_ok)

        # Safe placement for new pillars must avoid guard, player, and existing pillars
        pillars = [{"pos": np.array([1.0, 2.0]), "radius": 1.2}]
        for _ in range(2):
            pos = sim_v2.find_safe_new_pillar_pos(guard, player, pillars, new_radius=1.0)
            self.assertIsNotNone(pos)
            ov, _ = sim_v2.pillar_overlaps_actor(pos, 1.0, guard, player)
            self.assertFalse(ov)
            for existing in pillars:
                dist = float(np.linalg.norm(pos - existing["pos"]))
                self.assertGreater(dist, 1.0 + existing["radius"] + sim_v2.OVERLAP_CLEARANCE)
            pillars.append({"pos": pos, "radius": 1.0})

    def test_multi_pillar_blocking_and_computed_rtr(self):
        pillars = [
            {"pos": np.array([1.0, 2.0]), "radius": 1.2},   # P1: clear
            {"pos": np.array([2.5, 0.0]), "radius": 1.0},   # P2: blocks Player (5, 0)
        ]
        res = sim_v2.run_detection_pipeline(0.0, np.array([5.0, 0.0]), pillars)
        self.assertEqual(res["verdict"], "HIDDEN (Blocked by P2)")
        self.assertIn("Blocked: YES (P2)", res["checklist_text"])

        # Inspect Cover view while P1 (clear) is selected -> must still report P2 blocking
        _, _, _, cover_body = sim_v2.build_panel_content(res, "cover", 0)
        self.assertIn("BLOCKED by P2", cover_body)
        self.assertIn("P1 is clear", cover_body)

        # Rotation view must display the computed 2x2 R^T R matrix
        _, _, _, rot_body = sim_v2.build_panel_content(res, "rotation", 0)
        self.assertIn("R^T R = [  1.000   0.000 ]", rot_body)

    def test_web_deployment_assets_present(self):
        for rel_path in ("vercel.json", "web/index.html", "web/styles.css", "web/app.js"):
            full = os.path.join(ROOT_DIR, rel_path)
            self.assertTrue(os.path.isfile(full), f"Missing required deployment file: {rel_path}")
        with open(os.path.join(ROOT_DIR, "vercel.json"), "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        self.assertEqual(cfg.get("outputDirectory"), "web")


if __name__ == "__main__":
    unittest.main()
