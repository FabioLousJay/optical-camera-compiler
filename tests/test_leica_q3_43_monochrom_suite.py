"""Verification suite for Leica Q3 43 Monochrom (APO 43mm f/2) & GFX100RF fixed 35mm f/4 sync."""

from __future__ import annotations

import hashlib
import unittest
from pathlib import Path

from optical_compiler.compiler import OpticalCompiler
from optical_compiler.comfy_nodes import RIG_NAME_TO_ID
from optical_compiler.intelligence import DEFAULT_HARDWARE_SPECS, PROFILE_DISPLAY_NAMES, PromptIntelligenceEngine
from optical_compiler.models import SceneInput, TargetEngine
from optical_compiler.presets import CAMERA_PRESETS, LENS_CATALOG
from optical_compiler.profiles import auto_select_profile, list_available_profiles, load_profile
from optical_compiler.web import HTML_TEMPLATE


class LeicaQ343MonochromSuiteTest(unittest.TestCase):
    def test_q3_43_monochrom_sync_and_schema(self) -> None:
        root = Path(__file__).resolve().parent.parent
        p1 = root / "profiles" / "leica_q3_43_monochrom.json"
        p2 = root / "optical_compiler" / "profiles_data" / "leica_q3_43_monochrom.json"
        self.assertTrue(p1.is_file())
        self.assertTrue(p2.is_file())
        self.assertEqual(
            hashlib.sha256(p1.read_bytes()).hexdigest(),
            hashlib.sha256(p2.read_bytes()).hexdigest(),
        )

        prof = load_profile("leica_q3_43_monochrom")
        self.assertEqual(prof.profile_id, "leica_q3_43_monochrom")
        self.assertIn("43mm f/2", prof.sensor_and_optics.lens)
        self.assertIn("60.3MP", prof.sensor_and_optics.sensor_type)
        self.assertIn("leica_q3_43_monochrom", {p["id"] for p in list_available_profiles()})
        self.assertIn("leica_q3_43_monochrom", PROFILE_DISPLAY_NAMES)
        self.assertIn("leica_q3_43_monochrom", DEFAULT_HARDWARE_SPECS)
        self.assertIn("leica_q3_43_monochrom", LENS_CATALOG)
        self.assertIn("leica_q3_43_monochrom", RIG_NAME_TO_ID.values())
        self.assertIn("leica_q3_43_monochrom:", HTML_TEMPLATE)
        self.assertIn("cam_leica_q3_43_monochrom", CAMERA_PRESETS)
        self.assertIn("cam_leica_q3_43_monochrom", HTML_TEMPLATE)

    def test_gfx100rf_fixed_35mm_catalog_sync(self) -> None:
        gfx_lenses = LENS_CATALOG["fujifilm_gfx100rf"]
        self.assertTrue(gfx_lenses[0].startswith("Fixed Fujinon 35mm f/4"))
        self.assertIn("Fixed Fujinon 35mm f/4", CAMERA_PRESETS["cam_fujifilm_gfx100rf_street"]["lens"])
        self.assertIn("Fixed Fujinon 35mm f/4", HTML_TEMPLATE)

    def test_routing_q3_43_distinct_from_q3_28mm(self) -> None:
        for query in (
            "Low-light B&W portrait on Leica Q3 43 Monochrom with APO-Summicron 43mm f/2",
            "Filterless monochrome portrait on Q3 43 at dusk with zero highlight halos",
        ):
            self.assertEqual(auto_select_profile(query), "leica_q3_43_monochrom")
            recs = PromptIntelligenceEngine.recommend_rigs(query, target=TargetEngine.FLUX, num_recommendations=3)
            self.assertEqual(recs[0].profile_id, "leica_q3_43_monochrom")

        self.assertEqual(
            auto_select_profile("Leica Q3 Monochrom 28mm f/1.7 Summilux street shot"),
            "leica_q3_monochrom",
        )

        payload = OpticalCompiler(profile="leica_q3_43_monochrom").compile(
            SceneInput(
                subject="Low-light black-and-white window portrait of a man",
                film_stock="digital_raw",
            ),
            target=TargetEngine.FLUX_RAW,
        )
        self.assertIn("Leica Q3 43 Monochrom", payload.positive_prompt)
        self.assertIn("43mm", payload.positive_prompt)


if __name__ == "__main__":
    unittest.main()
