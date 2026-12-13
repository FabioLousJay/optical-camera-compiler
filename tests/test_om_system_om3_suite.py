"""Verification suite for OM System OM-3 Creative Dial Monochrome & Fomapan 400 preset."""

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


class OMSystemOM3SuiteTest(unittest.TestCase):
    def test_om_system_om3_sync_and_schema(self) -> None:
        root = Path(__file__).resolve().parent.parent
        p1 = root / "profiles" / "om_system_om3.json"
        p2 = root / "optical_compiler" / "profiles_data" / "om_system_om3.json"
        self.assertTrue(p1.is_file())
        self.assertTrue(p2.is_file())
        self.assertEqual(
            hashlib.sha256(p1.read_bytes()).hexdigest(),
            hashlib.sha256(p2.read_bytes()).hexdigest(),
        )

        prof = load_profile("om_system_om3")
        self.assertEqual(prof.profile_id, "om_system_om3")
        self.assertIn("om_system_om3", {p["id"] for p in list_available_profiles()})
        self.assertIn("om_system_om3", PROFILE_DISPLAY_NAMES)
        self.assertIn("om_system_om3", DEFAULT_HARDWARE_SPECS)
        self.assertIn("om_system_om3", LENS_CATALOG)
        self.assertIn("om_system_om3", RIG_NAME_TO_ID.values())
        self.assertIn("om_system_om3:", HTML_TEMPLATE)
        self.assertIn("cam_om_system_om3_fomapan400", CAMERA_PRESETS)
        self.assertIn("cam_om_system_om3_fomapan400", HTML_TEMPLATE)

    def test_routing_monochrome_fomapan_and_compilation(self) -> None:
        for query in (
            "Street documentary B&W photograph emulating Fomapan 400 on OM System OM-3",
            "Candid street monochrome photo with Creative Dial Monochrome Profile Control on OM-3",
        ):
            self.assertEqual(auto_select_profile(query), "om_system_om3")
            recs = PromptIntelligenceEngine.recommend_rigs(query, target=TargetEngine.FLUX, num_recommendations=3)
            self.assertEqual(recs[0].profile_id, "om_system_om3")

        payload = OpticalCompiler(profile="om_system_om3").compile(
            SceneInput(
                subject="Black-and-white street portrait emulating Fomapan 400 negative grain",
                film_stock="tri_x_400",
            ),
            target=TargetEngine.QWEN_IMAGE,
        )
        self.assertIn("OM System OM-3", payload.positive_prompt)


if __name__ == "__main__":
    unittest.main()
