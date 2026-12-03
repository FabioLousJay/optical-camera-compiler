"""Verification suite for the Special Edition 'Hammertone' Leicas (M-A & M11-P)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from optical_compiler.compiler import OpticalCompiler
from optical_compiler.comfy_nodes import RIG_NAMES, RIG_NAME_TO_ID
from optical_compiler.intelligence import (
    DEFAULT_HARDWARE_SPECS,
    PROFILE_DISPLAY_NAMES,
    PromptIntelligenceEngine,
)
from optical_compiler.models import SceneInput, TargetEngine
from optical_compiler.presets import CAMERA_PRESETS, LENS_CATALOG
from optical_compiler.profiles import (
    auto_select_profile,
    list_available_profiles,
    load_profile,
)
from optical_compiler.web import HTML_TEMPLATE

ROOT = Path(__file__).resolve().parent.parent
PROFILES_DIR = ROOT / "profiles"
PACKAGE_PROFILES_DIR = ROOT / "optical_compiler" / "profiles_data"

HAMMERTONE_IDS = [
    "leica_ma_hammertone",
    "leica_m11p_hammertone",
]

PRESET_FOR_PROFILE = {
    "leica_ma_hammertone": "cam_leica_ma_hammertone_film",
    "leica_m11p_hammertone": "cam_leica_m11p_hammertone_digital",
}

BANNED_NAME_TOKENS = (
    "kubrick",
    "deakins",
    "lubezki",
    "hoytema",
    "tarantino",
    "villeneuve",
    "fincher",
    "scorsese",
    "nolan",
    "wes anderson",
    "barry lyndon",
    "blade runner",
    "oppenheimer",
    "leibovitz",
    "avedon",
    "lindbergh",
    "bresson",
    "newton",
)


class LeicaHammertoneSuiteTest(unittest.TestCase):
    def test_profiles_exist_and_capture_full_article_metadata(self) -> None:
        available = {p["id"] for p in list_available_profiles()}
        for pid in HAMMERTONE_IDS:
            self.assertIn(pid, available)
            root_path = PROFILES_DIR / f"{pid}.json"
            pkg_path = PACKAGE_PROFILES_DIR / f"{pid}.json"
            self.assertEqual(root_path.read_bytes(), pkg_path.read_bytes())
            raw = json.loads(root_path.read_text(encoding="utf-8"))
            self.assertEqual(raw.get("schema_version"), "2.0")

            # Verify 1960s M-D Hammertone heritage & retail prices captured accurately
            blob = root_path.read_text(encoding="utf-8")
            self.assertIn("Hammertone", blob)
            self.assertIn("10 Leica M-D", blob)
            self.assertIn("1960s", blob)

            for banned in BANNED_NAME_TOKENS:
                self.assertNotIn(banned, blob.lower(), f"Banned token {banned!r} in {pid}.json")

        ma_raw = json.loads((PROFILES_DIR / "leica_ma_hammertone.json").read_text(encoding="utf-8"))
        self.assertEqual(ma_raw["hardware_reference"]["launch_price_gbp"], 5700)
        self.assertIn("Ernst Leitz Wetzlar", ma_raw["hardware_reference"]["heritage_engravings"])

        m11p_raw = json.loads((PROFILES_DIR / "leica_m11p_hammertone.json").read_text(encoding="utf-8"))
        self.assertEqual(m11p_raw["hardware_reference"]["launch_price_gbp"], 8500)
        self.assertEqual(
            m11p_raw["hardware_reference"]["triple_resolution_raw"],
            ["60MP (DNG)", "36MP (DNG)", "18MP (DNG)"],
        )
        self.assertIn("coincident-image", m11p_raw["hardware_reference"]["focusing"])
        self.assertIn("2.4m dot, 3-inch touchscreen", m11p_raw["hardware_reference"]["display"])

    def test_aliases_and_router_selection(self) -> None:
        aliases = {
            "leica_ma_hammertone": "leica_ma_hammertone",
            "leica_ma": "leica_ma_hammertone",
            "leica_m_a": "leica_ma_hammertone",
            "m_a": "leica_ma_hammertone",
            "leica_m11p_hammertone": "leica_m11p_hammertone",
            "leica_m11p": "leica_m11p_hammertone",
            "leica_m11_p": "leica_m11p_hammertone",
            "m11p": "leica_m11p_hammertone",
            "m_11p": "leica_m11p_hammertone",
        }
        for alias, target in aliases.items():
            self.assertEqual(load_profile(alias).profile_id, target)

        self.assertEqual(
            auto_select_profile("Street documentary portrait on Leica M-A Hammertone 35mm film"),
            "leica_ma_hammertone",
        )
        self.assertEqual(
            auto_select_profile("Minimalist rangefinder portrait on Leica M11-P Hammertone 60MP"),
            "leica_m11p_hammertone",
        )
        # Ensure original Leica M11 routing remains untouched
        self.assertEqual(
            auto_select_profile("Reportage scene on Leica M11 with Noctilux-M 75mm"),
            "leica_m11",
        )

    def test_presets_lenses_intelligence_comfy_web_and_engines(self) -> None:
        for pid in HAMMERTONE_IDS:
            self.assertIn(pid, LENS_CATALOG)
            self.assertGreaterEqual(len(LENS_CATALOG[pid]), 5)
            preset_id = PRESET_FOR_PROFILE[pid]
            self.assertIn(preset_id, CAMERA_PRESETS)
            preset = CAMERA_PRESETS[preset_id]
            self.assertEqual(preset["profile"], pid)

            self.assertIn(pid, PROFILE_DISPLAY_NAMES)
            self.assertIn(pid, DEFAULT_HARDWARE_SPECS)

            self.assertIn(f'value="{preset_id}"', HTML_TEMPLATE)
            self.assertIn(f"{pid}: [", HTML_TEMPLATE)
            self.assertIn(f"{preset_id}: {{", HTML_TEMPLATE)

            compiler = OpticalCompiler(profile=pid)
            for engine in TargetEngine:
                scene = SceneInput(
                    subject=preset["subject"],
                    lens=LENS_CATALOG[pid][0],
                    aperture=preset["aperture"],
                    aspect_ratio=preset["aspectRatio"],
                )
                compiled = compiler.compile(scene, target=engine)
                self.assertTrue(compiled.positive_prompt.strip())

        mapped_ids = set(RIG_NAME_TO_ID.values())
        for pid in HAMMERTONE_IDS:
            self.assertIn(pid, mapped_ids)
        for rig_name, rig_id in RIG_NAME_TO_ID.items():
            if rig_id in HAMMERTONE_IDS:
                self.assertIn(rig_name, RIG_NAMES)

        recs = PromptIntelligenceEngine.recommend_rigs(
            "Leica M11-P Hammertone minimalist portrait on 2.4m dot rangefinder",
            num_recommendations=5,
        )
        self.assertIn("leica_m11p_hammertone", [r.profile_id for r in recs])


if __name__ == "__main__":
    unittest.main()
