"""Verification suite for the 12 Sony E, Canon RF, and Nikon Z APS-C & Pro Mirrorless bodies."""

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

NEW_PROFILES: tuple[str, ...] = (
    "sony_a6700",
    "sony_fx30",
    "sony_a9_iii",
    "sony_a7_v",
    "sony_a7cr",
    "canon_eos_r7",
    "canon_eos_r3",
    "canon_eos_r5_c",
    "canon_eos_c80",
    "nikon_z8",
    "nikon_z6_iii",
    "nikon_zf",
)


class MirrorlessApscProExpansionTest(unittest.TestCase):
    def test_all_12_profiles_synced_between_profiles_and_profiles_data(self) -> None:
        root = Path(__file__).resolve().parent.parent
        listed_ids = {p["id"] for p in list_available_profiles()}

        for pid in NEW_PROFILES:
            p1 = root / "profiles" / f"{pid}.json"
            p2 = root / "optical_compiler" / "profiles_data" / f"{pid}.json"
            self.assertTrue(p1.is_file(), f"Missing {p1}")
            self.assertTrue(p2.is_file(), f"Missing {p2}")
            h1 = hashlib.sha256(p1.read_bytes()).hexdigest()
            h2 = hashlib.sha256(p2.read_bytes()).hexdigest()
            self.assertEqual(h1, h2, f"Sync mismatch for {pid}.json")

            prof = load_profile(pid)
            self.assertEqual(prof.profile_id, pid)
            self.assertIn(pid, listed_ids)
            self.assertIn(pid, PROFILE_DISPLAY_NAMES)
            self.assertIn(pid, DEFAULT_HARDWARE_SPECS)
            self.assertIn(pid, LENS_CATALOG)
            self.assertIn(pid, RIG_NAME_TO_ID.values())
            self.assertIn(f"{pid}:", HTML_TEMPLATE)

    def test_router_aliases_and_compilation_across_all_12_bodies(self) -> None:
        route_cases = {
            "sony_a6700": "Editorial portrait captured on Sony a6700 with Sigma 18-50mm f/2.8 DC DN",
            "sony_fx30": "Super 35 cinema night scene on Sony FX30",
            "sony_a9_iii": "Track athlete at 1/80,000s flash sync on Sony a9 III global shutter",
            "sony_a7_v": "Woodworking artisan portrait on Sony a7 V",
            "sony_a7cr": "Luthier workshop shot on Sony a7CR",
            "canon_eos_r7": "Coastal cliff bird conservationist photographed on Canon EOS R7",
            "canon_eos_r3": "Backstage ballet portrait on Canon EOS R3",
            "canon_eos_r5_c": "Gallery installation photographed on Canon EOS R5 C",
            "canon_eos_c80": "Jazz trumpeter in cellar on Canon EOS C80",
            "nikon_z8": "Conservatory conductor portrait on Nikon Z8",
            "nikon_z6_iii": "Blue hour lighthouse keeper on Nikon Z6 III",
            "nikon_zf": "Rainy Edinburgh bookshop portrait on Nikon Zf",
        }
        for expected_pid, prompt in route_cases.items():
            self.assertEqual(auto_select_profile(prompt), expected_pid)
            compiler = OpticalCompiler(profile=expected_pid)
            payload = compiler.compile(SceneInput(subject=prompt), target=TargetEngine.QWEN_IMAGE)
            self.assertTrue(payload.positive_prompt.strip())
            recs = PromptIntelligenceEngine.recommend_rigs(prompt, target=TargetEngine.FLUX, num_recommendations=3)
            self.assertEqual(recs[0].profile_id, expected_pid)

    def test_presets_present_in_python_and_web_template(self) -> None:
        matched_pids = {v["profile"] for v in CAMERA_PRESETS.values()}
        for pid in NEW_PROFILES:
            self.assertIn(pid, matched_pids)
        for key, spec in CAMERA_PRESETS.items():
            if spec["profile"] in NEW_PROFILES:
                self.assertIn(f'value="{key}"', HTML_TEMPLATE)
                self.assertIn(f"{key}:", HTML_TEMPLATE)


if __name__ == "__main__":
    unittest.main()
