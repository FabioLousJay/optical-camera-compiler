"""Verification suite for Kitamura Top 10 best-selling lenses optical fit & parity."""

from __future__ import annotations

import unittest

from optical_compiler.compiler import OpticalCompiler
from optical_compiler.models import SceneInput, TargetEngine
from optical_compiler.presets import LENS_CATALOG
from optical_compiler.web import HTML_TEMPLATE


class KitamuraTop10LensesTest(unittest.TestCase):
    def test_full_frame_compatible_chart_lenses_applied_and_synced_to_web(self) -> None:
        expected_matrix = {
            "sony_a7c_ii": [
                "Sigma 28-70mm f/2.8 DG DN | C",
                "Sigma 85mm f/1.4 DG DN Art",
                "Tamron 25-200mm f/2.8-5.6 Di III VXD G2",
            ],
            "sony_a1_ii": [
                "Sigma 85mm f/1.4 DG DN Art",
                "Sigma 28-70mm f/2.8 DG DN | C",
                "Tamron 25-200mm f/2.8-5.6 Di III VXD G2",
            ],
            "sony_a7r_vi": [
                "Sigma 85mm f/1.4 DG DN Art",
                "Sigma 28-70mm f/2.8 DG DN | C",
                "Tamron 25-200mm f/2.8-5.6 Di III VXD G2",
            ],
            "sony_a7rv": [
                "Sigma 85mm f/1.4 DG DN Art",
                "Sigma 28-70mm f/2.8 DG DN | C",
                "Tamron 25-200mm f/2.8-5.6 Di III VXD G2",
            ],
            "sony_fx5": [
                "Sigma 28-70mm f/2.8 DG DN | C",
                "Sigma 85mm f/1.4 DG DN Art",
            ],
            "sony_fx3": [
                "Sigma 28-70mm f/2.8 DG DN | C",
                "Sigma 85mm f/1.4 DG DN Art",
                "Tamron 25-200mm f/2.8-5.6 Di III VXD G2",
            ],
            "sony_fx6": [
                "Sigma 28-70mm f/2.8 DG DN | C",
                "Sigma 85mm f/1.4 DG DN Art",
                "Tamron 25-200mm f/2.8-5.6 Di III VXD G2",
            ],
            "canon_eos_r5_ii": [
                "Canon RF 28-70mm f/2.8 IS STM",
                "Canon RF 100-400mm f/5.6-8 IS USM",
                "Canon RF 50mm f/1.8 STM",
            ],
            "canon_eos_r6_iii": [
                "Canon RF 28-70mm f/2.8 IS STM",
                "Canon RF 100-400mm f/5.6-8 IS USM",
                "Canon RF 50mm f/1.8 STM",
            ],
            "canon_eos_r1": [
                "Canon RF 28-70mm f/2.8 IS STM",
                "Canon RF 100-400mm f/5.6-8 IS USM",
                "Canon RF 50mm f/1.8 STM",
            ],
            "nikon_z9": [
                "NIKKOR Z 24-70mm f/2.8 S II",
                "NIKKOR Z 24-120mm f/4 S",
            ],
            "nikon_z5_ii": [
                "NIKKOR Z 24-120mm f/4 S",
                "NIKKOR Z 24-70mm f/2.8 S II",
            ],
            "sony_a6700": [
                "Sigma 18-50mm f/2.8 DC DN | C",
                "Sigma 28-70mm f/2.8 DG DN | C",
                "Sigma 85mm f/1.4 DG DN Art",
                "Tamron 25-200mm f/2.8-5.6 Di III VXD G2",
            ],
            "sony_fx30": [
                "Sigma 18-50mm f/2.8 DC DN | C",
                "Sigma 28-70mm f/2.8 DG DN | C",
            ],
            "sony_a9_iii": [
                "Sigma 85mm f/1.4 DG DN Art",
                "Sigma 28-70mm f/2.8 DG DN | C",
                "Tamron 25-200mm f/2.8-5.6 Di III VXD G2",
            ],
            "sony_a7_v": [
                "Sigma 28-70mm f/2.8 DG DN | C",
                "Sigma 85mm f/1.4 DG DN Art",
                "Tamron 25-200mm f/2.8-5.6 Di III VXD G2",
            ],
            "sony_a7cr": [
                "Sigma 85mm f/1.4 DG DN Art",
                "Sigma 28-70mm f/2.8 DG DN | C",
                "Tamron 25-200mm f/2.8-5.6 Di III VXD G2",
            ],
            "canon_eos_r7": [
                "Sigma 18-50mm f/2.8 DC DN | C",
                "Canon RF 28-70mm f/2.8 IS STM",
                "Canon RF 100-400mm f/5.6-8 IS USM",
                "Canon RF 50mm f/1.8 STM",
            ],
            "canon_eos_r3": [
                "Canon RF 28-70mm f/2.8 IS STM",
                "Canon RF 100-400mm f/5.6-8 IS USM",
                "Canon RF 50mm f/1.8 STM",
            ],
            "canon_eos_r5_c": [
                "Canon RF 28-70mm f/2.8 IS STM",
                "Canon RF 100-400mm f/5.6-8 IS USM",
                "Canon RF 50mm f/1.8 STM",
            ],
            "canon_eos_c80": [
                "Canon RF 28-70mm f/2.8 IS STM",
                "Canon RF 100-400mm f/5.6-8 IS USM",
                "Canon RF 50mm f/1.8 STM",
            ],
            "nikon_z8": [
                "NIKKOR Z 24-70mm f/2.8 S II",
                "NIKKOR Z 24-120mm f/4 S",
            ],
            "nikon_z6_iii": [
                "NIKKOR Z 24-120mm f/4 S",
                "NIKKOR Z 24-70mm f/2.8 S II",
            ],
            "nikon_zf": [
                "NIKKOR Z 24-120mm f/4 S",
                "NIKKOR Z 24-70mm f/2.8 S II",
            ],
        }

        for profile_id, substrings in expected_matrix.items():
            catalog_blob = "\n".join(LENS_CATALOG[profile_id])
            for sub in substrings:
                self.assertIn(sub, catalog_blob, f"{sub!r} missing in presets.py LENS_CATALOG[{profile_id}]")
                self.assertIn(sub, HTML_TEMPLATE, f"{sub!r} missing in web.py HTML_TEMPLATE")

            compiler = OpticalCompiler(profile=profile_id)
            matching_lens = next(l for l in LENS_CATALOG[profile_id] if substrings[0] in l)
            payload = compiler.compile(
                SceneInput(subject="Editorial street portrait in soft daylight", lens=matching_lens),
                target=TargetEngine.FLUX,
            )
            self.assertIn(substrings[0], payload.positive_prompt)

    def test_apsc_dc_dn_not_misapplied_to_full_frame_bodies(self) -> None:
        ff_bodies = (
            "sony_a1_ii", "sony_a7c_ii", "sony_a7r_vi", "sony_a7rv", "sony_a9_iii", "sony_a7_v", "sony_a7cr",
            "sony_fx3", "sony_fx5", "sony_fx6", "sony_fx9", "sony_burano", "sony_venice",
            "canon_eos_r1", "canon_eos_r5_ii", "canon_eos_r6_iii", "canon_eos_r3", "canon_eos_r5_c", "canon_eos_c80",
            "nikon_z9", "nikon_z8", "nikon_z6_iii", "nikon_zf", "nikon_z5_ii",
        )
        for pid in ff_bodies:
            for lens in LENS_CATALOG.get(pid, []):
                self.assertNotIn("18-50mm f/2.8 DC DN", lens, f"APS-C DC DN lens wrongly on full-frame {pid}")

    def test_dslr_bodies_do_not_receive_mirrorless_mounts(self) -> None:
        for pid in ("nikon_d850", "nikon_d780", "nikon_d500", "nikon_d3500"):
            for lens in LENS_CATALOG[pid]:
                self.assertNotIn("NIKKOR Z", lens)
        for pid in ("canon_eos_5d_iv", "canon_eos_5d_iii", "canon_eos_90d", "canon_eos_850d", "canon_eos_250d"):
            for lens in LENS_CATALOG[pid]:
                self.assertNotIn("Canon RF", lens)


if __name__ == "__main__":
    unittest.main()
