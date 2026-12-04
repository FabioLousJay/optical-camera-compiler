"""Verification suite for Lean Prompt Mode & Serialization Pruning."""

from __future__ import annotations

import json
import unittest

from optical_compiler.compiler import OpticalCompiler
from optical_compiler.models import SceneInput, TargetEngine
from optical_compiler.web import HTML_TEMPLATE


def _contains_none_or_empty(obj: object) -> bool:
    if obj is None or obj == {} or obj == []:
        return True
    if isinstance(obj, str) and obj == "Not specified":
        return True
    if isinstance(obj, dict):
        if obj.get("active") is False:
            return True
        return any(_contains_none_or_empty(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_contains_none_or_empty(item) for item in obj)
    return False


class LeanModeSuiteTest(unittest.TestCase):
    def test_midjourney_lean_sub_60_word_subject_first(self) -> None:
        compiler = OpticalCompiler(profile="phase_one_iq4")
        subject = "Editorial woman standing with hands on waist wearing a golden ring and subtle smile"

        full_mj = compiler.compile(
            SceneInput(subject=subject, aspect_ratio="4:5", lean_mode=False),
            target=TargetEngine.MIDJOURNEY,
        )
        lean_mj = compiler.compile(
            SceneInput(subject=subject, aspect_ratio="4:5", lean_mode=True),
            target=TargetEngine.MIDJOURNEY,
        )

        lean_words = lean_mj.positive_prompt.split()
        self.assertLessEqual(len(lean_words), 60, f"Too long: {len(lean_words)} words -> {lean_mj.positive_prompt}")
        self.assertLess(len(lean_words), len(full_mj.positive_prompt.split()))
        self.assertTrue(lean_mj.positive_prompt.startswith(subject))
        self.assertIn("--ar 4:5", lean_mj.positive_prompt)
        self.assertIn("--style raw", lean_mj.positive_prompt)
        self.assertTrue(lean_mj.parameters.get("lean_mode"))

    def test_imagen_gemini_lean_prose_order_and_size(self) -> None:
        compiler = OpticalCompiler(profile="hasselblad_x2d_ii_100c")
        subject = "Artisan sculptor smiling calmly, hand resting on workbench, warm daylight"

        full_img = compiler.compile(subject, target=TargetEngine.IMAGEN, lean_mode=False)
        lean_img = compiler.compile(subject, target=TargetEngine.IMAGEN, lean_mode=True)

        lean_words = lean_img.positive_prompt.split()
        self.assertLess(len(lean_words), 95)
        self.assertLess(len(lean_words), len(full_img.positive_prompt.split()) // 4)
        self.assertIn(subject, lean_img.positive_prompt)
        self.assertLess(
            lean_img.positive_prompt.index(subject),
            lean_img.positive_prompt.index("Hasselblad"),
        )

    def test_json_lean_prunes_nulls_and_inactive_gates(self) -> None:
        compiler = OpticalCompiler(profile="phase_one_iq4")
        subject = "Natural studio beauty portrait of a smiling model"

        full_json = compiler.compile(subject, target=TargetEngine.JSON_PROMPT, lean_mode=False)
        lean_json = compiler.compile(subject, target=TargetEngine.JSON_PROMPT, lean_mode=True)

        self.assertLess(len(lean_json.positive_prompt), 3500)
        self.assertLess(len(lean_json.positive_prompt), len(full_json.positive_prompt) // 15)

        parsed = json.loads(lean_json.positive_prompt)
        self.assertEqual(parsed.get("serialization_mode"), "lean")
        self.assertFalse(_contains_none_or_empty(parsed), "Lean JSON must not contain None, empty containers, or active:False gates")
        self.assertNotIn("product_fidelity", parsed)
        self.assertNotIn("anamorphic_optics", parsed)
        self.assertNotIn("reconstruction_lock_4x", parsed)
        self.assertIn("human_skin_realism_override_protocol", parsed)
        self.assertIn("midjourney_lean", parsed["compiled_prompts"])
        self.assertLessEqual(len(parsed["compiled_prompts"]["midjourney_lean"].split()), 60)

        # When a gate IS explicitly activated, it MUST be preserved cleanly
        lean_hand = compiler.compile(
            "Portrait holding a porcelain teacup cleanly",
            target=TargetEngine.JSON_PROMPT,
            hand_lock=True,
            lean_mode=True,
        )
        parsed_hand = json.loads(lean_hand.positive_prompt)
        self.assertIn("hand_biomechanics", parsed_hand)
        self.assertTrue(parsed_hand["hand_biomechanics"]["active"])

    def test_web_ui_controls_present(self) -> None:
        self.assertIn('id="chkLeanMode"', HTML_TEMPLATE)
        self.assertIn('id="promptSizeBadge"', HTML_TEMPLATE)
        self.assertIn("lean_mode:", HTML_TEMPLATE)


if __name__ == "__main__":
    unittest.main()
