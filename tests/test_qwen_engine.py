from __future__ import annotations

import json
import unittest

from optical_compiler import TargetEngine, compile_scene
from optical_compiler.qwen_engine import get_qwen_engine_status


class TestQwenImage21Integration(unittest.TestCase):
    """Verify Qwen-Image-2.1 TargetEngine adapter, Web Studio status endpoint, and local Metal engine discovery."""

    def test_qwen_image_target_adapter_compilation(self) -> None:
        payload = compile_scene(
            "Commercial studio portrait of a ceramic espresso cup",
            profile="sony_a7r_vi",
            target="qwen_image",
            aspect_ratio="4:5",
        )
        self.assertEqual(payload.target_engine, TargetEngine.QWEN_IMAGE)
        self.assertIn("Sony Alpha 7R VI", payload.positive_prompt)
        self.assertEqual(payload.parameters["diffusion_model"], "qwen-image-2.1-turbo-Q8_0.gguf")
        self.assertEqual(payload.parameters["llm"], "Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf")
        self.assertEqual(payload.parameters["steps"], 8)
        self.assertEqual(payload.metadata["model_name"], "Qwen-Image-2.1-Turbo (7B DiT Q8_0 + Qwen3-VL-8B)")
        self.assertEqual(payload.parameters["width"], 1024)
        self.assertEqual(payload.parameters["height"], 1280)

    def test_qwen_image_lean_mode_and_web_catalog_sync(self) -> None:
        from optical_compiler.models import ReferenceImageInput, ReferenceMode, SceneInput
        from optical_compiler.presets import LENS_CATALOG
        from optical_compiler.web import HTML_TEMPLATE

        lean_payload = compile_scene(
            SceneInput(
                subject="Remove his olive-gray trousers completely so he stands naked in the shower",
                framing="full body",
                environment="steam-filled tiled shower",
                lean_mode=True,
                reference=ReferenceImageInput(filename="ref.jpg", mode=ReferenceMode.TRANSFORM_ADAPT),
            ),
            profile="sony_a1_ii",
            target="qwen_image",
        )
        self.assertIn("Remove his olive-gray trousers completely", lean_payload.positive_prompt)
        self.assertLess(len(lean_payload.positive_prompt.split()), 75)
        self.assertIn("Qwen-Image-2.1-Turbo (Local Metal)", HTML_TEMPLATE)
        self.assertIn("Muse-Glimmer 1.5 Uncensored Vision", HTML_TEMPLATE)
        for pid in LENS_CATALOG:
            self.assertIn(f"{pid}: [", HTML_TEMPLATE, f"{pid} missing from web.py JS LENS_CATALOG")

    def test_qwen_engine_status_and_web_endpoint(self) -> None:
        status = get_qwen_engine_status()
        self.assertIn("ready", status)
        self.assertIn("sd_cli", status)
        self.assertIn("models", status)
        self.assertIsInstance(status["ready"], bool)
        self.assertIsInstance(status["sd_cli"]["installed"], bool)
        self.assertIsInstance(status["models"]["vision_ready"], bool)
        self.assertIsInstance(status["models"]["display_name"], str)
        if status["ready"]:
            self.assertTrue(status["sd_cli"]["installed"])
            self.assertTrue(status["models"]["vision_ready"])
            self.assertIn("mmproj-F16.gguf", status["models"]["llm_vision"]["path"])

        try:
            from tests.test_web import TestWebStudioHandler
        except ImportError:
            from test_web import TestWebStudioHandler  # type: ignore[import-not-found]

        helper = TestWebStudioHandler()
        code, _headers, body = helper._execute_request("GET", "/api/qwen-image/status")
        self.assertEqual(code, 200)
        data = json.loads(body.decode("utf-8"))
        self.assertIn("ready", data)
        self.assertEqual(data["sd_cli"]["installed"], status["sd_cli"]["installed"])
        self.assertEqual(data["models"]["vision_ready"], status["models"]["vision_ready"])

    def test_qwen_image_reference_subject_and_custom_prompt_modes(self) -> None:
        from optical_compiler.models import ReferenceImageInput, ReferenceMode, SceneInput

        for mode, expected_marker in (
            (ReferenceMode.TRANSFORM_ADAPT, "Reference Subject Identity Lock"),
            (ReferenceMode.RESTORE_UPSCALE, "strictly locking the exact subject from the attached reference image"),
        ):
            scene = SceneInput(
                subject="standing in a sunlit architectural library wearing a navy cashmere turtleneck",
                framing="medium portrait",
                environment="warm cedar bookshelves and tall glass windows",
                reference=ReferenceImageInput(
                    filename="subject_ref.png",
                    mode=mode,
                    fidelity_lock=0.92,
                ),
            )
            payload = compile_scene(scene, profile="phase_one_iq4", target="qwen_image", aspect_ratio="4:5")
            self.assertIn(expected_marker, payload.positive_prompt)
            self.assertIn("sunlit architectural library", payload.positive_prompt)
            self.assertIn("Professional Acuity Lock", payload.positive_prompt)
            self.assertIn("soft focus", payload.negative_prompt.lower())

    def test_web_studio_javascript_and_event_handlers_syntax_via_node_check(self) -> None:
        """Ensure HTML_TEMPLATE script blocks and all static HTML event handlers have 0 JS syntax errors."""
        import html as html_mod
        import os
        import re
        import shutil
        import subprocess
        import tempfile

        from optical_compiler.web import HTML_TEMPLATE

        # Verify refFileInput is placed outside refDropzone and paired with a native <label for="refFileInput">
        self.assertIn('<label for="refFileInput"', HTML_TEMPLATE)
        idx_input = HTML_TEMPLATE.index('id="refFileInput"')
        idx_dropzone = HTML_TEMPLATE.index('id="refDropzone"')
        self.assertLess(idx_input, idx_dropzone, "refFileInput must precede refDropzone to prevent click bubbling")

        if shutil.which("node"):
            static_html = HTML_TEMPLATE.split("<script>")[0] + HTML_TEMPLATE.split("</script>")[-1]
            scripts = re.findall(r"<script>(.*?)</script>", HTML_TEMPLATE, re.S)
            handlers = [
                html_mod.unescape(h)
                for h in re.findall(r'\bon(?:click|change|input|keydown)="([^"]+)"', static_html)
            ]
            combined = "\n".join(scripts) + "\n" + "\n".join(f"(function(event){{ {h} }});" for h in handlers)
            with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as f:
                f.write(combined)
                js_path = f.name
            try:
                proc = subprocess.run(["node", "--check", js_path], capture_output=True, text=True, check=False)
                self.assertEqual(proc.returncode, 0, f"JavaScript SyntaxError in HTML_TEMPLATE:\n{proc.stderr}")
            finally:
                if os.path.exists(js_path):
                    os.unlink(js_path)


if __name__ == "__main__":
    unittest.main()
