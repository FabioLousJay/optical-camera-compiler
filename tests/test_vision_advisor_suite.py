"""Verification suite for Local Ollama Vision Prompt Advisor & snow/fog weather intelligence."""

from __future__ import annotations

import io
import json
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from optical_compiler.intelligence import PromptIntelligenceEngine
from optical_compiler.vision_advisor import (
    MAX_VLM_EDGE_PX,
    _load_image_base64,
    analyze_reference_image,
    get_vision_status,
)
from optical_compiler.web import HTML_TEMPLATE, StudioAPIHandler


class _FakeHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        return None


class VisionAdvisorSuiteTest(unittest.TestCase):
    def test_weather_snow_fog_no_longer_uses_studio_strobe(self) -> None:
        intent = PromptIntelligenceEngine.extract_intent(
            "Portrait of a man standing in a snowing day, foggy evening dusk"
        )
        self.assertTrue(intent.is_outdoor_intent)
        self.assertIn("snowing", intent.lighting_cues)
        self.assertIn("fog", intent.lighting_cues)

        recs = PromptIntelligenceEngine.recommend_rigs(
            "Man in dark wool coat standing in a snowing day, fog evening dusk",
            num_recommendations=3,
        )
        self.assertEqual(len(recs), 3)
        for rec in recs:
            self.assertEqual(rec.lighting_key, "window_daylight")
            self.assertNotIn("strobe", rec.lighting.lower())

    def test_get_vision_status_orders_installed_vision_models(self) -> None:
        fake_tags = {
            "models": [
                {"name": "llama3.2:latest"},
                {"name": "qwen3-vl:8b"},
                {"name": "qwen3-vl:30b"},
                {"name": "qwen3-vl:235b-cloud"},
            ]
        }
        with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(fake_tags)):
            st = get_vision_status()
        self.assertTrue(st["ollama_reachable"])
        self.assertTrue(st["ready"])
        self.assertEqual(st["recommended_model"], "qwen3-vl:30b")
        self.assertEqual(st["vision_models"], ["qwen3-vl:30b", "qwen3-vl:8b"])
        self.assertNotIn("qwen3-vl:235b-cloud", st["vision_models"])

    def test_get_vision_status_ranks_muse_glimmer_above_qwen3_vl(self) -> None:
        fake_tags = {
            "models": [
                {"name": "qwen3-vl:30b"},
                {"name": "muse-glimmer-1.5-uncensored-vision:30b-q6"},
                {"name": "llama3.2:latest"},
            ]
        }
        with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(fake_tags)):
            st = get_vision_status()
        self.assertTrue(st["ollama_reachable"])
        self.assertTrue(st["ready"])
        self.assertEqual(st["recommended_model"], "muse-glimmer-1.5-uncensored-vision:30b-q6")
        self.assertEqual(
            st["vision_models"],
            ["muse-glimmer-1.5-uncensored-vision:30b-q6", "qwen3-vl:30b"],
        )

    def test_analyze_reference_image_returns_prompt_and_3_compiled_rigs(self) -> None:
        fake_tags = {"models": [{"name": "muse-glimmer-1.5-uncensored-vision:30b-q6"}]}
        fake_chat = {
            "message": {
                "content": json.dumps({
                    "observed_subject": "Middle-aged man with trimmed beard wearing dark wool coat",
                    "observed_lighting": "Indoor neutral light",
                    "transformed_scene": "Middle-aged man with trimmed beard in dark wool coat standing outdoors in falling snow and dense evening fog",
                    "framing": "three-quarter environmental portrait",
                    "environment": "snowy twilight avenue shrouded in dense evening fog",
                    "wardrobe": "heavy dark wool coat with snowflakes on shoulders",
                    "mood": "quiet cold winter atmosphere with soft diffused fog light",
                })
            }
        }
        captured_chat_reqs: list[dict] = []

        def fake_urlopen(req, timeout=10):
            url = req if isinstance(req, str) else req.full_url
            if url.endswith("/api/tags"):
                return _FakeHTTPResponse(fake_tags)
            captured_chat_reqs.append(json.loads(req.data.decode("utf-8")))
            return _FakeHTTPResponse(fake_chat)

        tiny_png_b64 = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            res = analyze_reference_image(
                data_url=tiny_png_b64,
                user_goal="Man in the reference image, in a snowing day, fog evening",
                target="midjourney",
                lean_mode=True,
                num_recommendations=3,
            )

        self.assertEqual(res["model_used"], "muse-glimmer-1.5-uncensored-vision:30b-q6")
        self.assertEqual(res["keep_alive"], 0)
        self.assertEqual(captured_chat_reqs[0]["keep_alive"], 0)
        self.assertEqual(len(res["recommendations"]), 3)
        for rec in res["recommendations"]:
            self.assertTrue(rec["compiled_prompt"].strip())
            self.assertLessEqual(len(rec["compiled_prompt"].split()), 60)

    def test_web_ui_elements_and_http_endpoints(self) -> None:
        for dom_id in (
            'id="visionAdvisorStatusBadge"',
            'id="visionGoalInput"',
            'id="visionModelSelect"',
            'id="btnRunVisionAdvisor"',
            "copyRecCompiledPrompt",
        ):
            self.assertIn(dom_id, HTML_TEMPLATE)

        def call_handler(method: str, path: str, body: bytes = b"") -> tuple[int, bytes]:
            headers = [f"{method} {path} HTTP/1.1", "Host: localhost"]
            if body:
                headers.append(f"Content-Length: {len(body)}")
                headers.append("Content-Type: application/json")
            headers.extend(["", ""])
            raw = "\r\n".join(headers).encode("utf-8") + body
            sock = MagicMock()
            sock.makefile.return_value = io.BytesIO()
            h = StudioAPIHandler.__new__(StudioAPIHandler)
            h.rfile = io.BytesIO(raw)
            h.wfile = io.BytesIO()
            h.connection = sock
            h.client_address = ("127.0.0.1", 55555)
            h.server = MagicMock()
            h.close_connection = False
            h.handle_one_request()
            h.wfile.seek(0)
            head, _, content = h.wfile.read().partition(b"\r\n\r\n")
            code = int(head.decode("utf-8").split("\r\n")[0].split(" ")[1])
            return code, content

        with patch(
            "optical_compiler.vision_advisor.get_vision_status",
            return_value={
                "ollama_reachable": True,
                "ready": True,
                "vision_models": ["muse-glimmer-1.5-uncensored-vision:30b-q6"],
                "recommended_model": "muse-glimmer-1.5-uncensored-vision:30b-q6",
            },
        ):
            code, content = call_handler("GET", "/api/vision/status")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(content)["recommended_model"], "muse-glimmer-1.5-uncensored-vision:30b-q6")

        code_bad, _ = call_handler("POST", "/api/vision/analyze", b'{"user_goal":"snow"}')
        self.assertEqual(code_bad, 400)

    def test_large_rgba_image_is_downscaled_to_compact_rgb_jpeg(self) -> None:
        import base64
        import tempfile
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmpdir:
            big_png = Path(tmpdir) / "oversized_rgba.png"
            Image.new("RGBA", (3200, 2400), (120, 140, 160, 255)).save(big_png, format="PNG")
            b64_out = _load_image_base64(image_path=str(big_png))
            decoded = base64.b64decode(b64_out)
            with Image.open(io.BytesIO(decoded)) as out_im:
                self.assertEqual(out_im.format, "JPEG")
                self.assertEqual(out_im.mode, "RGB")
                self.assertLessEqual(max(out_im.size), MAX_VLM_EDGE_PX)
                self.assertEqual(out_im.size, (1600, 1200))
            self.assertLess(len(decoded), 256 * 1024)

    def test_unclothed_outdoor_pond_compile_and_turbo_condense(self) -> None:
        from optical_compiler import compile_scene
        from optical_compiler.models import ReferenceImageInput, ReferenceMode, SceneInput
        from optical_compiler.qwen_engine import _condense_prompt_for_turbo_ref_edit

        user_prompt = (
            "Full frame portrait from knees up of the same middle-aged man, now completely naked with wet skin "
            "glistening under bright natural sunlight; he stands confidently by a calm pond, trees and greenery "
            "in the background, his expression a flirtatious, open, and beautiful full smile as he faces the camera."
        )
        recs = PromptIntelligenceEngine.recommend_rigs(user_prompt, target="qwen_image", num_recommendations=3)
        self.assertEqual(recs[0].lighting_key, "window_daylight")
        self.assertNotIn("strobe", recs[0].lighting.lower())
        self.assertNotIn("dignified", recs[0].clean_scene.lower())

        compiled = compile_scene(
            SceneInput(
                subject=recs[0].clean_scene,
                framing="Full frame, from knees up portrait",
                lighting=recs[0].lighting,
                lens=recs[0].lens,
                aperture=recs[0].aperture,
                aspect_ratio="4:5",
                reference=ReferenceImageInput(
                    filename="portrait_input.jpg",
                    mode=ReferenceMode.TRANSFORM_ADAPT,
                    fidelity_lock=0.85,
                    preserved_elements=[
                        "facial geometry and bone structure",
                        "eye shape and gaze direction",
                        "anatomical proportions",
                    ],
                ),
            ),
            profile=recs[0].profile_id,
            target="qwen_image",
        )
        pos_low = compiled.positive_prompt.lower()
        self.assertNotIn("consistent wardrobe", pos_low)
        self.assertNotIn("fabric weave", pos_low)
        self.assertNotIn("eye shape and gaze direction", pos_low)
        self.assertNotIn("inconsistent clothing", compiled.negative_prompt.lower())

        condensed = _condense_prompt_for_turbo_ref_edit(compiled.positive_prompt, ref_mode="transform_adapt")
        self.assertIn("completely naked", condensed.lower())
        self.assertIn("phase one", condensed.lower())
        self.assertLess(len(condensed.split()), len(compiled.positive_prompt.split()))
        self.assertEqual(
            _condense_prompt_for_turbo_ref_edit(compiled.positive_prompt, ref_mode="restore_upscale"),
            compiled.positive_prompt,
        )

    def test_zero_unrequested_modesty_or_wardrobe_constraints_across_all_targets(self) -> None:
        from optical_compiler import compile_scene

        for target in ("qwen_image", "flux", "sdxl", "imagen3", "firefly", "midjourney", "gpt_images", "humain"):
            payload = compile_scene(
                "Sensual barefoot portrait of an adult sitting on white sheets in soft morning sun",
                profile="phase_one_iq4",
                target=target,
            )
            pos_low = payload.positive_prompt.lower()
            neg_low = payload.negative_prompt.lower()
            for forbidden in ("dignified", "consistent wardrobe", "correct footwear", "fully clothed", "tasteful", "safe ethical"):
                self.assertNotIn(forbidden, pos_low, f"{target} injected unrequested constraint '{forbidden}'")
            for forbidden_neg in ("inconsistent clothing", "wrong shoes"):
                self.assertNotIn(forbidden_neg, neg_low, f"{target} injected unrequested negative '{forbidden_neg}'")


if __name__ == "__main__":
    unittest.main()
