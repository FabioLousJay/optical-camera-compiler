"""Local Vision Prompt Advisor powered by Ollama multimodal VLMs (zero cloud dependencies)."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

MAX_VLM_EDGE_PX = 1600
MAX_OLLAMA_RAW_IMAGE_BYTES = 18 * 1024 * 1024

from .compiler import OpticalCompiler
from .intelligence import PromptIntelligenceEngine
from .models import SceneInput, TargetEngine

DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
PREFERRED_VISION_MODELS = (
    "muse-glimmer-1.5-uncensored-vision:30b-q6",
    "muse-glimmer",
    "qwen3-vl:30b",
    "qwen3-vl:32b",
    "qwen2.5vl:32b",
    "qwen3-vl:8b",
    "qwen2.5vl:7b",
    "llama3.2-vision",
    "minicpm-v",
    "gemma3",
    "llava",
)
VISION_NAME_TOKENS = ("muse-glimmer", "vl", "vision", "minicpm-v", "llava", "gemma3", "pixtral", "moondream")


def _is_vision_model(name: str) -> bool:
    low = (name or "").lower()
    if "-cloud" in low:
        return False
    return any(tok in low for tok in VISION_NAME_TOKENS)


def get_vision_status(ollama_url: str = DEFAULT_OLLAMA_URL, timeout: float = 2.5) -> dict[str, Any]:
    """Inspect live Ollama connectivity and installed local Vision-Language models."""
    base_url = (ollama_url or DEFAULT_OLLAMA_URL).rstrip("/")
    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name", "") for m in payload.get("models", []) if m.get("name")]
        vision_models = [m for m in models if _is_vision_model(m)]

        # Order vision models by preferred quality tier
        ordered_vision: list[str] = []
        for pref in PREFERRED_VISION_MODELS:
            for vm in vision_models:
                if vm.lower().startswith(pref.lower()) and vm not in ordered_vision:
                    ordered_vision.append(vm)
        for vm in vision_models:
            if vm not in ordered_vision:
                ordered_vision.append(vm)

        return {
            "ollama_reachable": True,
            "ollama_url": base_url,
            "installed_models": models,
            "vision_models": ordered_vision,
            "recommended_model": ordered_vision[0] if ordered_vision else None,
            "preferred_default": PREFERRED_VISION_MODELS[0],
            "preferred_display_name": "Muse-Glimmer 1.5 Uncensored Vision (30B Q6)",
            "ready": bool(ordered_vision),
        }
    except Exception as err:
        return {
            "ollama_reachable": False,
            "ollama_url": base_url,
            "installed_models": [],
            "vision_models": [],
            "recommended_model": None,
            "preferred_default": PREFERRED_VISION_MODELS[0],
            "preferred_display_name": "Muse-Glimmer 1.5 Uncensored Vision (30B Q6)",
            "ready": False,
            "error": str(err),
        }


def _resize_and_encode_for_vlm(
    raw_bytes: bytes,
    source_path: Optional[Path] = None,
    max_edge: int = MAX_VLM_EDGE_PX,
) -> bytes:
    """Downscale and normalize reference images (e.g. 102MP PNG/TIFF) to compact sRGB JPEG for Ollama.

    Prevents HTTP 413 Payload Too Large rejections and speeds up VLM vision encoding while
    preserving crisp facial, wardrobe, lighting, and environment detail.
    """
    try:
        from PIL import Image, ImageOps

        Image.MAX_IMAGE_PIXELS = None
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            im = ImageOps.exif_transpose(opened)
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[3])
                im = bg
            elif im.mode != "RGB":
                im = im.convert("RGB")

            if max(im.size) > max_edge:
                im.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)

            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=92, optimize=True)
            return buf.getvalue()
    except ImportError:
        pass
    except Exception:
        # Tiny non-image fixtures in unit tests or malformed headers fall through cleanly below
        if len(raw_bytes) <= 256 * 1024:
            return raw_bytes

    sips_bin = shutil.which("sips")
    if sips_bin:
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                in_file = source_path if (source_path and source_path.is_file()) else Path(tmpdir) / "input.img"
                if in_file != source_path:
                    in_file.write_bytes(raw_bytes)
                out_file = Path(tmpdir) / "vlm_resized.jpg"
                proc = subprocess.run(
                    [
                        sips_bin,
                        "-Z",
                        str(max_edge),
                        "-s",
                        "format",
                        "jpeg",
                        "-s",
                        "formatOptions",
                        "92",
                        str(in_file),
                        "--out",
                        str(out_file),
                    ],
                    capture_output=True,
                    check=False,
                    timeout=30,
                )
                if proc.returncode == 0 and out_file.is_file() and out_file.stat().st_size > 0:
                    return out_file.read_bytes()
        except Exception:
            pass

    if len(raw_bytes) > MAX_OLLAMA_RAW_IMAGE_BYTES:
        mb = len(raw_bytes) / (1024 * 1024)
        raise RuntimeError(
            f"Reference image is {mb:.1f} MB and could not be downscaled safely for Ollama "
            "(missing Pillow/sips image decoder)."
        )
    return raw_bytes


def _load_image_base64(
    *,
    image_path: Optional[str] = None,
    data_url: Optional[str] = None,
    repo_root: Optional[Path] = None,
    max_edge: int = MAX_VLM_EDGE_PX,
) -> str:
    """Resolve an uploaded file path or base64 data URL into a VLM-ready compact base64 payload."""
    if data_url and data_url.strip():
        raw = data_url.strip()
        b64_part = raw.split(",", 1)[1].strip() if ("," in raw and raw.lower().startswith("data:")) else raw
        try:
            decoded = base64.b64decode(b64_part, validate=False)
            optimized = _resize_and_encode_for_vlm(decoded, max_edge=max_edge)
            return base64.b64encode(optimized).decode("ascii")
        except Exception:
            if len(b64_part) > MAX_OLLAMA_RAW_IMAGE_BYTES * 4 // 3:
                raise
            return b64_part

    if image_path and image_path.strip():
        candidate = Path(image_path.strip())
        if not candidate.is_absolute() and repo_root is not None:
            rel_candidate = repo_root / candidate
            if rel_candidate.is_file():
                candidate = rel_candidate
        if not candidate.is_file():
            raise FileNotFoundError(f"Reference image not found: {candidate}")
        raw_bytes = candidate.read_bytes()
        optimized = _resize_and_encode_for_vlm(raw_bytes, source_path=candidate, max_edge=max_edge)
        return base64.b64encode(optimized).decode("ascii")

    raise ValueError("Attach a reference image first before running local Vision analysis.")


def _parse_vlm_json(content: str, fallback_goal: str) -> dict[str, str]:
    """Extract clean structured fields from VLM JSON output (with fence-stripping fallback)."""
    text = (content or "").strip()
    fence_match = re.search(r"```(?:json)?\s*(\{[\s\S]*\})\s*```", text)
    if fence_match:
        text = fence_match.group(1)
    elif "{" in text and "}" in text:
        text = text[text.find("{") : text.rfind("}") + 1]

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return {
                "observed_subject": str(parsed.get("observed_subject") or "").strip(),
                "observed_lighting": str(parsed.get("observed_lighting") or "").strip(),
                "transformed_scene": str(parsed.get("transformed_scene") or "").strip(),
                "framing": str(parsed.get("framing") or "").strip(),
                "environment": str(parsed.get("environment") or "").strip(),
                "wardrobe": str(parsed.get("wardrobe") or "").strip(),
                "mood": str(parsed.get("mood") or "").strip(),
            }
    except Exception:
        pass

    plain = re.sub(r"\s+", " ", (content or "")).strip()
    combined = plain if plain else fallback_goal
    return {
        "observed_subject": plain,
        "observed_lighting": "",
        "transformed_scene": combined or "Detailed editorial portrait faithful to reference photo",
        "framing": "",
        "environment": "",
        "wardrobe": "",
        "mood": "",
    }


def analyze_reference_image(
    *,
    image_path: Optional[str] = None,
    data_url: Optional[str] = None,
    user_goal: str = "",
    model: Optional[str] = None,
    target: str = "flux",
    lean_mode: bool = False,
    num_recommendations: int = 3,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    repo_root: Optional[Path] = None,
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Inspect a reference photo via local Ollama VLM and generate a prompt + 3 camera rigs.

    Passes ``"keep_alive": 0`` to Ollama so the ~26 GB model is evicted from unified RAM
    immediately after returning, leaving all 48 GB free for Qwen-Image-2.1-Turbo / Video engines.
    """
    status = get_vision_status(ollama_url=ollama_url)
    if not status["ollama_reachable"]:
        raise RuntimeError(
            f"Local Ollama server is not reachable at {status['ollama_url']}. Start Ollama first."
        )

    chosen_model = (model or "").strip() or status.get("recommended_model")
    if not chosen_model:
        raise RuntimeError(
            f"No local Ollama Vision model installed yet. Pull one first (e.g. `ollama pull {PREFERRED_VISION_MODELS[0]}`)."
        )

    img_b64 = _load_image_base64(image_path=image_path, data_url=data_url, repo_root=repo_root)
    goal_clean = (user_goal or "").strip()

    system_msg = (
        "You are an expert director of photography and optical prompt architect. "
        "Inspect the attached reference photo accurately without inventing camera brands. "
        "Return ONLY valid JSON with keys: "
        "observed_subject, observed_lighting, transformed_scene, framing, environment, wardrobe, mood. "
        "Rules: "
        "(1) observed_subject must describe the real person/subject in the image accurately (age cues, skin tone, hair, facial hair, build, expression, visible clothing). "
        "(2) If user_goal requests a new setting, weather, attire change/removal, framing change, or expression change, transformed_scene MUST keep the reference subject's identity and key features while using clear concrete visual phrasing for the edits (e.g. removing specific visible garments if nudity/outfit change is asked, pulling framing back if wider shot is asked, visible open-mouthed smile if smiling is asked) in vivid photographic prose. "
        "(3) If user_goal is empty, transformed_scene must faithfully describe the attached photo as a photographic scene prompt. "
        "(4) Do NOT mention camera models or lenses inside transformed_scene — our deterministic Optical Compiler supplies the 3 camera rigs."
    )

    user_msg = (
        f"Desired outcome / edits from the user: {goal_clean}"
        if goal_clean
        else "No transformations requested — describe the reference photo faithfully as a clean photography scene ready for optical camera compilation."
    )

    req_body = json.dumps({
        "model": chosen_model,
        "stream": False,
        "keep_alive": 0,  # Immediate RAM eviction after inference
        "format": "json",
        "options": {"temperature": 0.25},
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg, "images": [img_b64]},
        ],
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{status['ollama_url']}/api/chat",
        data=req_body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            ollama_data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="ignore").strip()
        if err.code == 413:
            raise RuntimeError(
                f"Ollama rejected image payload as too large (HTTP 413, ~{len(req_body)/(1024*1024):.1f} MB). "
                f"Detail: {detail or 'request entity too large'}"
            ) from err
        raise RuntimeError(f"Ollama returned HTTP {err.code}: {detail}") from err

    raw_content = ((ollama_data.get("message") or {}).get("content") or "").strip()
    parsed = _parse_vlm_json(raw_content, goal_clean)
    transformed_scene = parsed["transformed_scene"] or parsed["observed_subject"] or goal_clean

    # Combine transformed_scene + goal weather/mood cues for deterministic rig selection
    advisor_query = transformed_scene
    if goal_clean and goal_clean.lower() not in transformed_scene.lower():
        advisor_query = f"{transformed_scene.rstrip('. ')}. {goal_clean}"

    target_engine = TargetEngine.from_str(target)
    recs = PromptIntelligenceEngine.recommend_rigs(
        advisor_query,
        target=target_engine,
        num_recommendations=num_recommendations,
    )

    compiled_recs: list[dict[str, Any]] = []
    for rec in recs:
        rec_dict = rec.to_dict()
        scene_obj = SceneInput(
            subject=transformed_scene,
            framing=rec.framing or parsed["framing"] or None,
            environment=parsed["environment"] or rec.extracted_environment or None,
            wardrobe=parsed["wardrobe"] or None,
            mood=parsed["mood"] or None,
            lens=rec.lens,
            aperture=rec.aperture,
            lighting=rec.lighting,
            aspect_ratio=rec.aspect_ratio,
            film_stock=rec.film_stock,
            lean_mode=bool(lean_mode),
        )
        compiled = OpticalCompiler(profile=rec.profile_id).compile(scene_obj, target=target_engine)
        rec_dict["compiled_prompt"] = compiled.positive_prompt
        rec_dict["compiled_unified_prompt"] = compiled.unified_prompt
        rec_dict["compiled_negative"] = compiled.negative_prompt
        rec_dict["compiled_target"] = target_engine.value
        compiled_recs.append(rec_dict)

    return {
        "model_used": chosen_model,
        "keep_alive": 0,
        "user_goal": goal_clean,
        "observed_subject": parsed["observed_subject"],
        "observed_lighting": parsed["observed_lighting"],
        "transformed_scene": transformed_scene,
        "framing": parsed["framing"],
        "environment": parsed["environment"],
        "wardrobe": parsed["wardrobe"],
        "mood": parsed["mood"],
        "recommendations": compiled_recs,
    }
