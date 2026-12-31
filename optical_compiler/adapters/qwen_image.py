"""Adapter for Alibaba Qwen-Image-2.1-Turbo (7B Single-Stream DiT Q8_0 + Qwen3-VL-8B)."""

from __future__ import annotations

import re
from typing import List

from ..models import (
    CameraProfile,
    CompiledPayload,
    ReferenceMode,
    SceneInput,
    TargetEngine,
)
from .base import BaseAdapter

# Official Qwen-Image-2.1 / Turbo aspect ratio presets (High-Acuity 1.3MP Native Sweet Spot, exact multiples of 64)
QWEN_ASPECT_RESOLUTIONS: dict[str, tuple[int, int]] = {
    "1:1": (1152, 1152),
    "4:3": (1280, 960),
    "3:4": (960, 1280),
    "4:5": (1024, 1280),
    "5:4": (1280, 1024),
    "3:2": (1344, 896),
    "2:3": (896, 1344),
    "16:9": (1472, 832),
    "9:16": (832, 1472),
    "21:9": (1664, 704),
}


class QwenImageAdapter(BaseAdapter):
    """Compiles prompts optimized for Qwen-Image-2.1-Turbo (Unsloth Q8_0 GGUF / Apple Metal)."""

    target_engine = TargetEngine.QWEN_IMAGE

    def compile(self, scene: SceneInput, profile: CameraProfile) -> CompiledPayload:
        if scene.lean_mode:
            return self._compile_lean(scene, profile)
        optics = profile.sensor_and_optics
        lighting = profile.lighting_and_exposure
        shield = profile.negative_embeddings
        ref = scene.reference

        is_outpaint = ref and ref.mode == ReferenceMode.OUTPAINT_FULL_BODY
        is_product_lock = (ref and ref.mode == ReferenceMode.PRODUCT_LOCK) or scene.has_product_lock
        is_transform_adapt = ref and ref.mode == ReferenceMode.TRANSFORM_ADAPT
        has_subject_ref = bool(
            ref and ref.mode != ReferenceMode.NONE and not is_outpaint and not is_product_lock
        )

        sentences: List[str] = []

        if scene.is_policy_safe:
            sentences.append(
                "Policy-Safe Compliance: Dignified editorial photographic capture adhering to platform standards with fully clothed subject."
            )

        # 1. Primary Visual Directive for Qwen3-VL-8B Text + Vision Encoder
        subj_clean = scene.subject.strip().rstrip(".")
        attire_haystack = f"{subj_clean} {scene.wardrobe or ''} {scene.mood or ''}".lower()
        is_unclothed = bool(
            re.search(
                r"\b(?:naked|nude|nudity|unclothed|undressed|no\s+clothes|no\s+shorts|no\s+shirt|skinny[- ]dipping|topless|shirtless|bare[- ]?chested)\b",
                attire_haystack,
            )
        )
        has_expr_change = bool(
            re.search(
                r"\b(?:smile|smiling|laugh|laughing|flirtatious|wink|grin|expression|teeth|joyful)\b",
                attire_haystack,
            )
        )
        if is_outpaint:
            sentences.append(
                f"Create a photorealistic full-body photograph extending downward from the input reference image of {subj_clean}, "
                "showing the complete head-to-toe figure with natural ground contact while preserving exact facial geometry, hair, and wardrobe fabric."
            )
        elif is_product_lock:
            sentences.append(
                f"Photorealistic commercial studio product photograph of {subj_clean}, preserving exact reference SKU proportions, "
                "packaging geometry, seam lines, and authentic material specular response."
            )
            if scene.sku_color:
                sentences.append(f"Exact color calibration matching {scene.sku_color}.")
            if scene.material_finish:
                sentences.append(f"Surface material finish: {scene.material_finish}.")
            if scene.label_kerning:
                sentences.append(
                    f"Typography & Label Rule: Render exact crisp lettering reading \"{scene.label_kerning}\" with uniform kerning and zero character warping."
                )
        elif is_transform_adapt:
            frame_clean = (scene.framing or "").strip()
            already_framed = bool(
                frame_clean
                and any(
                    tok in subj_clean.lower()
                    for tok in ("full frame", "knees up", "waist up", "close-up", "full body", "full-length", frame_clean.lower())
                )
            )
            frame_txt = f"{frame_clean} of " if (frame_clean and not already_framed) else ""
            sentences.append(
                f"Reference Subject Identity Lock: Edit the attached reference image while keeping the person's identity, facial structure, and build: "
                f"generate a hyper-realistic 4D photograph showing {frame_txt}{subj_clean}."
            )
            if ref.preserved_elements:
                filtered_preserved = [
                    pe
                    for pe in ref.preserved_elements
                    if not (has_expr_change and "gaze" in pe.lower())
                ]
                if filtered_preserved:
                    sentences.append(
                        f"Preserve from reference image ({int(round(ref.fidelity_lock * 100))}% fidelity): "
                        + ", ".join(filtered_preserved)
                        + "."
                    )
        elif has_subject_ref:
            frame_txt = f" ({scene.framing.strip()})" if scene.framing else ""
            sentences.append(
                f"Photorealistic high-acuity photograph{frame_txt} strictly locking the exact subject from the attached reference image "
                f"(preserving facial bone structure, eye geometry, skin tone, expression, and physical proportions) while executing: {subj_clean}."
            )
            if ref.preserved_elements:
                sentences.append(
                    f"Reference Lock Elements ({int(round(ref.fidelity_lock * 100))}% fidelity): "
                    + ", ".join(ref.preserved_elements)
                    + "."
                )
        else:
            is_portrait = any(
                k in f"{scene.framing} {scene.subject}".lower()
                for k in (
                    "portrait",
                    "headshot",
                    "close-up",
                    "male",
                    "female",
                    "man",
                    "woman",
                    "person",
                    "model",
                    "dancer",
                    "worker",
                    "craftsman",
                    "people",
                    "face",
                    "beauty",
                    "editorial",
                )
            ) and not is_product_lock
            has_explicit_rear = any(
                k in (scene.camera_angle or "").lower()
                for k in ("behind", "rear", "from back", "back view")
            )
            has_expr_cues = has_expr_change or any(
                k in subj_clean.lower()
                for k in ("eye contact", "facing camera", "faces the camera", "facing the camera", "looking at camera", "pose", "erotic", "sensual")
            )
            gaze_clause = (
                ", facing the camera"
                if (is_portrait and not has_explicit_rear and not has_expr_cues)
                else ""
            )
            if scene.framing:
                lead = f"{scene.framing} of {subj_clean}"
            elif subj_clean.lower().startswith(
                ("a ", "an ", "the ", "portrait", "editorial", "commercial", "photograph", "close-up", "macro", "wide")
            ):
                lead = f"Photorealistic {subj_clean[0].lower() + subj_clean[1:]}" if not subj_clean.lower().startswith("photorealistic") else subj_clean
            else:
                lead = f"Photorealistic editorial photograph of {subj_clean}"
            sentences.append(f"{lead}{gaze_clause}.")

        # 2. Scene Environment, Wardrobe, and Atmosphere
        env_clauses: List[str] = []
        if scene.environment:
            env_clauses.append(f"set in {scene.environment}")
        if scene.wardrobe:
            env_clauses.append(f"wearing {scene.wardrobe}")
        if scene.mood:
            env_clauses.append(f"conveying a {scene.mood} atmosphere")
        if env_clauses:
            sentences.append("The scene is " + ", ".join(env_clauses) + ".")

        # 3. Physical Camera Body, Lens, and Aperture Physics
        clean_camera = optics.camera_system.split("(")[0].strip()
        clean_lens = (scene.lens or optics.lens).split("(")[0].strip()
        aperture = scene.aperture or optics.aperture_sweet_spot

        f_num = 5.6
        try:
            if "f/" in aperture:
                f_num = float(aperture.replace("f/", "").split()[0])
            elif "T" in aperture:
                f_num = float(aperture.replace("T", "").split()[0])
        except Exception:
            f_num = 5.6

        if f_num <= 2.8:
            dof_clause = "shallow optical depth of field with smooth circular bokeh falloff and crisp subject separation"
        else:
            dof_clause = "deep optical sweet-spot depth of field with corner-to-corner MTF sharpness"

        sentences.append(
            f"Captured on {clean_camera} with {clean_lens} at {aperture} ({optics.iso_base}, {optics.dynamic_range}). "
            f"Exhibits {dof_clause}, zero digital oversharpening halos, and natural optical vignette."
        )

        # 4. Lighting Geometry & Tonal Roll-Off
        lighting_setup = scene.lighting or f"{lighting.primary_lighting}. {lighting.light_transport}"
        sentences.append(
            f"Lighting: {lighting_setup}, with physically accurate specular highlights, natural shadow roll-off, and true color fidelity."
        )

        # 5. Epidermal & Material Micro-Texture Protocol
        surface_sentence = (
            "Unretouched 16-bit optical sensor rendering: authentic human skin micro-relief with resolved pores, fine vellus hair, "
            "and realistic subsurface scattering without plastic smoothing or waxy AI artifacts."
        )
        if scene.wardrobe and not is_unclothed:
            surface_sentence += " Fabric weave and surface materials show crisp physical texture."
        sentences.append(surface_sentence)

        if scene.has_hand_lock:
            sentences.append(
                "Anatomical hand lock: five distinct articulating fingers per hand with accurate knuckle folds, tendon lines, and natural grip geometry."
            )

        neg_tokens = shield.all_tokens(
            include_anti_drift=bool(ref),
            include_branding=scene.suppress_text_branding and not is_product_lock,
            include_compression=True,
            include_outpaint=is_outpaint,
            include_skin_realism=scene.human_skin_realism,
            include_product_drift=is_product_lock,
            include_hand_drift=scene.has_hand_lock,
            include_body_distortion=scene.has_body_morphology,
        )
        neg_tokens.extend(
            [
                "plastic skin",
                "waxy face",
                "airbrushed",
                "CGI",
                "3d render",
                "over-sharpened edge halos",
                "distorted anatomy",
                "gibberish text",
            ]
        )

        if is_unclothed:
            neg_tokens = [t for t in neg_tokens if "clothing" not in t.lower() and "shoes" not in t.lower()]
        positive_prompt = " ".join(sentences)
        negative_prompt = ", ".join(dict.fromkeys(neg_tokens))
        w_px, h_px = QWEN_ASPECT_RESOLUTIONS.get(scene.aspect_ratio, (1024, 1024))

        return CompiledPayload(
            target_engine=self.target_engine,
            positive_prompt=positive_prompt,
            negative_prompt=negative_prompt,
            parameters={
                "engine": "Qwen-Image-2.1-Turbo (Unsloth Q8_0 GGUF / Apple Metal)",
                "diffusion_model": "qwen-image-2.1-turbo-Q8_0.gguf",
                "llm": "Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf",
                "vae": "qwen_image_2.1_vae_bf16.safetensors",
                "steps": 8,
                "cfg_scale": 1.0,
                "sampling_method": "euler",
                "sigmas": "qwen-image-2.1-turbo",
                "width": w_px,
                "height": h_px,
                "aspect_ratio": scene.aspect_ratio,
            },
            metadata={
                "model_family": "qwen_image_2_1_turbo",
                "model_name": "Qwen-Image-2.1-Turbo (7B DiT Q8_0 + Qwen3-VL-8B)",
                "quantization": "Unsloth Dynamic 2.0 Q8_0 (INT8)",
                "local_metal_ready": True,
            },
        )

    def _compile_lean(self, scene: SceneInput, profile: CameraProfile) -> CompiledPayload:
        """Compile a crisp, front-loaded prompt tuned for 8-step Qwen-Image-2.1-Turbo (cfg_scale=1.0)."""
        optics = profile.sensor_and_optics
        lighting = profile.lighting_and_exposure
        ref = scene.reference

        subj_clean = scene.subject.strip().rstrip(".")
        is_transform_adapt = bool(ref and ref.mode == ReferenceMode.TRANSFORM_ADAPT)
        is_outpaint = bool(ref and ref.mode == ReferenceMode.OUTPAINT_FULL_BODY)
        is_ref = bool(ref and ref.mode != ReferenceMode.NONE)

        parts: List[str] = []
        if is_outpaint:
            parts.append(f"Extend the attached photo to a full-body photograph of {subj_clean}.")
        elif is_transform_adapt:
            parts.append(f"Edit the attached photo while keeping the person's identity, face, and build: {subj_clean}.")
        elif is_ref:
            parts.append(f"Using the subject from the attached photo, capture {subj_clean}.")
        elif scene.framing:
            parts.append(f"{scene.framing.strip()} of {subj_clean}.")
        else:
            parts.append(f"{subj_clean}.")

        if scene.environment:
            parts.append(f"Environment: {scene.environment}.")
        if scene.wardrobe:
            parts.append(f"Wearing {scene.wardrobe}.")
        if scene.mood:
            parts.append(f"Mood: {scene.mood}.")

        clean_camera = optics.camera_system.split("(")[0].strip()
        clean_lens = (scene.lens or optics.lens).split("(")[0].strip()
        aperture = scene.aperture or optics.aperture_sweet_spot
        light_raw = (scene.lighting or lighting.primary_lighting or "").split(".")[0].strip()
        parts.append(f"Shot on {clean_camera}, {clean_lens} at {aperture}, {light_raw}.")
        if scene.human_skin_realism:
            parts.append("Authentic natural skin pores, fine vellus hair, zero smoothing.")

        w_px, h_px = QWEN_ASPECT_RESOLUTIONS.get(scene.aspect_ratio, (1024, 1024))
        return CompiledPayload(
            target_engine=self.target_engine,
            positive_prompt=" ".join(parts),
            negative_prompt="",
            parameters={
                "engine": "Qwen-Image-2.1-Turbo (Unsloth Q8_0 GGUF / Apple Metal)",
                "diffusion_model": "qwen-image-2.1-turbo-Q8_0.gguf",
                "llm": "Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf",
                "vae": "qwen_image_2.1_vae_bf16.safetensors",
                "steps": 8,
                "cfg_scale": 1.0,
                "sampling_method": "euler",
                "sigmas": "qwen-image-2.1-turbo",
                "width": w_px,
                "height": h_px,
                "aspect_ratio": scene.aspect_ratio,
                "lean_mode": True,
            },
            metadata={
                "model_family": "qwen_image_2_1_turbo",
                "model_name": "Qwen-Image-2.1-Turbo (7B DiT Q8_0 + Qwen3-VL-8B)",
                "quantization": "Unsloth Dynamic 2.0 Q8_0 (INT8)",
                "local_metal_ready": True,
                "lean_mode": True,
            },
        )
