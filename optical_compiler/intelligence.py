"""AI Rig Advisor & Multi-Rig Recommendation Engine with Anti-Drift & Anti-Hallucination Quality Gate.

Provides intelligent scene intent analysis, automated 3-tier camera rig recommendations
(1st Best Primary Optical Master, 2nd Best Distinct Aesthetic, 3rd Best High-Character Rig),
photorealistic prompt enhancement, and strict quality gate certification.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import re
from typing import Any, Optional, Union

from .models import TargetEngine
from .presets import LENS_CATALOG


# ==============================================================================
# 1. DATA MODELS & TELEMETRY
# ==============================================================================

@dataclass
class SceneIntent:
    """Structured semantic intent extracted from a raw scene prompt."""
    raw_prompt: str
    primary_genre: str  # portrait, street, architecture, wildlife, sports_action, macro_detail, cinema, landscape, fashion, documentary, still_life
    subject_entities: list[str] = field(default_factory=list)
    environment_cues: list[str] = field(default_factory=list)
    lighting_cues: list[str] = field(default_factory=list)
    extracted_environment: Optional[str] = None
    is_outdoor_intent: bool = False
    motion_cadence: str = "still"  # still, high_speed, motion_blur, slow_flow
    depth_scale: str = "medium"  # extreme_macro, tight_headshot, medium_three_quarter, full_length, wide_environmental, panoramic, aerial
    mood_tags: list[str] = field(default_factory=list)
    is_monochrome_intent: bool = False
    is_cinematic_intent: bool = False
    is_macro_intent: bool = False
    is_action_intent: bool = False
    is_aerial_intent: bool = False
    is_product_intent: bool = False


@dataclass
class QualityGateResult:
    """Telemetric verification certification for Anti-Drift & Anti-Hallucination."""
    passed: bool = True
    anti_drift_score: float = 100.0  # Percentage of core user entities preserved
    preserved_entities: list[str] = field(default_factory=list)
    missing_entities: list[str] = field(default_factory=list)
    zero_artist_verified: bool = True
    detected_artists: list[str] = field(default_factory=list)
    physical_optics_verified: bool = True
    negative_shield_safe: bool = True
    overall_score: int = 100
    summary: str = "✓ Anti-Drift: 100% Intent Preserved | ✓ Anti-Hallucination: Zero Artists, Valid Physical Optics"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RigRecommendation:
    """A fully calibrated, ranked optical package recommendation."""
    rank: int  # 1, 2, 3
    tier_name: str  # e.g. "1st Best (Primary Optical Master)"
    title: str  # e.g. "Phase One XF IQ4 150MP // Schneider 110mm LS f/2.8"
    camera_name: str
    profile_id: str
    lens: str
    aperture: str
    depth_of_field: str
    lighting: str
    lighting_key: str  # maps to web select: strobe_para, window_daylight, beauty_dish, rembrandt_key, etc.
    aspect_ratio: str  # "4:5", "16:9", "1:1", "2.7:1", "3:2"
    framing: str
    camera_angle: str
    film_stock: str  # "digital_raw", "portra_400", "tri_x_400", etc.
    skin_lighting: Optional[str] = None
    clean_scene: str = ""
    extracted_environment: str = ""
    enhanced_scene: str = ""
    rationale: str = ""
    quality_gate: Optional[QualityGateResult] = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if self.quality_gate:
            d["quality_gate"] = self.quality_gate.to_dict()
        return d


# ==============================================================================
# 2. ZERO-ARTIST & PROHIBITED TOKEN CATALOG (ANTI-HALLUCINATION DEFENSE)
# ==============================================================================

# Comprehensive database of famous photographers, painters, digital artists, and directors
# whose inclusion constitutes synthetic artist-name hallucination.
PROHIBITED_ARTIST_NAMES: list[str] = [
    # Famous Photographers
    "ansel adams", "annie leibovitz", "peter lindbergh", "helmut newton", "richard avedon",
    "steve mccurry", "henri cartier-bresson", "cartier-bresson", "robert capa", "dorothea lange",
    "sebastiao salgado", "salgado", "gordon parks", "irving penn", "cindy sherman",
    "diane arbus", "william eggleston", "eggleston", "saul leiter", "nan goldin",
    "martin parr", "daido moriyama", "nobuyoshi araki", "vivian maier", "bruce gilden",
    "mario testino", "david lachapelle", "ellen von unwerth", "steven meisel", "mert and marcus",
    "tim walker", "nick knight", "paolo roversi", "guy bourdin", "walker evans",
    "edward weston", "man ray", "lee miller", "robert frank", "fan ho",
    # Illustrators / Digital Concept Artists
    "artgerm", "greg rutkowski", "alphonse mucha", "mucha", "james jean",
    "wlop", "ross tran", "ilya kuvshinov", "makoto shinkai", "hayao miyazaki",
    "frank frazetta", "boris vallejo", "h.r. giger", "hr giger", "simon stalenhag",
    "craig mullins", "loish", "moebius", "jean giraud", "syd mead",
    # Film Directors (style hijacking)
    "wes anderson", "christopher nolan", "quentin tarantino", "stanley kubrick",
    "david fincher", "denis villeneuve", "ridley scott", "terrence malick",
    "wong kar-wai", "wong kar wai", "guillermo del toro", "tim burton"
]

# Prohibited render defects that should never appear in generated prompts
PROHIBITED_DEFECT_TOKENS: list[str] = [
    "bad face", "ugly face", "deformed face", "disfigured face", "bad eyes",
    "mutated face", "poorly drawn face", "extra limbs", "fused fingers",
    "missing fingers", "mutated hands", "malformed limbs", "ugly", "deformed"
]

# Prohibited negative tokens that must never be injected into negative shields for Midjourney / Firefly
TOXIC_NEGATIVE_SHIELD_TOKENS: list[str] = [
    "forehead", "neck", "cheek", "face", "skin texture", "skin pores", "proportions", "anatomy"
]


# ==============================================================================
# 3. DOMAIN TAXONOMY & HARDWARE MAPPINGS
# ==============================================================================

PROFILE_DISPLAY_NAMES: dict[str, str] = {
    "phase_one_iq4": "Phase One XF IQ4 150MP",
    "hasselblad_x2d_ii_100c": "Hasselblad X2D II 100c",
    "fujifilm_gfx100ii": "Fujifilm GFX 100 II",
    "fujifilm_gfx100rf": "Fujifilm GFX100RF",
    "hasselblad_h6d": "Hasselblad H6D-100c",
    "hasselblad_500cm": "Hasselblad 500C/M",
    "pentax_67ii": "Pentax 67 II",
    "mamiya_rz67": "Mamiya RZ67",
    "contax_645": "Contax 645",
    "hasselblad_xpan": "Hasselblad XPan",
    "deardorff_8x10": "Deardorff 8x10 Large Format",
    "antique_view_8x10": "8x10 Antique View Camera",
    "linhof_technika_4x5": "Linhof Master Technika 4x5",
    "polaroid_20x24": "Polaroid 20x24 Large Format",
    "sony_a1_ii": "Sony a1 II",
    "sony_a7r_vi": "Sony Alpha 7R VI 66.8MP (ILCE-7RM6)",
    "sony_a7rv": "Sony Alpha 7R V",
    "canon_eos_r1": "Canon EOS R1",
    "canon_eos_r5_ii": "Canon EOS R5 Mark II",
    "canon_eos_r6_iii": "Canon EOS R6 Mark III",
    "nikon_z9": "Nikon Z 9",
    "nikon_z5_ii": "Nikon Z 5 II",
    "leica_m11": "Leica M11 60MP",
    "leica_ma_hammertone": "Leica M-A Hammertone",
    "leica_m11p_hammertone": "Leica M11-P Hammertone 60MP",
    "leica_m6_analog": "Leica M6 Classic 35mm",
    "leica_q3_43_monochrom": "Leica Q3 43 Monochrom (APO 43mm f/2)",
    "leica_q3_monochrom": "Leica Q3 Monochrom",
    "leica_sl2": "Leica SL2",
    "leica_sl3_p": "Leica SL3-P 45MP",
    "panasonic_lumix_s1rii": "Panasonic LUMIX S1R II",
    "nikon_fm2": "Nikon FM2",
    "contax_t2": "Contax T2",
    "ricoh_gr_iv": "Ricoh GR IV",
    "dji_mavic_4_pro": "DJI Mavic 4 Pro",
    "arri_alexa_35": "ARRI Alexa 35",
    "arri_alexa_265": "ARRI ALEXA 265",
    "sony_fx_series": "Sony VENICE 2",
    "sony_fx5": "Sony FX5 (ILME-FX5)",
    "sony_fx3": "Sony FX3 (ILME-FX3)",
    "sony_fx6": "Sony FX6 (ILME-FX6)",
    "sony_fx9": "Sony FX9 6K (PXW-FX9)",
    "sony_burano": "Sony BURANO 8.6K CineAlta",
    "sony_venice": "Sony VENICE 6K CineAlta",
    "imax_msm_9802": "IMAX MSM 9802 15-Perf 65mm",
    "canon_powershot_g7x_iii": "Canon PowerShot G7 X Mark III",
    "fujifilm_x_e5": "Fujifilm X-E5 40.2MP",
    "nikon_z50_ii": "Nikon Z50 II 20.9MP",
    "om_system_om5_ii": "OM System OM-5 Mark II",
    "om_system_om3": "OM System OM-3 (Creative Dial)",
    "panasonic_lumix_g97": "Panasonic Lumix G97 Hybrid",
    "sony_a7c_ii": "Sony Alpha 7C II 33MP",
    "nikon_d850": "Nikon D850 45.7MP FX DSLR",
    "nikon_d500": "Nikon D500 20.9MP DX DSLR",
    "nikon_d780": "Nikon D780 24.5MP FX DSLR",
    "nikon_d3500": "Nikon D3500 24.2MP DX DSLR",
    "canon_eos_5d_iv": "Canon EOS 5D Mark IV 30.4MP DSLR",
    "canon_eos_5d_iii": "Canon EOS 5D Mark III 22.3MP DSLR",
    "canon_eos_90d": "Canon EOS 90D 32.5MP DSLR",
    "canon_eos_850d": "Canon EOS 850D (Rebel T8i) DSLR",
    "canon_eos_250d": "Canon EOS 250D (Rebel SL3) DSLR",
    "pentax_k1_ii": "Pentax K-1 Mark II 36.4MP DSLR",
    "sony_a6700": "Sony Alpha 6700 26.0MP APS-C (ILCE-6700)",
    "sony_fx30": "Sony FX30 Super 35 Cinema (ILME-FX30)",
    "sony_a9_iii": "Sony Alpha 9 III Global Shutter (ILCE-9M3)",
    "sony_a7_v": "Sony Alpha 7 V 33.0MP (ILCE-7M5)",
    "sony_a7cr": "Sony Alpha 7CR 61.0MP (ILCE-7CR)",
    "canon_eos_r7": "Canon EOS R7 32.5MP APS-C Mirrorless",
    "canon_eos_r3": "Canon EOS R3 24.1MP Stacked Flagship",
    "canon_eos_r5_c": "Canon EOS R5 C 45MP & 8K Cinema RF",
    "canon_eos_c80": "Canon EOS C80 Full-Frame RF Cinema",
    "nikon_z8": "Nikon Z 8 45.7MP Stacked Flagship",
    "nikon_z6_iii": "Nikon Z 6 III 24.5MP Partially Stacked",
    "nikon_zf": "Nikon Z f 24.5MP Heritage Mirrorless",
}

# Default sweet spots for profiles
DEFAULT_HARDWARE_SPECS: dict[str, dict[str, Any]] = {
    "phase_one_iq4": {
        "lens": "Schneider Kreuznach 110mm LS f/2.8 Blue Ring",
        "aperture": "f/8.0",
        "dof": "Deep focus sweet spot with extraordinary micro-contrast from eyelashes to fine surface micro-textures, crisp edge acuity and zero digital oversharpening",
        "aspect_ratio": "4:5",
        "film_stock": "digital_raw",
        "lighting_key": "strobe_para",
        "lighting": "Studio Strobe: 35-45° Directional Key with Black Foam-Core Negative Fill (1/1600s leaf sync)",
        "framing": "three-quarter editorial body portrait",
        "angle": "eye-level straight-on",
        "medium_type": "medium_format_digital",
    },
    "hasselblad_x2d_ii_100c": {
        "lens": "Hasselblad XCD 90mm f/2.5 V",
        "aperture": "f/4.0",
        "dof": "Medium-format optical separation with HNCS 16-bit color graduation and smooth organic background falloff",
        "aspect_ratio": "4:5",
        "film_stock": "digital_raw",
        "lighting_key": "window_daylight",
        "lighting": "Directional Daylight with Soft Diffusion, Organic Natural Falloff",
        "framing": "medium editorial portrait",
        "angle": "eye-level intimate",
        "medium_type": "medium_format_digital",
    },
    "fujifilm_gfx100ii": {
        "lens": "Fujinon GF 110mm f/2 R LM WR",
        "aperture": "f/2.8",
        "dof": "Shallow depth of field with razor-sharp iris plane and creamy background dissolution",
        "aspect_ratio": "4:5",
        "film_stock": "digital_raw",
        "lighting_key": "strobe_para",
        "lighting": "Studio Strobe: 35-45° Directional Key with Black Flag Negative Fill",
        "framing": "tight head and shoulders portrait",
        "angle": "eye-level direct",
        "medium_type": "medium_format_digital",
    },
    "fujifilm_gfx100rf": {
        "lens": "Fixed Fujinon 35mm f/4",
        "aperture": "f/5.6",
        "dof": "Deep architectural and street documentary focus with 102MP medium format micro-relief",
        "aspect_ratio": "4:5",
        "film_stock": "classic_chrome",
        "lighting_key": "window_daylight",
        "lighting": "Directional Daylight with Soft Diffusion, Organic Natural Falloff",
        "framing": "medium environmental documentary portrait",
        "angle": "eye-level candid",
        "medium_type": "medium_format_rangefinder",
    },
    "hasselblad_500cm": {
        "lens": "Carl Zeiss Planar T* 80mm f/2.8 CF",
        "aperture": "f/2.8",
        "dof": "Distinct 6x6 medium-format shallow depth of field with legendary Zeiss circular bokeh and soft highlight roll-off",
        "aspect_ratio": "1:1",
        "film_stock": "portra_400",
        "lighting_key": "window_daylight",
        "lighting": "Natural Window Daylight with Soft Muslin Diffusion and Organic Shadow Falloff",
        "framing": "square format medium portrait",
        "angle": "waist-level finder perspective (slightly low angle)",
        "medium_type": "medium_format_analog",
    },
    "pentax_67ii": {
        "lens": "SMC Pentax 67 105mm f/2.4",
        "aperture": "f/2.4",
        "dof": "The Legendary Bokeh King optical signature: paper-thin depth of field with dreamy, painterly three-dimensional background melt",
        "aspect_ratio": "4:5",
        "film_stock": "portra_400",
        "lighting_key": "golden_hour",
        "lighting": "Low-Angle Golden Hour Sunlight with Warm Unbleached Muslin Bounce",
        "framing": "medium environmental portrait",
        "angle": "eye-level gentle",
        "medium_type": "medium_format_analog",
    },
    "mamiya_rz67": {
        "lens": "Mamiya Sekor Z 140mm f/4.5 Macro",
        "aperture": "f/5.6",
        "dof": "Tactile 6x7 character depth with crisp tactile pores and soft studio falloff",
        "aspect_ratio": "4:5",
        "film_stock": "portra_400",
        "lighting_key": "strobe_para",
        "lighting": "Twin Kino Flo Flooded Softbanks with Subtle Negative Fill",
        "framing": "tight character close-up portrait",
        "angle": "eye-level authoritative",
        "medium_type": "medium_format_analog",
    },
    "contax_645": {
        "lens": "Carl Zeiss Planar T* 80mm f/2",
        "aperture": "f/2.0",
        "dof": "Luminous fine-art bridal depth of field, creamy pastel bokeh, and overexposed highlight brilliance",
        "aspect_ratio": "4:5",
        "film_stock": "portra_160",
        "lighting_key": "window_daylight",
        "lighting": "High-Key Soft Window Ambient with Airy Muslin Reflection",
        "framing": "three-quarter editorial portrait",
        "angle": "eye-level elegant",
        "medium_type": "medium_format_analog",
    },
    "hasselblad_xpan": {
        "lens": "Hasselblad 45mm f/4 for XPan",
        "aperture": "f/5.6",
        "dof": "Panoramic 2.7:1 cinematic aspect ratio with expansive peripheral context and uncompressed horizon sharpness",
        "aspect_ratio": "16:9",  # Or mapped to 21:9 / 2.7:1
        "film_stock": "cinestill_800t",
        "lighting_key": "tungsten_candle",
        "lighting": "Atmospheric Night Street Tungsten and Ambient Urban Glow",
        "framing": "panoramic environmental narrative composition",
        "angle": "cinematic eye-level",
        "medium_type": "specialty_panoramic",
    },
    "deardorff_8x10": {
        "lens": "Schneider Kreuznach Symmar-S 360mm f/6.8",
        "aperture": "f/11",
        "dof": "Monumental 8x10 large format bellows depth of field with breathtaking tonal continuity and contact-sheet fidelity",
        "aspect_ratio": "4:5",
        "film_stock": "tri_x_400",
        "lighting_key": "window_daylight",
        "lighting": "North-Facing Studio Skylight with Immense Tonal Gradation",
        "framing": "formal large-format studio portrait",
        "angle": "eye-level stately",
        "medium_type": "large_format_analog",
    },
    "antique_view_8x10": {
        "lens": "Uncoated Brass Petzval Lens ~300mm f/3.8",
        "aperture": "f/4.0",
        "dof": "Swirling Petzval vortex bokeh, heavy vignetting, and authentic wet-plate collodion silver edge aberrations",
        "aspect_ratio": "4:5",
        "film_stock": "tri_x_400",
        "lighting_key": "window_daylight",
        "lighting": "Raking Daylight with Antique Wet-Plate Exposure Physics",
        "framing": "intense period tintype portrait",
        "angle": "eye-level historical",
        "medium_type": "large_format_antique",
    },
    "linhof_technika_4x5": {
        "lens": "Schneider Kreuznach Apo-Symmar 150mm f/5.6 L",
        "aperture": "f/16",
        "dof": "Infinite rectilinear sharpness via front standard rise and tilt; zero keystone converging verticals",
        "aspect_ratio": "4:5",
        "film_stock": "provia_100f",
        "lighting_key": "architectural_skylight",
        "lighting": "Diffused Architectural Clerestory Daylight with Clean Tonal Roll-off",
        "framing": "full-length architectural perspective",
        "angle": "straight-on zero-tilt perspective",
        "medium_type": "large_format_technical",
    },
    "polaroid_20x24": {
        "lens": "Schneider 600mm f/11 for Polaroid 20x24",
        "aperture": "f/11",
        "dof": "Life-size 1:1 contact scale with paper-thin depth at 600mm focal length, monumental presence and dye transfer edges",
        "aspect_ratio": "4:5",
        "film_stock": "portra_400",
        "lighting_key": "strobe_para",
        "lighting": "Massive 20x24 Studio Strobe Bank with Pure Frontal Wrap",
        "framing": "life-size monumental close-up portrait",
        "angle": "eye-level immersive",
        "medium_type": "large_format_instant",
    },
    "sony_a1_ii": {
        "lens": "Sony FE 85mm F1.4 GM II (SEL85F14GM2)",
        "aperture": "f/1.8",
        "dof": "Ultra-sharp focal plane with 1/400s flash sync freezing micro-expressions and velvety circular G-Master bokeh",
        "aspect_ratio": "4:5",
        "film_stock": "digital_raw",
        "lighting_key": "strobe_para",
        "lighting": "1/400s High-Speed Sync Studio Strobe with 20° Honeycomb Grid",
        "framing": "three-quarter dynamic portrait",
        "angle": "eye-level dynamic",
        "medium_type": "35mm_flagship_digital",
    },
    "sony_a7r_vi": {
        "lens": "Sony FE 85mm F1.4 GM II (SEL85F14GM2)",
        "aperture": "f/2.0",
        "dof": "Unprecedented 66.8MP (9984x6656) OLPF-less stacked Exmor RS micro-acutance with 16-stop dynamic range, 8.5-stop IBIS, BIONZ XR2 Real-time Recognition AF+ eye lock, and 11-blade G-Master II bokeh",
        "aspect_ratio": "4:5",
        "film_stock": "digital_raw",
        "lighting_key": "strobe_para",
        "lighting": "Precision Parabolic Key Strobe with 16-Stop Low-ISO Tonal Latitude and Black Flag Negative Fill",
        "framing": "three-quarter editorial portrait",
        "angle": "eye-level authoritative",
        "medium_type": "35mm_ultra_high_res_stacked",
    },
    "sony_a7rv": {
        "lens": "Sony FE 90mm f/2.8 Macro G OSS",
        "aperture": "f/8.0",
        "dof": "Microscopic 61MP resolution with 1:1 macro planar sharpness across intricate mechanical or botanical surfaces",
        "aspect_ratio": "4:5",
        "film_stock": "digital_raw",
        "lighting_key": "window_daylight",
        "lighting": "Diffused Precision Macro Workbench Daylight with Fill Bounce",
        "framing": "extreme macro detail",
        "angle": "straight-on perpendicular",
        "medium_type": "35mm_flagship_digital",
    },
    "canon_eos_r1": {
        "lens": "Canon RF 70-200mm F2.8L IS USM Z",
        "aperture": "f/2.8",
        "dof": "Instantaneous cross-type autofocus lock with telephoto subject isolation and frozen athletic motion",
        "aspect_ratio": "16:9",
        "film_stock": "digital_raw",
        "lighting_key": "strobe_para",
        "lighting": "High-Intensity Arena Key Strobe with Razor Edge Rim Separation",
        "framing": "dynamic full-action frame",
        "angle": "low-angle dramatic",
        "medium_type": "35mm_flagship_digital",
    },
    "canon_eos_r5_ii": {
        "lens": "Canon RF 85mm F1.2L USM",
        "aperture": "f/1.4",
        "dof": "Sublime Vogue-grade background melt with tack-sharp focus on near eye iris and micro-dermal texture",
        "aspect_ratio": "4:5",
        "film_stock": "digital_raw",
        "lighting_key": "beauty_dish",
        "lighting": "High-Fashion Beauty Dish with 20° Honeycomb Grid & Diffuser Sock",
        "framing": "tight head and shoulders portrait",
        "angle": "eye-level flattering",
        "medium_type": "35mm_flagship_digital",
    },
    "canon_eos_r6_iii": {
        "lens": "Canon RF 24-70mm F2.8L IS USM",
        "aperture": "f/4.0",
        "dof": "Versatile commercial standard depth with crisp edge-to-edge clarity and natural environment presence",
        "aspect_ratio": "4:5",
        "film_stock": "digital_raw",
        "lighting_key": "window_daylight",
        "lighting": "Natural Directional Window Daylight with Soft Muslin Bounce",
        "framing": "medium environmental editorial portrait",
        "angle": "eye-level natural",
        "medium_type": "35mm_flagship_digital",
    },
    "nikon_z9": {
        "lens": "NIKKOR Z 135mm f/1.8 S Plena",
        "aperture": "f/1.8",
        "dof": "Plena optical signature: absolute zero vignetting, perfectly circular edge-to-edge bokeh discs, and tack-sharp subject acutance",
        "aspect_ratio": "4:5",
        "film_stock": "digital_raw",
        "lighting_key": "beauty_dish",
        "lighting": "Sculptural Key Light with 4:1 Dramatic Contrast Ratio",
        "framing": "tight head and shoulders portrait",
        "angle": "eye-level direct",
        "medium_type": "35mm_flagship_digital",
    },
    "nikon_z5_ii": {
        "lens": "NIKKOR Z 50mm f/1.8 S",
        "aperture": "f/2.8",
        "dof": "True-to-life human eye perspective with benchmark optical acutance and natural dimensional depth",
        "aspect_ratio": "4:5",
        "film_stock": "digital_raw",
        "lighting_key": "window_daylight",
        "lighting": "Available Natural Daylight with Soft Room Diffusion",
        "framing": "medium documentary portrait",
        "angle": "eye-level honest",
        "medium_type": "35mm_flagship_digital",
    },
    "leica_m11": {
        "lens": "Leica APO-Summicron-M 50mm f/2 ASPH",
        "aperture": "f/2.0",
        "dof": "Benchmark Leica micro-contrast ('3D pop') with tack-sharp subject transition and authentic unposed photojournalistic depth",
        "aspect_ratio": "3:2",
        "film_stock": "digital_raw",
        "lighting_key": "window_daylight",
        "lighting": "Natural Available Ambient Light with Deep Natural Shadow Gradients",
        "framing": "intimate reportage medium portrait",
        "angle": "eye-level photojournalist",
        "medium_type": "35mm_rangefinder_digital",
    },
    "leica_ma_hammertone": {
        "lens": "Leica Summilux-M 50mm f/1.4 ASPH Silver Anodized Chrome Edition",
        "aperture": "f/2.8",
        "dof": "Pure mechanical 35mm rangefinder silver halide film depth with tactile micro-contrast and Ernst Leitz Wetzlar optical glow",
        "aspect_ratio": "3:2",
        "film_stock": "portra_400",
        "lighting_key": "window_daylight",
        "lighting": "Available Ambient Daylight with Authentic Mechanical 35mm Film Falloff",
        "framing": "intimate rangefinder artisan portrait",
        "angle": "eye-level optical rangefinder",
        "medium_type": "35mm_rangefinder_analog",
    },
    "leica_m11p_hammertone": {
        "lens": "Leica APO-Summicron-M 50mm f/2 ASPH",
        "aperture": "f/2.8",
        "dof": "60MP Triple Resolution RAW (60MP/36MP/18MP) zero-AA rangefinder acuity with coincident-image manual focus precision",
        "aspect_ratio": "3:2",
        "film_stock": "digital_raw",
        "lighting_key": "architectural_skylight",
        "lighting": "Apochromatic Natural Daylight with Clean Shadow Gradation and Minimalist -P Fidelity",
        "framing": "three-quarter rangefinder editorial portrait",
        "angle": "eye-level optical rangefinder",
        "medium_type": "35mm_rangefinder_digital",
    },
    "leica_m6_analog": {
        "lens": "Leica Summicron-M 50mm f/2 Dual-Range",
        "aperture": "f/2.0",
        "dof": "Classic 35mm rangefinder depth of field with organic silver grain and gentle highlight halation",
        "aspect_ratio": "3:2",
        "film_stock": "tri_x_400",
        "lighting_key": "window_daylight",
        "lighting": "Available Street Ambient Light with High Contrast Falloff",
        "framing": "candid street documentary frame",
        "angle": "eye-level spontaneous",
        "medium_type": "35mm_rangefinder_analog",
    },
    "leica_q3_43_monochrom": {
        "lens": "Leica APO-Summicron 43mm f/2 ASPH",
        "aperture": "f/2.0",
        "dof": "60.3MP filterless pure-luminance sensor (+1 stop sensitivity, high-ISO SNR) with apochromatic 43mm diagonal perspective and zero highlight halos",
        "aspect_ratio": "3:2",
        "film_stock": "tri_x_400",
        "lighting_key": "window_daylight",
        "lighting": "Low-Light Available Window Illumination with Silky Silver-Halide Highlight Roll-off",
        "framing": "43mm-diagonal natural monochrome portrait",
        "angle": "eye-level candid normal perspective",
        "medium_type": "35mm_monochrome_apo_compact",
    },
    "leica_q3_monochrom": {
        "lens": "Leica Summilux 28mm f/1.7 ASPH",
        "aperture": "f/2.0",
        "dof": "Pure luminance sensor depth with obsidian blacks, luminous whites, and zero chromatic aberration",
        "aspect_ratio": "3:2",
        "film_stock": "tri_x_400",
        "lighting_key": "rembrandt_key",
        "lighting": "High-Contrast Chiaroscuro Single-Source Key with Deep Shadow Roll-off",
        "framing": "environmental street portrait",
        "angle": "eye-level immersive",
        "medium_type": "35mm_monochrome_compact",
    },
    "leica_sl3_p": {
        "lens": "Leica APO-Summicron-SL 50mm f/2 ASPH",
        "aperture": "f/2.0",
        "dof": "Apochromatic optical perfection with zero color fringing and immaculate skin micro-acutance",
        "aspect_ratio": "4:5",
        "film_stock": "digital_raw",
        "lighting_key": "window_daylight",
        "lighting": "Soft Diffused Daylight with Clean Subsurface Dermal Modeling",
        "framing": "three-quarter editorial portrait",
        "angle": "eye-level refined",
        "medium_type": "35mm_flagship_digital",
    },
    "leica_sl2": {
        "lens": "Leica Summilux-SL 50mm f/1.4 ASPH",
        "aperture": "f/2.8",
        "dof": "47.3MP full-frame Leica L-mount micro-contrast with organic motion separation",
        "aspect_ratio": "3:2",
        "film_stock": "digital_raw",
        "lighting_key": "window_daylight",
        "lighting": "Natural Available Daylight with Restrained Leica Tonal Gradation",
        "framing": "environmental full-frame portrait",
        "angle": "eye-level documentary",
        "medium_type": "35mm_flagship_digital",
    },
    "hasselblad_h6d": {
        "lens": "Hasselblad HC 100mm f/2.2",
        "aperture": "f/4.0",
        "dof": "100MP 53.4x40.0mm medium-format studio separation with 16-bit HNCS skin depth",
        "aspect_ratio": "4:3",
        "film_stock": "digital_raw",
        "lighting_key": "strobe_para",
        "lighting": "Soft Commercial Key with Controlled Medium-Format Shadow Fill",
        "framing": "three-quarter couture studio portrait",
        "angle": "eye-level commercial authority",
        "medium_type": "medium_format_digital",
    },
    "panasonic_lumix_s1rii": {
        "lens": "Lumix S 100mm f/2.8 Macro",
        "aperture": "f/11",
        "dof": "Microscopic botanical/scientific focus-stacked depth of field with razor sharpness on cellular micro-structures",
        "aspect_ratio": "4:5",
        "film_stock": "digital_raw",
        "lighting_key": "window_daylight",
        "lighting": "Cross-Polarized Scientific Lighting with Zero Hotspot Glare",
        "framing": "1:1 macro scientific specimen frame",
        "angle": "perpendicular micro-inspection",
        "medium_type": "35mm_macro_scientific",
    },
    "nikon_fm2": {
        "lens": "AI-S Nikkor 105mm f/2.5",
        "aperture": "f/2.5",
        "dof": "Legendary National Geographic portrait depth: creamy background falloff with sharp, expressive eyes and punchy Kodachrome tones",
        "aspect_ratio": "3:2",
        "film_stock": "provia_100f",
        "lighting_key": "window_daylight",
        "lighting": "Available Open-Shade Daylight with Warm Ambient Bounce",
        "framing": "head and shoulders reportage portrait",
        "angle": "eye-level authentic",
        "medium_type": "35mm_slr_analog",
    },
    "contax_t2": {
        "lens": "Carl Zeiss Sonnar T* 38mm f/2.8",
        "aperture": "f/2.8",
        "dof": "Direct on-camera xenon flash with rapid inverse-square falloff, dark backdrop, and 90s celebrity snapshot intimacy",
        "aspect_ratio": "3:2",
        "film_stock": "portra_400",
        "lighting_key": "hard_flash",
        "lighting": "Direct Hard On-Camera Strobe with High-Contrast Falloff (90s Editorial)",
        "framing": "candid snapshot portrait",
        "angle": "eye-level close snapshot",
        "medium_type": "compact_point_and_shoot",
    },
    "ricoh_gr_iv": {
        "lens": "GR Lens 18.3mm f/2.8",
        "aperture": "f/5.6",
        "dof": "Deep snapshot street focus from 1 meter to infinity, rapid snap capture, and gritty urban textures",
        "aspect_ratio": "3:2",
        "film_stock": "classic_chrome",
        "lighting_key": "window_daylight",
        "lighting": "Harsh Midday Urban Sunlight with Crisp Geometric Shadows",
        "framing": "wide dynamic street documentary",
        "angle": "hip-level candid street angle",
        "medium_type": "compact_point_and_shoot",
    },
    "dji_mavic_4_pro": {
        "lens": "Hasselblad 28mm-equivalent f/2.8 Aerial Optics",
        "aperture": "f/5.6",
        "dof": "Infinite aerial depth of field from 400ft altitude with immaculate geometric planar ground resolution",
        "aspect_ratio": "16:9",
        "film_stock": "digital_raw",
        "lighting_key": "golden_hour",
        "lighting": "Low-Angle Sunset Sun Casting Long Raking Shadows Across Landscape",
        "framing": "nadir top-down aerial landscape",
        "angle": "top-down 90-degree nadir",
        "medium_type": "aerial_drone",
    },
    "arri_alexa_35": {
        "lens": "Atlas Orion 65mm T2.0 2x Anamorphic Prime",
        "aperture": "T2.0",
        "dof": "Hollywood feature film 2.0x anamorphic squeeze with horizontal cyan streak flares and tall vertical oval bokeh",
        "aspect_ratio": "16:9",
        "film_stock": "arri_logc4",
        "lighting_key": "tungsten_candle",
        "lighting": "Cinematic Key with Hazy Atmospheric Backlight and Organic Fill",
        "framing": "wide anamorphic cinematic frame",
        "angle": "cinematic shoulder-height",
        "medium_type": "cinema_digital",
    },
    "arri_alexa_265": {
        "lens": "ARRI Rental Prime 65 S 50mm T1.8",
        "aperture": "T2.0",
        "dof": "Monumental 65mm large-format digital cinema vista with majestic falloff and sublime dynamic range",
        "aspect_ratio": "16:9",
        "film_stock": "arri_logc4",
        "lighting_key": "rembrandt_key",
        "lighting": "Directional Soft Cinema Key with Subdued Low-Key Fill",
        "framing": "cinematic medium wide shot",
        "angle": "cinematic eye-level",
        "medium_type": "cinema_digital",
    },
    "sony_fx_series": {
        "lens": "Sony FE 50mm f/1.2 GM",
        "aperture": "f/2.8",
        "dof": "Sony VENICE S-Cinetone aesthetic with soft rolloff, 180-degree motion shutter, and deep shadows",
        "aspect_ratio": "16:9",
        "film_stock": "arri_logc4",
        "lighting_key": "tungsten_candle",
        "lighting": "Practical Neon and Tungsten Night Illumination with S-Cinetone Color Science",
        "framing": "cinematic medium close-up",
        "angle": "cinematic eye-level",
        "medium_type": "cinema_digital",
    },
    "sony_fx5": {
        "lens": "Sony FE 50mm F1.2 GM (SEL50F12GM)",
        "aperture": "f/2.8",
        "dof": "Netflix-approved 5K 3:2 Open Gate stacked Exmor RS capture with Triple Base ISO and 16-bit X-OCN latitude",
        "aspect_ratio": "3:2",
        "film_stock": "digital_raw",
        "lighting_key": "tungsten_candle",
        "lighting": "Practical Tungsten and Blue-Hour Cinema Key across Triple Base ISO",
        "framing": "cinematic medium close-up",
        "angle": "cinematic eye-level",
        "medium_type": "cinema_digital",
    },
    "sony_fx3": {
        "lens": "Sony FE 35mm F1.4 GM (SEL35F14GM)",
        "aperture": "f/2.0",
        "dof": "Compact full-frame Exmor R Dual Base ISO 12800 low-light cinema depth with natural S-Cinetone skin",
        "aspect_ratio": "16:9",
        "film_stock": "digital_raw",
        "lighting_key": "tungsten_candle",
        "lighting": "Available Practical Night Illumination at Dual Base ISO 12800",
        "framing": "handheld medium documentary frame",
        "angle": "cinematic eye-level",
        "medium_type": "cinema_digital",
    },
    "sony_fx6": {
        "lens": "Sony FE 24-70mm F2.8 GM II (SEL2470GM2)",
        "aperture": "f/2.8",
        "dof": "Documentary full-frame depth controlled in bright sun via Electronic Variable ND and S-Cinetone color",
        "aspect_ratio": "16:9",
        "film_stock": "digital_raw",
        "lighting_key": "golden_hour",
        "lighting": "Electronic Variable ND Balanced Daylight with Soft Unbleached Bounce",
        "framing": "documentary medium portrait",
        "angle": "cinematic shoulder-height",
        "medium_type": "cinema_digital",
    },
    "sony_fx9": {
        "lens": "Sony FE PZ 28-135mm F4 G OSS (SELP28135G)",
        "aperture": "f/4.0",
        "dof": "6K oversampled moire-free full-frame readout with Dual Base ISO 800/4000 and broadcast-cinema tonal rolloff",
        "aspect_ratio": "16:9",
        "film_stock": "digital_raw",
        "lighting_key": "rembrandt_key",
        "lighting": "Controlled Broadcast-Cinema Key and Practical Interior Fill",
        "framing": "shoulder-mounted documentary medium portrait",
        "angle": "cinematic eye-level",
        "medium_type": "cinema_digital",
    },
    "sony_burano": {
        "lens": "Cooke S7/i Full Frame Plus 50mm T2.0 Cine Prime",
        "aperture": "T2.0",
        "dof": "8.6K CineAlta 16-stop X-OCN latitude with PL-mount optical stabilization and organic highlight graduation",
        "aspect_ratio": "21:9",
        "film_stock": "arri_logc4",
        "lighting_key": "window_daylight",
        "lighting": "Sculpted Feature Production Clerestory Key with Negative Fill",
        "framing": "widescreen theatrical character close-up",
        "angle": "cinematic eye-level",
        "medium_type": "cinema_digital",
    },
    "sony_venice": {
        "lens": "Cooke Anamorphic/i Full Frame Plus 50mm T2.3",
        "aperture": "T2.3",
        "dof": "36x24mm 6K Open Gate CineAlta Dual Base ISO 500/2500 separation with mechanical ND optical purity",
        "aspect_ratio": "21:9",
        "film_stock": "digital_raw",
        "lighting_key": "tungsten_candle",
        "lighting": "Chiaroscuro Feature Film Key with Practical Tungsten Streetlamps",
        "framing": "widescreen theatrical medium shot",
        "angle": "cinematic eye-level",
        "medium_type": "cinema_digital",
    },
    "imax_msm_9802": {
        "lens": "IMAX 65mm Large-Format Prime Lens",
        "aperture": "f/4.0",
        "dof": "Monumental 15-perf 65mm motion picture depth, expansive IMAX scale, and fine motion picture silver grain",
        "aspect_ratio": "16:9",
        "film_stock": "tri_x_400",
        "lighting_key": "window_daylight",
        "lighting": "Epic Natural Available Light with Colossal Dynamic Range",
        "framing": "monumental IMAX scale close-up",
        "angle": "eye-level monumental",
        "medium_type": "cinema_large_format",
    },
    "canon_powershot_g7x_iii": {
        "lens": "Integrated 8.8-36.8mm f/1.8-2.8 IS Lens @ 24mm equiv",
        "aperture": "f/4.0",
        "dof": "Deep environmental 1-inch sensor focus with rapid flash falloff, intimate snapshot perspective, and natural background storytelling",
        "aspect_ratio": "3:2",
        "film_stock": "digital_raw",
        "lighting_key": "hard_flash",
        "lighting": "Direct On-Camera Xenon Snapshot Flash with Crisp Inverse-Square Falloff",
        "framing": "spontaneous intimate snapshot medium portrait",
        "angle": "eye-level candid",
        "medium_type": "compact_point_and_shoot",
    },
    "fujifilm_x_e5": {
        "lens": "FUJINON XF 27mm f/2.8 R WR",
        "aperture": "f/5.6",
        "dof": "Tactile 40.2MP APS-C X-Trans micro-acutance without anti-aliasing filter, organic film grain, and balanced zone-focus depth",
        "aspect_ratio": "3:2",
        "film_stock": "classic_chrome",
        "lighting_key": "window_daylight",
        "lighting": "Available Directional Natural Street Light with Organic Shadow Nuances",
        "framing": "medium rangefinder street documentary",
        "angle": "eye-level rangefinder perspective",
        "medium_type": "aps_c_rangefinder",
    },
    "nikon_z50_ii": {
        "lens": "NIKKOR Z DX 24mm f/1.7",
        "aperture": "f/2.8",
        "dof": "Crisp EXPEED 7 optical acutance with smooth subject isolation at f/1.7-f/2.8 and neutral color fidelity",
        "aspect_ratio": "3:2",
        "film_stock": "digital_raw",
        "lighting_key": "window_daylight",
        "lighting": "Available Workshop Natural Daylight with Soft Room Diffusion",
        "framing": "three-quarter documentary artisan portrait",
        "angle": "eye-level honest documentary",
        "medium_type": "aps_c_mirrorless",
    },
    "om_system_om5_ii": {
        "lens": "M.Zuiko Digital ED 12-40mm f/2.8 PRO II",
        "aperture": "f/4.0",
        "dof": "Deep Micro Four Thirds wilderness depth keeping foreground botanical textures to mountain ridges in sharp focus with 7.5-stop Sync IS",
        "aspect_ratio": "4:3",
        "film_stock": "digital_raw",
        "lighting_key": "window_daylight",
        "lighting": "Atmospheric Misty Mountain Daylight with Natural Earthy Contrast",
        "framing": "environmental medium wilderness landscape",
        "angle": "eye-level rugged expedition",
        "medium_type": "mft_weatherproof",
    },
    "om_system_om3": {
        "lens": "M.Zuiko Digital ED 17mm f/1.8 II",
        "aperture": "f/2.8",
        "dof": "20.4MP Stacked BSI Live MOS TruePic X street acutance with Creative Dial Monochrome Profile Control and tactile film grain",
        "aspect_ratio": "4:3",
        "film_stock": "tri_x_400",
        "lighting_key": "window_daylight",
        "lighting": "Crisp Street Documentary Daylight & Contrast-Rich Overcast Urban Shadows",
        "framing": "34mm-equivalent street documentary portrait",
        "angle": "eye-level candid street perspective",
        "medium_type": "mft_heritage_monochrome",
    },
    "panasonic_lumix_g97": {
        "lens": "Leica DG Vario-Elmarit 12-60mm f/2.8-4.0 ASPH POWER O.I.S.",
        "aperture": "f/4.0",
        "dof": "Leica DG optical micro-contrast with V-Log L wide tonal latitude and balanced Micro Four Thirds storytelling depth",
        "aspect_ratio": "3:2",
        "film_stock": "digital_raw",
        "lighting_key": "window_daylight",
        "lighting": "Natural Documentary Ambient Daylight with Soft Directional Side-Fill",
        "framing": "three-quarter craft documentary portrait",
        "angle": "chest-level documentary angle",
        "medium_type": "mft_hybrid",
    },
    "sony_a7c_ii": {
        "lens": "Sony FE 40mm F2.5 G (SEL40F25G)",
        "aperture": "f/2.8",
        "dof": "Shallow 33MP full-frame planar subject isolation with cinematic S-Cinetone skin modeling and BIONZ XR AI eye tracking",
        "aspect_ratio": "3:2",
        "film_stock": "digital_raw",
        "lighting_key": "golden_hour",
        "lighting": "Low-Angle Golden Hour Urban Backlight with Subtle Rim Separation",
        "framing": "three-quarter street editorial portrait",
        "angle": "eye-level dynamic street perspective",
        "medium_type": "compact_full_frame",
    },
    "nikon_d850": {
        "lens": "AF-S NIKKOR 105mm f/1.4E ED",
        "aperture": "f/2.8",
        "dof": "Unfiltered 45.7MP OLPF-less FX BSI CMOS micro-acutance at Base ISO 64 (14.8 EV dynamic range) with D5-derived 153-point Multi-CAM 20K eye lock and 105mm f/1.4E 3D Hi-Fi bokeh",
        "aspect_ratio": "4:5",
        "film_stock": "digital_raw",
        "lighting_key": "window_daylight",
        "lighting": "Base ISO 64 High-Latitude Natural Directional Daylight with Deep 14.8-Stop Shadow Recovery and Smooth Highlight Roll-off",
        "framing": "three-quarter editorial portrait",
        "angle": "eye-level optical pentaprism perspective",
        "medium_type": "35mm_dslr_flagship",
    },
    "nikon_d500": {
        "lens": "AF-S NIKKOR 500mm f/5.6E PF ED VR",
        "aperture": "f/5.6",
        "dof": "750mm-equivalent DX super-telephoto compression with edge-to-edge 153-point Multi-CAM 20K 3D-tracking AF and 10 fps action freeze",
        "aspect_ratio": "3:2",
        "film_stock": "digital_raw",
        "lighting_key": "window_daylight",
        "lighting": "High-Speed 1/4000s Outdoor Action Daylight Freezing Airborne Detail and Feather Barbules",
        "framing": "tight super-telephoto action and wildlife frame",
        "angle": "eye-level telephoto tracking",
        "medium_type": "aps_c_dslr_action",
    },
    "nikon_d780": {
        "lens": "AF-S NIKKOR 24-120mm f/4G ED VR",
        "aperture": "f/4.0",
        "dof": "Clean 24.5MP FX BSI full-frame depth of field with EXPEED 6 color science and 273-point hybrid eye-detection precision",
        "aspect_ratio": "3:2",
        "film_stock": "digital_raw",
        "lighting_key": "window_daylight",
        "lighting": "Natural Available Ambient Daylight with Large-Pixel BSI Low-Light Latitude",
        "framing": "medium environmental documentary portrait",
        "angle": "eye-level honest documentary",
        "medium_type": "35mm_dslr_enthusiast",
    },
    "nikon_d3500": {
        "lens": "AF-S DX NIKKOR 35mm f/1.8G",
        "aperture": "f/2.8",
        "dof": "Crisp 24.2MP OLPF-less DX APS-C normal 52.5mm-equivalent perspective with natural optical background blur and honest Nikon color",
        "aspect_ratio": "3:2",
        "film_stock": "digital_raw",
        "lighting_key": "window_daylight",
        "lighting": "Natural Outdoor Daylight with Clean Unretouched Color Reproduction",
        "framing": "three-quarter everyday outdoor portrait",
        "angle": "eye-level natural perspective",
        "medium_type": "aps_c_dslr_entry",
    },
    "canon_eos_5d_iv": {
        "lens": "Canon EF 85mm f/1.4L IS USM",
        "aperture": "f/2.0",
        "dof": "30.4MP Full-Frame Dual Pixel RAW acuity with 61-point High-Density Reticular AF II and signature warm Canon L-series bokeh",
        "aspect_ratio": "4:5",
        "film_stock": "digital_raw",
        "lighting_key": "golden_hour",
        "lighting": "Warm Editorial Golden Hour Backlight with Luminous Canon Subsurface Skin Scattering",
        "framing": "three-quarter professional editorial portrait",
        "angle": "eye-level flattering editorial",
        "medium_type": "35mm_dslr_pro",
    },
    "canon_eos_5d_iii": {
        "lens": "Canon EF 50mm f/1.2L USM",
        "aperture": "f/1.8",
        "dof": "22.3MP Full-Frame large-pixel (6.25 µm) organic highlight roll-off with dreamy EF 50mm f/1.2L painterly background melt",
        "aspect_ratio": "3:2",
        "film_stock": "digital_raw",
        "lighting_key": "golden_hour",
        "lighting": "Warm Available Golden Hour and Open-Shade Light with Classic DIGIC 5+ Skin Warmth",
        "framing": "medium classic documentary portrait",
        "angle": "eye-level timeless editorial",
        "medium_type": "35mm_dslr_classic",
    },
    "canon_eos_90d": {
        "lens": "Canon EF-S 17-55mm f/2.8 IS USM",
        "aperture": "f/4.0",
        "dof": "Ultra-dense 32.5MP APS-C resolving power with 45-point all cross-type AF and 10 fps high-speed action clarity",
        "aspect_ratio": "3:2",
        "film_stock": "digital_raw",
        "lighting_key": "window_daylight",
        "lighting": "Crisp Outdoor Daylight with DIGIC 8 Highlight Tone Priority",
        "framing": "three-quarter enthusiast action & documentary frame",
        "angle": "eye-level dynamic",
        "medium_type": "aps_c_dslr_enthusiast",
    },
    "canon_eos_850d": {
        "lens": "Canon EF-S 18-135mm f/3.5-5.6 IS USM",
        "aperture": "f/5.6",
        "dof": "Balanced 24.1MP APS-C travel documentary depth of field keeping both subject and architectural surroundings crisp",
        "aspect_ratio": "3:2",
        "film_stock": "digital_raw",
        "lighting_key": "golden_hour",
        "lighting": "Sun-Drenched Travel Daylight with 220k-Pixel RGB+IR Balanced Exposure",
        "framing": "three-quarter travel documentary portrait",
        "angle": "eye-level walkaround perspective",
        "medium_type": "aps_c_dslr_travel",
    },
    "canon_eos_250d": {
        "lens": "Canon EF 50mm f/1.8 STM",
        "aperture": "f/2.2",
        "dof": "Flattering 80mm-equivalent portrait compression with smooth 7-blade circular STM bokeh and Dual Pixel Eye-AF lock",
        "aspect_ratio": "4:5",
        "film_stock": "digital_raw",
        "lighting_key": "window_daylight",
        "lighting": "Soft Open-Shade Natural Daylight with Flattering Warm Canon Skin Tones",
        "framing": "tight head-and-shoulders everyday portrait",
        "angle": "eye-level agile handheld",
        "medium_type": "aps_c_dslr_lightweight",
    },
    "pentax_k1_ii": {
        "lens": "HD PENTAX-D FA* 50mm F1.4 SDM AW",
        "aperture": "f/5.6",
        "dof": "36.4MP AA-filter-free Full-Frame acutance with Pixel Shift Resolution II per-pixel RGB color truth and 5-axis SR II stabilization",
        "aspect_ratio": "3:2",
        "film_stock": "digital_raw",
        "lighting_key": "window_daylight",
        "lighting": "Dramatic Wilderness & Mountain Daylight with Deep Pentax Emerald and Cobalt Color Fidelity",
        "framing": "three-quarter environmental landscape portrait",
        "angle": "eye-level rugged field perspective",
        "medium_type": "35mm_dslr_rugged",
    },
    "sony_a6700": {
        "lens": "Sigma 18-50mm f/2.8 DC DN | C",
        "aperture": "f/4.0",
        "dof": "26.0MP APS-C Exmor R BSI + AI Recognition AF precision with balanced 27-75mm equivalent depth",
        "aspect_ratio": "3:2",
        "film_stock": "digital_raw",
        "lighting_key": "window_daylight",
        "lighting": "Crisp Outdoor Daylight with Sony AI Subject Exposure & S-Cinetone Natural Skin Color",
        "framing": "three-quarter travel & street editorial portrait",
        "angle": "eye-level agile mirrorless",
        "medium_type": "aps_c_mirrorless_sony",
    },
    "sony_fx30": {
        "lens": "Sigma 18-50mm f/2.8 DC DN | C",
        "aperture": "f/2.8",
        "dof": "26.1MP Super 35 / APS-C 6K-oversampled cinematic depth with Dual Base ISO 800/2500 shadow purity",
        "aspect_ratio": "16:9",
        "film_stock": "arri_logc4",
        "lighting_key": "window_daylight",
        "lighting": "Moody Practical Dusk & Natural Daylight Calibrated for Super 35 Dual Base ISO 800/2500",
        "framing": "cinematic Super 35 medium frame",
        "angle": "eye-level handheld gimbal cinema",
        "medium_type": "aps_c_cinema",
    },
    "sony_a9_iii": {
        "lens": "Sony FE 50mm F1.2 GM",
        "aperture": "f/2.8",
        "dof": "Global Shutter zero-rolling-shutter clarity at 120 fps and 1/80,000s flash sync with razor AI Eye AF",
        "aspect_ratio": "3:2",
        "film_stock": "digital_raw",
        "lighting_key": "strobe_para",
        "lighting": "High-Speed 1/80,000s Global Shutter Flash Sync Overpowering Bright Midday Sun",
        "framing": "decisive high-speed action portrait",
        "angle": "dynamic sports & editorial eye-level",
        "medium_type": "full_frame_global_shutter",
    },
    "sony_a7_v": {
        "lens": "Sigma 28-70mm f/2.8 DG DN | C",
        "aperture": "f/4.0",
        "dof": "33.0MP OLPF-less Partially-Stacked Full-Frame micro-acutance with BIONZ XR2 skin color accuracy",
        "aspect_ratio": "3:2",
        "film_stock": "digital_raw",
        "lighting_key": "window_daylight",
        "lighting": "Balanced Available Daylight with 15-Stop Partially-Stacked Highlight Roll-Off",
        "framing": "three-quarter hybrid editorial portrait",
        "angle": "eye-level documentary precision",
        "medium_type": "35mm_mirrorless_hybrid",
    },
    "sony_a7cr": {
        "lens": "Sigma 85mm f/1.4 DG DN Art",
        "aperture": "f/2.8",
        "dof": "61.0MP OLPF-less Full-Frame resolving clarity inside a compact weather-sealed rangefinder-style chassis",
        "aspect_ratio": "3:2",
        "film_stock": "digital_raw",
        "lighting_key": "window_daylight",
        "lighting": "Crisp Directional Travel Sunlight Retaining 61MP Dermal & Architectural Detail",
        "framing": "three-quarter high-res environmental portrait",
        "angle": "eye-level compact street perspective",
        "medium_type": "35mm_mirrorless_compact_hires",
    },
    "canon_eos_r7": {
        "lens": "Sigma 18-50mm f/2.8 DC DN | C (RF mount)",
        "aperture": "f/4.0",
        "dof": "32.5MP APS-C RF high-density resolving power with 8-stop IBIS and Dual Pixel CMOS AF II tracking",
        "aspect_ratio": "3:2",
        "film_stock": "digital_raw",
        "lighting_key": "window_daylight",
        "lighting": "Natural Daylight & Golden Open Shade with Warm Signature Canon Skin Tones",
        "framing": "three-quarter action & wildlife editorial frame",
        "angle": "eye-level telephoto reach",
        "medium_type": "aps_c_mirrorless_canon",
    },
    "canon_eos_r3": {
        "lens": "Canon RF 85mm F1.2L USM",
        "aperture": "f/2.0",
        "dof": "24.1MP Stacked BSI Full-Frame smoothness with Eye Control AF and L-series shallow optical depth",
        "aspect_ratio": "3:2",
        "film_stock": "digital_raw",
        "lighting_key": "golden_hour",
        "lighting": "Luminous Editorial Light with Clean Stacked BSI Shadows & Flattering Canon Color",
        "framing": "integrated-grip flagship editorial portrait",
        "angle": "eye-level decisive portrait",
        "medium_type": "35mm_stacked_flagship_canon",
    },
    "canon_eos_r5_c": {
        "lens": "Canon RF 28-70mm f/2.8 IS STM",
        "aperture": "f/4.0",
        "dof": "45.0MP Stills & 8K Cinema EOS hybrid depth pairing high-res sharpness with Cinema Log 3 skin warmth",
        "aspect_ratio": "16:9",
        "film_stock": "arri_logc4",
        "lighting_key": "window_daylight",
        "lighting": "Cinematic Available Daylight & Dual Base ISO Interior Practicals",
        "framing": "hybrid 8K cinema & stills medium portrait",
        "angle": "eye-level production frame",
        "medium_type": "35mm_cinema_hybrid_canon",
    },
    "canon_eos_c80": {
        "lens": "Canon RF 24-70mm F2.8L IS USM",
        "aperture": "f/2.8",
        "dof": "19MP BSI Stacked Full-Frame cinema depth with Triple Base ISO (800/3200/12800) & internal ND shallow-DOF separation",
        "aspect_ratio": "16:9",
        "film_stock": "arri_logc4",
        "lighting_key": "tungsten_candle",
        "lighting": "16-Stop Canon Log 2 Cinema Daylight or Low-Light Practicals at Triple Base ISO",
        "framing": "anamorphic-style 17:9 DCI cinema medium portrait",
        "angle": "cinema dolly eye-level",
        "medium_type": "35mm_cinema_canon",
    },
    "nikon_z8": {
        "lens": "NIKKOR Z 24-70mm f/2.8 S II",
        "aperture": "f/4.0",
        "dof": "45.7MP Stacked Full-Frame ISO 64 clarity with EXPEED 7 deep-learning Eye-AF and S-Line edge acutance",
        "aspect_ratio": "3:2",
        "film_stock": "digital_raw",
        "lighting_key": "window_daylight",
        "lighting": "Neutral Precision Natural Daylight Anchored to ISO 64 Base Dynamic Range",
        "framing": "three-quarter pro hybrid editorial portrait",
        "angle": "eye-level balanced perspective",
        "medium_type": "35mm_stacked_flagship_nikon",
    },
    "nikon_z6_iii": {
        "lens": "NIKKOR Z 24-120mm f/4 S",
        "aperture": "f/4.0",
        "dof": "24.5MP Partially-Stacked EXPEED 7 sharpness with 8-stop Focus-Point VR and -10 EV low-light AF precision",
        "aspect_ratio": "3:2",
        "film_stock": "digital_raw",
        "lighting_key": "window_daylight",
        "lighting": "Low-Light Twilight & Natural Daylight Preserved by 8-Stop Focus-Point VR",
        "framing": "three-quarter hybrid documentary portrait",
        "angle": "eye-level agile handheld",
        "medium_type": "35mm_partially_stacked_nikon",
    },
    "nikon_zf": {
        "lens": "NIKKOR Z 40mm f/2 SE",
        "aperture": "f/2.8",
        "dof": "24.5MP BSI heritage Full-Frame warmth with tactile mechanical dial cadence and 8-stop Focus-Point IBIS",
        "aspect_ratio": "3:2",
        "film_stock": "classic_chrome",
        "lighting_key": "window_daylight",
        "lighting": "Available Street Daylight & Cozy Dim Interiors Stabilized at Slow Shutters",
        "framing": "classic 40mm heritage street documentary portrait",
        "angle": "eye-level candid street",
        "medium_type": "35mm_heritage_mirrorless_nikon",
    },
}


# ==============================================================================
# 4. PROMPT INTELLIGENCE ENGINE
# ==============================================================================

class PromptIntelligenceEngine:
    """Intelligent coordinator for scene intent parsing, camera recommendation, and quality checks."""

    @classmethod
    def extract_environment_phrase(cls, text: str) -> Optional[str]:
        """Extract a concise, descriptive environment phrase from the prompt."""
        if not text:
            return None
        cleaned = cls.strip_compiler_boilerplate(text).strip()
        lower = cleaned.lower()

        # 1. Prepositional phrases: e.g. "bathing in a naturally heated lake", "on an outside-the-house garden maintenance checkup", "in a Zurich workshop"
        prep_patterns = [
            r"(?:in|on|at|around|near|beside|along|by|outside)\s+(?:an?|the)?\s*([a-zA-Z0-9\s-]{3,45}?(?:garden|lake|backyard|yard|patio|lawn|park|street|boulevard|alley|beach|ocean|sea|river|pool|forest|woods|courtyard|terrace|balcony|porch|veranda|greenhouse|rooftop|workshop|atelier|studio|kitchen|room|cathedral|rotunda|library|facade))\b",
            r"(?:in|on|at|around|near|beside|along|by)\s+(?:an?|the)?\s*([a-zA-Z0-9\s-]{3,40}?(?:paris|tokyo|new york|london|zurich|milan|kyoto|gion))\b",
        ]
        for pat in prep_patterns:
            m = re.search(pat, cleaned, flags=re.IGNORECASE)
            if m:
                phrase = m.group(1).strip()
                phrase = re.sub(r"^(?:an?|the|some|this|that|ordinary)\s+", "", phrase, flags=re.IGNORECASE).strip()
                if phrase and len(phrase) >= 3:
                    return phrase

        # 2. Specific keyword mappings if prepositional regex did not capture
        env_map = [
            ("garden", "residential garden exterior"),
            ("backyard", "residential backyard"),
            ("lake", "natural lake outdoors"),
            ("beach", "coastal beach shoreline"),
            ("forest", "dense natural forest"),
            ("woods", "woodland natural outdoor environment"),
            ("street", "urban street setting"),
            ("park", "open park outdoors"),
            ("patio", "outdoor residential patio"),
            ("courtyard", "architectural courtyard"),
            ("terrace", "open outdoor terrace"),
            ("balcony", "residential balcony overlooking outdoors"),
            ("pool", "outdoor swimming pool"),
            ("river", "natural riverbank outdoors"),
            ("ocean", "open ocean exterior"),
            ("sea", "coastal seascape"),
            ("desert", "open desert landscape"),
            ("mountain", "mountain wilderness"),
            ("workshop", "artisan workshop"),
            ("atelier", "fine-art atelier"),
            ("studio", "studio / controlled setting"),
            ("kitchen", "residential kitchen"),
            ("cathedral", "cathedral interior architecture"),
            ("rotunda", "museum rotunda architecture"),
        ]
        for kw, desc in env_map:
            if re.search(r"\b" + re.escape(kw) + r"\b", lower):
                return desc

        return None

    @classmethod
    def extract_intent(cls, prompt: str) -> SceneIntent:
        """Parse natural user prompt into semantic photographic intent."""
        text = prompt.strip().lower()

        # Genre classification
        genre = "portrait"  # default
        if any(w in text for w in ["cinema", "cinematic", "movie", "film still", "anamorphic", "hollywood", "scene still"]):
            genre = "cinema"
        elif any(w in text for w in ["macro", "microscopic", "insect", "specimen", "petal", "dewdrop", "gear teeth", "iris macro", "micro-relief", "extreme closeup", "close-up"]):
            genre = "macro_detail"
        elif any(w in text for w in ["bird", "eagle", "lion", "tiger", "cheetah", "wolf", "wildlife", "animal", "safari", "falcon", "prey"]):
            genre = "wildlife"
        elif any(w in text for w in ["sport", "sports", "athlete", "sprint", "running", "fencing", "ballet", "jump", "dance", "tournament", "race", "match"]):
            genre = "sports_action"
        elif any(w in text for w in ["building", "architecture", "facade", "rotunda", "cathedral", "skyscraper", "concrete", "brutalist"]):
            genre = "architecture"
        elif any(w in text for w in ["street", "alley", "alleyway", "sidewalk", "boulevard", "pedestrian", "candid", "flaneur"]):
            genre = "street"
        elif any(w in text for w in ["landscape", "mountain", "desert", "dune", "ocean", "valley", "horizon", "forest"]):
            genre = "landscape"
        elif any(w in text for w in ["fashion", "haute couture", "vogue", "editorial", "runway", "trench coat", "dress", "model", "silk"]):
            genre = "fashion"
        elif any(w in text for w in ["watchmaker", "tailor", "craftsman", "artisan", "workshop", "sculptor", "blacksmith", "carpenter"]):
            genre = "documentary"
        elif any(w in text for w in ["bottle", "perfume", "cosmetic", "product", "packaging", "glassware", "watch on table"]):
            genre = "still_life"

        # Flags
        is_monochrome = any(w in text for w in ["black and white", "b&w", "monochrome", "monochromatic", "tri-x", "silver halide", "grayscale"])
        is_cinematic = any(w in text for w in ["cinematic", "movie", "film still", "anamorphic", "cinema", "widescreen", "2.39:1"])
        is_macro = genre == "macro_detail" or (
            any(w in text for w in ["macro lens", "1:1 macro", "extreme macro", "macro close-up", "microscopic", "dewdrop macro", "insect macro"])
            and not any(w in text for w in ["portrait", "editorial portrait", "headshot", "senior", "man", "woman", "person"])
        )
        is_action = genre == "sports_action" or any(w in text for w in ["running", "sprinting", "jumping", "flying", "leaping", "speed", "fast"])
        is_aerial = any(w in text for w in ["aerial", "drone", "nadir", "top down", "top-down", "bird's eye", "birds eye", "high altitude"])
        is_product = genre == "still_life" or any(w in text for w in ["bottle", "sku", "perfume", "cosmetic", "product shot", "ecommerce"])

        # Extract Subject Entities (nouns and noun phrases)
        subject_entities: list[str] = []
        stop_words = {
            "a", "an", "the", "in", "on", "at", "with", "and", "or", "of", "to", "for", "by",
            "is", "are", "was", "were", "be", "being", "been", "shot", "photo", "photograph",
            "image", "picture", "camera", "lens", "looking", "standing", "sitting", "there",
            "this", "that", "it", "its", "my", "your", "his", "her", "their", "under", "over"
        }
        words = re.findall(r"[a-zA-Z0-9'-]+", text)
        meaningful_tokens = [w for w in words if w not in stop_words and len(w) > 2]
        subject_entities = meaningful_tokens[:8]

        # Extract Environment cues
        env_cues = []
        env_keywords = [
            "street", "workshop", "atelier", "studio", "room", "cathedral", "forest", "woods",
            "desert", "beach", "city", "paris", "tokyo", "new york", "london", "rotunda", "library",
            "mountain", "plains", "savanna", "field", "mews", "garden", "backyard", "yard", "patio",
            "lawn", "lake", "park", "pool", "terrace", "courtyard", "balcony", "porch", "veranda",
            "outside", "outdoors", "exterior", "greenhouse", "orchard", "vineyard", "ocean", "sea", "river"
        ]
        for ek in env_keywords:
            if ek in text:
                env_cues.append(ek)

        outdoor_cues = [
            "garden", "backyard", "yard", "patio", "lawn", "lake", "pond", "creek", "stream",
            "waterfall", "park", "forest", "woods", "trees", "greenery", "foliage", "sunlight",
            "bright sun", "daylight", "sunshine", "sunny", "beach", "ocean", "sea", "river",
            "pool", "terrace", "courtyard", "balcony", "porch", "veranda", "outside", "outdoors",
            "exterior", "street", "sidewalk", "alley", "boulevard", "plaza", "square", "rooftop",
            "desert", "mountain", "plains", "savanna", "field", "nature", "wilderness", "open-air",
            "open air", "snow", "snowing", "snowfall", "snowy", "blizzard", "winter", "fog",
            "foggy", "mist", "rain", "rainy", "overcast", "storm", "evening dusk", "twilight"
        ]
        is_outdoor = any(w in text for w in outdoor_cues)
        extracted_env = cls.extract_environment_phrase(prompt)

        # Extract Lighting cues
        lighting_cues = []
        light_keywords = [
            "golden hour", "sunset", "dusk", "dawn", "sunlight", "sunbeam", "sunlit", "sun",
            "afternoon", "evening", "twilight", "window", "strobe", "flash", "neon", "candle",
            "tungsten", "overcast", "fog", "foggy", "snow", "snowing", "snowfall", "rain",
            "dark", "shadow", "chiaroscuro", "high-key", "low-key"
        ]
        for lk in light_keywords:
            if lk == "rain":
                if re.search(r"\brain\b", text):
                    lighting_cues.append(lk)
            elif lk in text:
                lighting_cues.append(lk)

        # Depth & Scale preference
        depth_scale = "medium_three_quarter"
        if is_macro:
            depth_scale = "extreme_macro"
        elif is_aerial:
            depth_scale = "aerial"
        elif any(w in text for w in ["panoramic", "panorama", "xpan", "wide horizon"]):
            depth_scale = "panoramic"
        elif any(w in text for w in ["headshot", "close up", "face", "eyes", "lips", "profile"]):
            depth_scale = "tight_headshot"
        elif any(w in text for w in ["full body", "full length", "standing tall", "feet to head", "shoes"]):
            depth_scale = "full_length"
        elif any(w in text for w in ["wide", "environmental", "landscape", "vista", "grand"]):
            depth_scale = "wide_environmental"

        # Motion cadence
        motion_cadence = "still"
        if is_action:
            motion_cadence = "high_speed"
        elif any(w in text for w in ["motion blur", "blur", "trail", "rush", "streaking"]):
            motion_cadence = "motion_blur"

        return SceneIntent(
            raw_prompt=prompt,
            primary_genre=genre,
            subject_entities=subject_entities,
            environment_cues=env_cues,
            lighting_cues=lighting_cues,
            extracted_environment=extracted_env,
            is_outdoor_intent=is_outdoor,
            motion_cadence=motion_cadence,
            depth_scale=depth_scale,
            is_monochrome_intent=is_monochrome,
            is_cinematic_intent=is_cinematic,
            is_macro_intent=is_macro,
            is_action_intent=is_action,
            is_aerial_intent=is_aerial,
            is_product_intent=is_product,
        )

    @classmethod
    def score_profile(cls, profile_id: str, intent: SceneIntent) -> float:
        """Score a camera profile's optical fitness for the extracted intent."""
        score = 50.0  # baseline
        spec = DEFAULT_HARDWARE_SPECS.get(profile_id, {})
        medium_type = spec.get("medium_type", "")

        # Genre-specific affinity bonuses
        if intent.primary_genre in ("portrait", "fashion", "documentary"):
            if profile_id in ("phase_one_iq4", "hasselblad_x2d_ii_100c", "fujifilm_gfx100ii"):
                score += 35.0  # Flagship medium format resolves unmatched skin and fabric
            elif profile_id in ("sony_a7r_vi", "nikon_d850", "canon_eos_5d_iv", "nikon_z8", "sony_a7cr"):
                score += 33.0  # High-Res Stacked & Flagship Full-Frame bodies
            elif profile_id in ("canon_eos_r5_ii", "nikon_z9", "leica_sl3_p", "leica_m11", "leica_m11p_hammertone", "sony_a7c_ii", "canon_eos_5d_iii", "pentax_k1_ii", "nikon_d780", "sony_a7_v", "nikon_z6_iii", "canon_eos_r3"):
                score += 25.0
            elif profile_id in ("pentax_67ii", "contax_645", "hasselblad_500cm", "mamiya_rz67", "leica_ma_hammertone"):
                score += 30.0  # Analog character portraits
            elif profile_id in ("leica_q3_43_monochrom", "panasonic_lumix_g97", "nikon_z50_ii", "fujifilm_x_e5", "canon_eos_250d", "nikon_d3500", "sony_a6700", "canon_eos_r7", "nikon_zf"):
                score += 25.0  # Tactile artisan/travel/APO-monochrome/APS-C/heritage documentary

        elif intent.primary_genre == "street":
            if profile_id in ("leica_m11", "leica_m11p_hammertone", "leica_ma_hammertone", "leica_m6_analog", "ricoh_gr_iv", "fujifilm_gfx100rf", "fujifilm_x_e5", "nikon_zf", "om_system_om3"):
                score += 40.0
            elif profile_id in ("contax_t2", "nikon_fm2", "leica_q3_43_monochrom", "leica_q3_monochrom", "canon_powershot_g7x_iii", "sony_a7c_ii", "nikon_z50_ii", "canon_eos_850d", "canon_eos_250d", "sony_a6700", "sony_a7cr"):
                score += 35.0

        elif intent.primary_genre == "architecture":
            if profile_id in ("linhof_technika_4x5", "fujifilm_gfx100ii", "phase_one_iq4", "sony_a7r_vi", "nikon_d850"):
                score += 40.0
            elif profile_id in ("hasselblad_xpan", "sony_a7rv", "pentax_k1_ii"):
                score += 25.0

        elif intent.primary_genre in ("wildlife", "sports_action"):
            if profile_id in ("sony_a1_ii", "sony_a9_iii", "canon_eos_r1", "canon_eos_r3", "nikon_z9", "nikon_z8", "nikon_d500", "nikon_d850", "sony_a7r_vi"):
                score += 45.0
            elif profile_id in ("canon_eos_r5_ii", "canon_eos_r6_iii", "canon_eos_r7", "canon_eos_90d", "sony_a6700"):
                score += 30.0

        elif intent.primary_genre == "macro_detail":
            if profile_id in ("panasonic_lumix_s1rii", "sony_a7r_vi", "sony_a7rv", "sony_a7cr", "phase_one_iq4", "canon_eos_r5_ii", "nikon_d850", "nikon_z8"):
                score += 45.0
            elif profile_id in ("mamiya_rz67", "om_system_om5_ii", "pentax_k1_ii"):
                score += 35.0

        elif intent.primary_genre == "cinema":
            if profile_id in ("arri_alexa_35", "arri_alexa_265", "sony_fx_series", "sony_burano", "sony_venice", "sony_fx5", "sony_fx6", "sony_fx9", "sony_fx3", "sony_fx30", "canon_eos_c80", "canon_eos_r5_c", "imax_msm_9802"):
                score += 45.0
            elif profile_id == "hasselblad_xpan":
                score += 30.0

        elif intent.primary_genre == "landscape":
            if profile_id in ("hasselblad_xpan", "deardorff_8x10", "linhof_technika_4x5", "phase_one_iq4", "sony_a7r_vi", "nikon_d850", "pentax_k1_ii"):
                score += 38.0
            elif profile_id in ("fujifilm_gfx100ii", "hasselblad_x2d_ii_100c", "om_system_om5_ii", "nikon_d780"):
                score += 35.0

        elif intent.primary_genre == "still_life":
            if profile_id in ("phase_one_iq4", "sony_a7r_vi", "sony_a7rv", "hasselblad_x2d_ii_100c", "nikon_d850"):
                score += 40.0

        # Special flag and keyword affinities
        prompt_lower = intent.raw_prompt.lower()
        if any(w in prompt_lower for w in ["mist", "rain", "rainy", "fog", "foggy", "snow", "snowing", "snowfall", "snowy", "blizzard", "winter", "weather", "waterfall", "wilderness", "hike", "hiking", "alpine", "expedition", "outdoor", "moss"]):
            if profile_id in ("om_system_om5_ii", "pentax_k1_ii"):
                score += 40.0
            elif profile_id in ("sony_a7c_ii", "nikon_z9", "canon_eos_r5_ii", "leica_m11"):
                score += 18.0

        if any(w in prompt_lower for w in ["vlog", "snapshot", "flash", "party", "izakaya", "café", "casual", "friends", "yokocho"]):
            if profile_id == "canon_powershot_g7x_iii":
                score += 40.0

        if any(w in prompt_lower for w in ["craft", "artisan", "workshop", "leather", "pottery", "woodworking", "ceramicist"]):
            if profile_id in ("panasonic_lumix_g97", "nikon_z50_ii"):
                score += 35.0

        if any(w in prompt_lower for w in ["travel", "travel camera", "travel photography", "traveler", "wanderlust", "pancake lens", "reala", "film simulation", "classic chrome", "fuji", "gion", "kyoto", "machiya"]):
            if profile_id == "fujifilm_x_e5":
                score += 45.0

        if any(w in prompt_lower for w in ["s-cinetone", "compact full frame", "milan", "street style", "street fashion", "fashion stylist"]):
            if profile_id == "sony_a7c_ii":
                score += 40.0

        if intent.is_monochrome_intent:
            if profile_id in ("leica_q3_43_monochrom", "leica_q3_monochrom", "om_system_om3", "imax_msm_9802", "deardorff_8x10", "antique_view_8x10", "leica_m6_analog"):
                score += 40.0

        if intent.is_aerial_intent:
            if profile_id == "dji_mavic_4_pro":
                score += 60.0

        if intent.is_cinematic_intent:
            if profile_id in ("arri_alexa_35", "arri_alexa_265", "sony_fx_series", "sony_burano", "sony_venice", "sony_fx5", "sony_fx6", "sony_fx9", "sony_fx3", "sony_fx30", "canon_eos_c80", "canon_eos_r5_c", "hasselblad_xpan"):
                score += 35.0

        if intent.is_action_intent:
            if profile_id in ("sony_a1_ii", "sony_a9_iii", "canon_eos_r1", "canon_eos_r3", "nikon_z9", "nikon_z8"):
                score += 30.0

        # Specific hardware brand or model boost if explicitly requested in prompt
        camera_display = PROFILE_DISPLAY_NAMES.get(profile_id, "").lower()
        pid_words = profile_id.replace("_", " ")
        if re.search(r"\b" + re.escape(pid_words) + r"\b", prompt_lower) or (camera_display and camera_display in prompt_lower):
            score += 50.0
        elif any(k in prompt_lower for k in ["x-e5", "xe5", "fujifilm x-e5", "fuji x-e5", "xf 27mm"]):
            if profile_id == "fujifilm_x_e5":
                score += 50.0
        elif "nikon z9" in prompt_lower or "nikon z 9" in prompt_lower:
            if profile_id == "nikon_z9":
                score += 50.0
        elif "plena" in prompt_lower and profile_id == "nikon_z9":
            score += 50.0
        elif any(k in prompt_lower for k in ["a7r vi", "a7rvi", "a7r6", "ilce-7rm6", "66.8mp", "66.8 megapixels", "bionz xr2"]):
            if profile_id == "sony_a7r_vi":
                score += 60.0
        elif any(k in prompt_lower for k in ["d850", "nikon d850", "best dslr", "iso 64", "105mm f/1.4e"]):
            if profile_id == "nikon_d850":
                score += 55.0
        elif any(k in prompt_lower for k in ["d500", "nikon d500", "500mm pf"]):
            if profile_id == "nikon_d500":
                score += 55.0
        elif any(k in prompt_lower for k in ["d780", "nikon d780"]):
            if profile_id == "nikon_d780":
                score += 55.0
        elif any(k in prompt_lower for k in ["d3500", "nikon d3500", "beginner dslr"]):
            if profile_id == "nikon_d3500":
                score += 55.0
        elif any(k in prompt_lower for k in ["5d mark iv", "5d iv", "5d4", "eos 5d mark iv", "professional dslr"]):
            if profile_id == "canon_eos_5d_iv":
                score += 55.0
        elif any(k in prompt_lower for k in ["5d mark iii", "5d iii", "5d3", "eos 5d mark iii"]):
            if profile_id == "canon_eos_5d_iii":
                score += 55.0
        elif any(k in prompt_lower for k in ["eos 90d", "canon 90d", "90d"]):
            if profile_id == "canon_eos_90d":
                score += 55.0
        elif any(k in prompt_lower for k in ["eos 850d", "canon 850d", "850d", "rebel t8i", "t8i"]):
            if profile_id == "canon_eos_850d":
                score += 55.0
        elif any(k in prompt_lower for k in ["eos 250d", "canon 250d", "250d", "rebel sl3", "lightweight dslr"]):
            if profile_id == "canon_eos_250d":
                score += 55.0
        elif any(k in prompt_lower for k in ["pentax k-1", "pentax k1", "k-1 mark ii", "k1 mark ii", "pixel shift", "astrotracer"]):
            if profile_id == "pentax_k1_ii":
                score += 55.0
        elif "dslr" in prompt_lower:
            if profile_id == "nikon_d850":
                score += 48.0
            elif profile_id in ("canon_eos_5d_iv", "nikon_d500", "pentax_k1_ii", "nikon_d780", "canon_eos_90d"):
                score += 35.0
        elif any(k in prompt_lower for k in ["sony fx5", "ilme-fx5", "fx5", "5k open gate", "triple base iso"]):
            if profile_id == "sony_fx5":
                score += 60.0
        elif any(k in prompt_lower for k in ["fx30", "ilme-fx30"]):
            if profile_id == "sony_fx30":
                score += 60.0
        elif any(k in prompt_lower for k in ["sony fx3", "ilme-fx3", "fx3", "fx3a"]):
            if profile_id == "sony_fx3":
                score += 60.0
        elif any(k in prompt_lower for k in ["sony fx6", "ilme-fx6", "fx6"]):
            if profile_id == "sony_fx6":
                score += 60.0
        elif any(k in prompt_lower for k in ["sony fx9", "pxw-fx9", "fx9", "6k oversampled"]):
            if profile_id == "sony_fx9":
                score += 60.0
        elif any(k in prompt_lower for k in ["sony burano", "burano", "mpc-2610", "pl ibis"]):
            if profile_id == "sony_burano":
                score += 60.0
        elif any(k in prompt_lower for k in ["sony venice 6k", "venice 1", "mpc-3610", "base iso 500"]):
            if profile_id == "sony_venice":
                score += 60.0
        elif any(k in prompt_lower for k in ["leica m-a", "m-a hammertone", "hammertone m-a", "ernst leitz"]):
            if profile_id == "leica_ma_hammertone":
                score += 60.0
        elif any(k in prompt_lower for k in ["leica m11-p", "leica m-11p", "m11-p", "m-11p", "m-11 p", "triple resolution raw", "2.4m dot", "hammertone"]):
            if profile_id == "leica_m11p_hammertone":
                score += 60.0
        elif any(k in prompt_lower for k in ["a6700", "alpha 6700", "ilce-6700"]):
            if profile_id == "sony_a6700":
                score += 60.0
        elif any(k in prompt_lower for k in ["a9 iii", "a9iii", "ilce-9m3", "global shutter", "1/80,000"]):
            if profile_id == "sony_a9_iii":
                score += 60.0
        elif any(k in prompt_lower for k in ["a7 v", "a7v", "ilce-7m5", "alpha 7 v"]):
            if profile_id == "sony_a7_v":
                score += 60.0
        elif any(k in prompt_lower for k in ["a7cr", "ilce-7cr", "alpha 7cr"]):
            if profile_id == "sony_a7cr":
                score += 60.0
        elif any(k in prompt_lower for k in ["eos r7", "canon r7", "rf-s"]):
            if profile_id == "canon_eos_r7":
                score += 60.0
        elif any(k in prompt_lower for k in ["eos r3", "canon r3", "eye control af"]):
            if profile_id == "canon_eos_r3":
                score += 60.0
        elif any(k in prompt_lower for k in ["r5 c", "r5c", "eos r5 c"]):
            if profile_id == "canon_eos_r5_c":
                score += 60.0
        elif any(k in prompt_lower for k in ["eos c80", "canon c80"]):
            if profile_id == "canon_eos_c80":
                score += 60.0
        elif any(k in prompt_lower for k in ["nikon z8", "nikon z 8", "8.3k n-raw"]):
            if profile_id == "nikon_z8":
                score += 60.0
        elif any(k in prompt_lower for k in ["nikon z6 iii", "nikon z 6 iii", "z6 iii", "z6iii"]):
            if profile_id == "nikon_z6_iii":
                score += 60.0
        elif any(k in prompt_lower for k in ["nikon zf", "nikon z f"]):
            if profile_id == "nikon_zf":
                score += 60.0
        elif any(k in prompt_lower for k in ["om system om-3", "om system om3", "om-3", "om3", "fomapan", "monochrome profile control", "creative dial"]):
            if profile_id == "om_system_om3":
                score += 60.0
        elif any(k in prompt_lower for k in ["leica q3 43", "q3 43", "apo-summicron 43mm", "43mm f/2"]):
            if profile_id == "leica_q3_43_monochrom":
                score += 65.0

        return score

    @classmethod
    def strip_compiler_boilerplate(cls, text: str) -> str:
        """Strip previous compiler boilerplate, section prefixes, and hardware capture directives."""
        if not text:
            return ""
        cleaned = text.strip()
        # Strip leading Subject: or Scene:
        if re.match(r"^(?:subject|scene):\s*", cleaned, flags=re.IGNORECASE):
            cleaned = re.sub(r"^(?:subject|scene):\s*", "", cleaned, flags=re.IGNORECASE).strip()

        # Remove sections starting with Environment:, Wardrobe:, Framing:, etc.
        section_split = re.split(
            r"\s+(?:Environment|Wardrobe|Framing|Lighting geometry|Focus discipline|Surface rendering|Output specification|Hard negative constraints|Series Cohesion Protocol|Exhibition Lighting Calibration|Body Morphology & Proportional Volume Calibration):",
            cleaned,
            maxsplit=1,
            flags=re.IGNORECASE,
        )
        if len(section_split) > 1:
            cleaned = section_split[0].strip()

        # Remove hardware capture boilerplate clauses and camera signatures
        patterns = [
            r"\s*(?:Masterwork photographic capture|Photographic study captured|Atmospheric character capture|Photographic capture|Captured)\s+on\s+.*",
            r"\s*Tack-sharp focus on primary focal plane with natural micro-contrast.*",
            r"\s*[A-Za-z0-9\s]+optical signature:.*",
        ]
        for pat in patterns:
            cleaned = re.sub(pat, "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()

        return cleaned

    @classmethod
    def enhance_scene_prompt(
        cls,
        raw_prompt: str,
        intent: SceneIntent,
        profile_id: str,
        tier: int,
        custom_lighting: Optional[str] = None,
    ) -> str:
        """Transform raw prompt into a rich photographic scene description while preserving 100% of user intent."""
        spec = DEFAULT_HARDWARE_SPECS.get(profile_id, {})
        camera_title = PROFILE_DISPLAY_NAMES.get(profile_id, profile_id)
        lens = spec.get("lens", "Prime Lens")
        dof = spec.get("dof", "authentic depth of field")
        lighting = custom_lighting or spec.get("lighting", "natural lighting")
        if not custom_lighting and intent.is_outdoor_intent and ("strobe" in lighting.lower() or "studio strobe" in lighting.lower()):
            lighting = "Directional Natural Daylight with Soft Open-Air Fill, Balanced Outdoor Ambience and Organic Shadow Falloff"
        
        # Clean user prompt without breaking grammar and strip prior compiler boilerplate
        clean_user_scene = cls.strip_compiler_boilerplate(raw_prompt)
        if not clean_user_scene:
            clean_user_scene = raw_prompt.strip()
        if clean_user_scene.endswith("."):
            clean_user_scene = clean_user_scene[:-1]

        # Enforce Gaze Anchor for portraits if people are present and gaze/expression not already described
        gaze_anchor = ""
        scene_lower = clean_user_scene.lower()
        has_gaze_cue = any(
            g in scene_lower
            for g in [
                "eye contact", "facing camera", "faces the camera", "faces camera",
                "looking at camera", "gaze anchor", "direct gaze", "smile", "smiling",
                "laugh", "flirtatious", "expression", "wink", "grin"
            ]
        )
        if not has_gaze_cue and intent.primary_genre in ("portrait", "fashion", "documentary") and any(w in scene_lower for w in ["man", "woman", "person", "watchmaker", "tailor", "model", "face", "girl", "boy", "artisan", "elderly", "client", "worker"]):
            gaze_anchor = ", facing camera with direct eye contact"

        if tier == 1:
            # Primary Optical Master: Maximum micro-relief and resolving authority
            return (
                f"{clean_user_scene}{gaze_anchor}. "
                f"Masterwork photographic capture on {camera_title} with {lens}. "
                f"Tack-sharp focus on primary focal plane with natural micro-contrast and visible epidermal pores and authentic surface micro-texture. "
                f"{lighting}. "
                f"{dof}, preserving organic tonal gradation and unretouched authentic physical materiality."
            )
        elif tier == 2:
            # Distinct Aesthetic: Film tone or distinct optical rendering
            medium_desc = "classic analog silver-halide tonal depth" if "analog" in spec.get("medium_type", "") else "distinct high-fidelity optical rendering"
            return (
                f"{clean_user_scene}{gaze_anchor}. "
                f"Photographic study captured on {camera_title} with {lens}. "
                f"Emphasizing {medium_desc}, smooth highlight roll-off, and true-to-life surface textures. "
                f"{lighting}. "
                f"{dof}."
            )
        else:
            # High-Character Rig: Atmospheric, expressive, or monumental presence
            return (
                f"{clean_user_scene}{gaze_anchor}. "
                f"Atmospheric character capture on {camera_title} with {lens}. "
                f"Dramatic photographic presence with authentic dimensional separation, deep shadows, and tactile textural clarity. "
                f"{lighting}. "
                f"{dof}."
            )

    @classmethod
    def verify_quality_gate(
        cls,
        user_prompt: str,
        enhanced_scene: str,
        camera_name: str,
        lens: str,
        aperture: str,
        lighting: str,
        profile_id: str,
    ) -> QualityGateResult:
        """Automated Quality Gate enforcing Anti-Drift and Anti-Hallucination."""
        # 1. Anti-Drift Entity Recall Verification
        # Extract user nouns & key tokens (min length 3, excluding stopwords) from core user prompt
        core_user_prompt = cls.strip_compiler_boilerplate(user_prompt) or user_prompt
        stop_words = {
            "the", "and", "with", "for", "from", "that", "this", "shot", "photo", "photograph",
            "camera", "lens", "looking", "standing", "under", "over", "into", "onto", "about",
            "your", "his", "her", "their", "best", "some", "like", "very", "just"
        }
        user_tokens = set(re.findall(r"[a-zA-Z0-9]+", core_user_prompt.lower()))
        filtered_user_tokens = [t for t in user_tokens if t not in stop_words and len(t) > 2]
        
        enhanced_lower = enhanced_scene.lower()
        preserved = []
        missing = []

        for t in filtered_user_tokens:
            if t in enhanced_lower:
                preserved.append(t)
            else:
                missing.append(t)

        drift_score = 100.0 if not filtered_user_tokens else (len(preserved) / len(filtered_user_tokens)) * 100.0

        # 2. Strict Zero-Artist Compliance Scan
        detected_artists = []
        for artist in PROHIBITED_ARTIST_NAMES:
            pattern = r"\b" + re.escape(artist) + r"\b"
            if re.search(pattern, enhanced_lower):
                detected_artists.append(artist)

        zero_artist_verified = (len(detected_artists) == 0)

        # 3. Physical Optics Validation
        # Verify that lens exists in LENS_CATALOG for that profile or is physically realistic
        catalog_lenses = LENS_CATALOG.get(profile_id, [])
        lens_clean = lens.split(" (")[0].strip().lower()
        physical_optics_verified = True
        if catalog_lenses:
            matched_lens = any(lens_clean in cl.lower() for cl in catalog_lenses)
            if not matched_lens:
                # Still check if valid focal length format
                physical_optics_verified = bool(re.search(r"\b\d+mm\b", lens_clean))
        else:
            physical_optics_verified = bool(re.search(r"\b\d+mm\b", lens_clean) or "lens" in lens_clean)

        # 4. Negative Shield Safety and Render Defect Check
        negative_shield_safe = True
        for defect in PROHIBITED_DEFECT_TOKENS:
            if re.search(r"\b" + re.escape(defect) + r"\b", enhanced_lower):
                negative_shield_safe = False
                break

        passed = (drift_score >= 80.0) and zero_artist_verified and physical_optics_verified and negative_shield_safe
        overall = int(round(drift_score * 0.5 + (50.0 if zero_artist_verified else 0.0)))

        summary_parts = []
        if drift_score >= 99.0:
            summary_parts.append("✓ Anti-Drift: 100% Intent Preserved")
        else:
            summary_parts.append(f"✓ Anti-Drift: {drift_score:.1f}% Preserved")

        if zero_artist_verified:
            summary_parts.append("✓ Anti-Hallucination: Zero Artists")
        else:
            summary_parts.append(f"⚠️ Artist Detected: {', '.join(detected_artists)}")

        if physical_optics_verified:
            summary_parts.append("✓ Valid Physical Optics")

        return QualityGateResult(
            passed=passed,
            anti_drift_score=drift_score,
            preserved_entities=preserved,
            missing_entities=missing,
            zero_artist_verified=zero_artist_verified,
            detected_artists=detected_artists,
            physical_optics_verified=physical_optics_verified,
            negative_shield_safe=negative_shield_safe,
            overall_score=overall,
            summary=" | ".join(summary_parts),
        )

    @classmethod
    def recommend_rigs(
        cls,
        prompt: str,
        target: Union[str, TargetEngine] = TargetEngine.FLUX,
        num_recommendations: int = 3,
    ) -> list[RigRecommendation]:
        """Evaluate prompt intent and return top 3 distinct calibrated optical rig recommendations."""
        if not prompt or not prompt.strip():
            prompt = "A high-resolution editorial portrait with natural lighting"

        intent = cls.extract_intent(prompt)

        # Score all profiles
        scored_profiles: list[tuple[str, float]] = []
        for pid in DEFAULT_HARDWARE_SPECS.keys():
            score = cls.score_profile(pid, intent)
            scored_profiles.append((pid, score))

        # Sort descending by score
        scored_profiles.sort(key=lambda x: x[1], reverse=True)

        # Selection of 3 diverse tiers:
        # Tier 1: Highest overall score (Primary Optical Master)
        # Tier 2: Different medium/sensor (e.g. analog film, 35mm rangefinder, or classic medium format)
        # Tier 3: Expressive character rig (e.g. large format, cinematic anamorphic, or high-speed freeze)
        tier1_id = scored_profiles[0][0]
        tier1_spec = DEFAULT_HARDWARE_SPECS[tier1_id]
        tier1_medium = tier1_spec.get("medium_type", "")

        tier2_id = None
        for pid, _ in scored_profiles[1:]:
            p_spec = DEFAULT_HARDWARE_SPECS[pid]
            p_medium = p_spec.get("medium_type", "")
            # Select different medium from Tier 1
            if p_medium != tier1_medium:
                tier2_id = pid
                break
        if not tier2_id:
            tier2_id = scored_profiles[1][0]

        tier3_id = None
        for pid, _ in scored_profiles[2:]:
            if pid not in (tier1_id, tier2_id):
                p_spec = DEFAULT_HARDWARE_SPECS[pid]
                p_medium = p_spec.get("medium_type", "")
                # Prefer large format, cinema, or high-character analog
                if any(k in p_medium for k in ["large_format", "cinema", "panoramic", "compact", "analog"]):
                    tier3_id = pid
                    break
        if not tier3_id:
            tier3_id = scored_profiles[2][0]

        selected_pids = [tier1_id, tier2_id, tier3_id]
        tier_names = [
            "1st Best (Primary Optical Master)",
            "2nd Best (Distinct Aesthetic)",
            "3rd Best (High-Character / Creative Rig)",
        ]

        rationales = [
            f"Ultimate resolving authority for {intent.primary_genre}. Delivers benchmark optical sharpness, natural micro-contrast, and authentic unretouched physical texture.",
            f"Compelling alternative aesthetic. Offers distinct color science, beautiful highlight roll-off, and authentic atmospheric character.",
            f"Specialized creative signature. Provides dramatic depth of field, expressive optics, and unique tactile storytelling presence.",
        ]

        recommendations: list[RigRecommendation] = []

        for rank_idx, (pid, tier_name, base_rationale) in enumerate(zip(selected_pids, tier_names, rationales), start=1):
            spec = DEFAULT_HARDWARE_SPECS[pid]
            camera_name = PROFILE_DISPLAY_NAMES.get(pid, pid)
            lens = spec["lens"]
            aperture = spec["aperture"]
            dof = spec["dof"]
            lighting = spec["lighting"]
            lighting_key = spec["lighting_key"]
            aspect_ratio = spec["aspect_ratio"]
            framing = spec["framing"]
            angle = spec["angle"]
            film_stock = spec["film_stock"]
            skin_lighting = spec.get("skin_lighting")

            # Outdoor / on-location lighting harmonization
            has_overcast_weather = any(
                w in prompt.lower()
                for w in ("overcast", "cloud", "rain", "rainy", "fog", "foggy", "mist", "snow", "snowing", "snowfall", "snowy", "blizzard", "winter")
            )
            if intent.is_outdoor_intent and (
                lighting_key in ("strobe_para", "beauty_dish", "rembrandt_key")
                or "strobe" in lighting.lower()
                or (has_overcast_weather and lighting_key == "golden_hour")
            ):
                if has_overcast_weather:
                    lighting_key = "window_daylight"
                    lighting = "Soft Overcast & Diffused Fog/Snow Natural Daylight with Cool Atmospheric Depth and Organic Tonal Gradation"
                elif any(w in prompt.lower() for w in ["golden hour", "sunset", "dusk", "dawn", "low-angle sun"]):
                    lighting_key = "golden_hour"
                    lighting = "Low-Angle Golden Hour Sunlight with Warm Ambient Fill and Organic Open-Air Shadow Dynamics"
                else:
                    lighting_key = "window_daylight"
                    lighting = "Directional Natural Daylight with Soft Open-Air Fill, Balanced Outdoor Ambience and Organic Shadow Falloff"

            # Match aspect ratio to intent if explicitly cinematic or square
            if intent.is_cinematic_intent and aspect_ratio not in ("16:9", "2.7:1"):
                aspect_ratio = "16:9"
            elif intent.is_monochrome_intent and pid == "hasselblad_500cm":
                aspect_ratio = "1:1"

            # Create clean scene (user scene + natural gaze anchor if portrait, decoupled from camera hardware)
            clean_user_scene = cls.strip_compiler_boilerplate(prompt)
            if not clean_user_scene:
                clean_user_scene = prompt.strip()
            if clean_user_scene.endswith("."):
                clean_user_scene = clean_user_scene[:-1]
            gaze_anchor = ""
            scene_lower = clean_user_scene.lower()
            has_gaze_cue = any(
                g in scene_lower
                for g in [
                    "eye contact", "facing camera", "faces the camera", "faces camera",
                    "looking at camera", "gaze anchor", "direct gaze", "smile", "smiling",
                    "laugh", "flirtatious", "expression", "wink", "grin"
                ]
            )
            if not has_gaze_cue and intent.primary_genre in ("portrait", "fashion", "documentary") and any(w in scene_lower for w in ["man", "woman", "person", "watchmaker", "tailor", "model", "face", "girl", "boy", "artisan", "elderly", "client", "worker"]):
                gaze_anchor = ", facing camera with direct eye contact"
            pure_scene = f"{clean_user_scene}{gaze_anchor}."

            # Create enhanced prompt with harmonized lighting
            enhanced = cls.enhance_scene_prompt(prompt, intent, pid, rank_idx, custom_lighting=lighting)

            # Build detailed rationale
            rationale = (
                f"{base_rationale} "
                f"Paired with {lens} at {aperture} for optimal optical MTF sharpness and {lighting_key.replace('_', ' ')} illumination."
            )

            # Quality gate certification
            qgate = cls.verify_quality_gate(
                user_prompt=prompt,
                enhanced_scene=enhanced,
                camera_name=camera_name,
                lens=lens,
                aperture=aperture,
                lighting=lighting,
                profile_id=pid,
            )

            title = f"{camera_name} // {lens.split(' (')[0]}"

            recommendations.append(
                RigRecommendation(
                    rank=rank_idx,
                    tier_name=tier_name,
                    title=title,
                    camera_name=camera_name,
                    profile_id=pid,
                    lens=lens,
                    aperture=aperture,
                    depth_of_field=dof,
                    lighting=lighting,
                    lighting_key=lighting_key,
                    aspect_ratio=aspect_ratio,
                    framing=framing,
                    camera_angle=angle,
                    film_stock=film_stock,
                    skin_lighting=skin_lighting,
                    clean_scene=pure_scene,
                    extracted_environment=intent.extracted_environment or "",
                    enhanced_scene=enhanced,
                    rationale=rationale,
                    quality_gate=qgate,
                )
            )

        return recommendations[:num_recommendations]
