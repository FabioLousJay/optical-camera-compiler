"""Profile manager for loading and overriding camera hardware configurations."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import re
from typing import Optional, Union

from .models import (
    AdSafeZone,
    AnamorphicSqueeze,
    CameraProfile,
    CaptureMode,
    CAPTURE_MODE_DIRECTIVES,
    CopySpace,
    GoboPattern,
    GripModifier,
    GripType,
    IrisBladeCount,
    LightingPreset,
    LIGHTING_PRESET_DESCRIPTIONS,
    LightingRatio,
    LightingSetup,
    MaterialStyle,
    MicroPhysics,
    NegativeShield,
    PaperProfile,
    ReferenceMode,
    SceneInput,
    SensorOptics,
    SkinLightingModifier,
    SKIN_LIGHTING_DESCRIPTIONS,
    StreakFlare,
)

DEFAULT_PROFILES_DIR = Path(__file__).resolve().parent.parent / "profiles"
PACKAGE_PROFILES_DIR = Path(__file__).resolve().parent / "profiles_data"

# Master Domain Router Rules: mapping scene genres/keywords to optimized camera systems
CAMERA_ROUTER_RULES: list[tuple[str, list[str]]] = [
    (
        "arri_alexa_35",
        [
            "alexa",
            "arri raw",
            "feature film",
            "hollywood",
            "anamorphic flare",
            "arri signature",
            "cooke look",
            "anamorphic",
            "2.0x squeeze",
            "streak flare",
            "oval bokeh",
            "flare engine",
            "anamorphic lens",
        ],
    ),
    (
        "sony_fx_series",
        [
            "cinema",
            "cinematic",
            "movie",
            "film still",
            "video",
            "narrative",
            "venice",
            "s-log",
            "s-log3",
            "180-degree shutter",
            "motion picture",
            "scene still",
            "cinematography",
            "colorist",
        ],
    ),
    (
        "panasonic_lumix_s1rii",
        [
            "macro",
            "scientific",
            "extreme closeup",
            "micro-detail",
            "micro-relief",
            "insect",
            "botanical",
            "specimen",
            "micro texture",
            "texture study",
            "focus stack",
            "close-up detail",
        ],
    ),
    (
        "canon_eos_r1",
        [
            "sports",
            "athlete",
            "athletic",
            "sprint",
            "stadium",
            "decisive moment",
            "fast action",
            "tournament",
            "race",
            "racing",
            "high fps",
            "burst",
            "action capture",
        ],
    ),
    (
        "canon_eos_r5_ii",
        [
            "canon eos r5 mark ii",
            "canon eos r5 ii",
            "canon r5 mark ii",
            "canon r5 ii",
            "eos r5 mark ii",
            "eos r5 ii",
            "r5 mark ii",
            "r5 ii",
            "r5ii",
            "r5m2",
            "8k 60p",
            "8k video",
            "canon 45mp",
            "stacked full-frame canon",
            "rf 85mm f1.2",
            "vogue soft",
            "vogue texture",
        ],
    ),
    (
        "canon_eos_r6_iii",
        [
            "canon eos r6 mark iii",
            "canon eos r6 iii",
            "canon r6 mark iii",
            "canon r6 iii",
            "eos r6 mark iii",
            "eos r6 iii",
            "r6 mark iii",
            "r6 iii",
            "r6iii",
            "r6m3",
            "7k 60p",
            "7k video",
            "canon 32.5mp",
            "32.5mp full-frame",
            "canon all-rounder",
            "r6 autofocus",
        ],
    ),
    (
        "nikon_z5_ii",
        [
            "nikon z5 ii",
            "nikon z5 mark ii",
            "nikon z5ii",
            "nikon z 5 ii",
            "z5 ii",
            "z5ii",
            "z5 mark ii",
            "z5m2",
            "nikon z5",
            "z5",
            "4k 60p nikon",
            "nikon 24mp",
            "nikon all-rounder",
            "articulating touchscreen nikon",
        ],
    ),
    (
        "nikon_z9",
        [
            "nikon z 9",
            "nikon z9",
            "z9",
            "nikkor z plena",
            "plena",
            "135mm plena",
            "nikkor z 600mm",
        ],
    ),
    (
        "sony_a1_ii",
        [
            "wildlife",
            "animal",
            "bird",
            "birds",
            "fauna",
            "safari",
            "predator",
            "prey",
            "falcon",
            "eagle",
            "hawk",
            "raptor",
            "telephoto",
            "high-speed tracking",
            "dynamic motion",
            "action wildlife",
            "feather detail",
            "cheetah",
            "lion",
            "tiger",
            "wolf",
        ],
    ),
    (
        "linhof_technika_4x5",
        [
            "architecture",
            "architectural",
            "building",
            "facade",
            "interior design",
            "large format",
            "tilt-shift",
            "perspective control",
            "bellows",
            "rectilinear",
            "monument",
        ],
    ),
    (
        "phase_one_iq4",
        [
            "phase one",
            "phase one xf",
            "iq4",
            "iq4 150mp",
            "150mp",
            "151mp",
            "151 mp",
            "module a",
            "camera module a",
            "resolving authority",
            "schneider 110mm",
            "schneider kreuznach 110mm",
            "110mm ls",
            "opticolor",
            "opticolor+",
            "luxury",
            "fine art",
            "museum",
            "jewelry",
            "timepiece",
            "horology",
            "watchmaker",
            "ultra commercial",
            "campaign",
            "haute couture",
            "still life",
            "gallery",
            "trichromatic",
            "packshot",
            "commercial packshot",
            "product photography",
            "perfume bottle",
            "cosmetics bottle",
            "commercial product",
            "hand lock",
            "grip lock",
            "holding product",
            "precision pinch",
            "palm support",
            "commercial advertising",
            "copy space",
        ],
    ),
    (
        "leica_m6_analog",
        [
            "35mm film",
            "vintage film",
            "analog film",
            "kodak tri-x",
            "cinestill",
            "grainy film",
            "silver halide",
            "film grain",
        ],
    ),
    (
        "pentax_67ii",
        [
            "medium format film",
            "120 film",
            "analog portrait",
            "6x7 film",
        ],
    ),
    (
        "leica_sl2",
        [
            "leica sl2",
            "sl2",
            "50mm summilux",
            "summilux-sl",
            "summilux",
            "motion-blur crowd",
            "motion blur",
            "crowd motion",
            "calm vs chaos",
            "slow shutter motion-blur",
            "slow shutter",
            "commuters rushing past",
            "indie-cinema monochrome",
            "chest-level",
        ],
    ),
    (
        "leica_sl3_p",
        [
            "leica sl3",
            "sl3",
            "leica sl3-p",
            "sl3-p",
            "reportage",
            "photojournalism",
            "prestige documentary",
            "editorial assignment",
            "leica optics",
            "war correspondent",
            "investigative",
            "apo-summicron-sl 90mm",
            "90mm summicron-sl",
        ],
    ),
    (
        "leica_m11",
        [
            "leica m11",
            "m11",
            "m11 rangefinder",
            "noctilux-m 75mm",
            "75mm noctilux",
            "apo-summicron-m 90mm",
            "90mm summicron-m",
            "apo-summicron-m 50mm",
            "50mm summicron apo",
            "summilux-m 35mm",
            "35mm summilux-m",
            "summilux m asph ii",
        ],
    ),
    (
        "leica_ma_hammertone",
        [
            "leica m-a hammertone",
            "leica m-a",
            "m-a hammertone",
            "hammertone m-a",
            "ernst leitz wetzlar",
            "1960s m-d",
        ],
    ),
    (
        "leica_m11p_hammertone",
        [
            "leica m11-p hammertone",
            "leica m-11p",
            "leica m-11-p",
            "leica m11-p",
            "m11-p hammertone",
            "m11-p",
            "m-11p",
            "m-11-p",
            "m-11 p",
            "triple resolution raw",
            "2.4m dot",
            "hammertone",
        ],
    ),
    (
        "leica_q3_43_monochrom",
        [
            "leica q3 43 monochrom",
            "q3 43 monochrom",
            "leica q3 43",
            "q3 43",
            "apo-summicron 43mm",
            "43mm f/2",
            "43mm f2",
            "filterless monochrome",
        ],
    ),
    (
        "leica_q3_monochrom",
        [
            "leica q3 monochrom",
            "q3 monochrom",
            "leica q3",
            "q3m",
            "q3",
            "panchromatic",
            "pure monochrome",
            "monochrom",
            "summilux 28mm",
            "monochrome street",
            "monochrome documentary",
            "silver halide grain",
            "monochrome sensor",
            "black and white street",
            "iso 100-200,000",
            "iso 100-200000",
            "iso 200,000",
            "iso 200000",
            "200,000 iso",
            "200000 iso",
            "60mp monochrome",
            "60mp monochrom",
        ],
    ),
    (
        "sony_a7r_vi",
        [
            "sony alpha 7r vi",
            "sony a7r vi",
            "sony a7rvi",
            "sony a7r 6",
            "sony a7r6",
            "alpha 7r vi",
            "a7r vi",
            "a7rvi",
            "a7r6",
            "ilce-7rm6",
            "7rm6",
            "66.8mp",
            "66.8 megapixels",
            "66.8 megapixel",
            "9984x6656",
            "bionz xr2",
            "fe 28-70mm f2 gm",
            "sel2870gm",
        ],
    ),
    (
        "sony_a7rv",
        [
            "sony a7r v",
            "sony a7rv",
            "a7rv",
            "a7r5",
            "alpha 7r v",
            "61mp",
            "flat reproduction",
            "copy-stand",
            "infographic reproduction",
            "document reproduction",
        ],
    ),
    (
        "fujifilm_gfx100rf",
        [
            "travel",
            "street",
            "documentary",
            "candid",
            "flaneur",
            "urban street",
            "classic chrome",
            "reala ace",
            "rangefinder",
            "city walk",
            "depixelate",
            "upscale",
            "restoration",
            "gfx100rf",
            "skin realism",
        ],
    ),
    (
        "hasselblad_x2d_ii_100c",
        [
            "hasselblad x2d",
            "x2d ii",
            "x2d 100c",
            "x2d",
            "module b",
            "camera module b",
            "tonal realism",
            "hncs",
            "hasselblad natural colour",
            "xcd 90v",
            "90v",
            "15.3 stops",
            "portrait",
            "beauty",
            "headshot",
            "editorial portrait",
            "face",
            "skin",
            "natural color",
            "fashion model",
            "cosmetics",
            "eyelashes",
            "glamour",
            "model",
        ],
    ),
    (
        "fujifilm_gfx100ii",
        [
            "gfx 100 ii",
            "gfx100 ii",
            "gfx100ii",
            "gfx 100ii",
            "module c",
            "camera module c",
            "portrait precision",
            "gf 110mm",
            "gf110mm",
            "gf110",
            "fujinon gf 110mm",
            "fujinon gf110mm",
            "87mm equivalent",
            "cmos ii hs",
            "three-quarter body fashion",
        ],
    ),
    (
        "imax_msm_9802",
        [
            "imax",
            "15-perf",
            "65mm film",
            "double-x",
            "70mm film",
            "monumental close-up",
            "imax 65mm",
        ],
    ),
    (
        "arri_alexa_265",
        [
            "alexa 265",
            "arri 265",
            "65mm digital",
            "alexa 65 vista",
            "large-format digital vista",
        ],
    ),
    (
        "nikon_fm2",
        [
            "nikon fm2",
            "fm2",
            "nikkor 105mm",
            "kodachrome",
            "kodachrome 64",
            "slide film portrait",
        ],
    ),
    (
        "contax_645",
        [
            "contax 645",
            "planar 80mm",
            "zeiss 80mm",
            "pro 400h",
            "fuji pro 400h",
            "fine art wedding",
        ],
    ),
    (
        "hasselblad_xpan",
        [
            "hasselblad xpan",
            "xpan",
            "2.7:1",
            "panoramic 35mm",
            "24x65mm",
            "panoramic landscape",
        ],
    ),
    (
        "deardorff_8x10",
        [
            "deardorff",
            "8x10 portrait",
            "deardorff 8x10",
            "360mm symmar",
            "tri-x sheet",
            "white seamless",
        ],
    ),
    (
        "antique_view_8x10",
        [
            "wet-plate",
            "wet plate",
            "collodion",
            "tintype",
            "ambrotype",
            "petzval",
            "brass lens",
            "southern gothic",
        ],
    ),
    (
        "contax_t2",
        [
            "contax t2",
            "t2",
            "sonnar 38mm",
            "direct flash",
            "night candid",
            "snapshot flash",
        ],
    ),
    (
        "ricoh_gr_iv",
        [
            "ricoh gr",
            "gr iv",
            "gr 18.3mm",
            "snap street",
            "pocket camera",
            "zone focus",
            "gr iii",
        ],
    ),
    (
        "dji_mavic_4_pro",
        [
            "mavic 4 pro",
            "dji mavic",
            "nadir",
            "aerial geometry",
            "drone nadir",
            "top-down aerial",
        ],
    ),
    (
        "mamiya_rz67",
        [
            "mamiya rz67",
            "rz67",
            "kino flo",
            "twin kino flo",
            "character portrait",
            "140mm macro",
        ],
    ),
    (
        "polaroid_20x24",
        [
            "polaroid 20x24",
            "20x24",
            "giant instant",
            "polacolor",
            "life-size portrait",
            "contact-scale",
        ],
    ),
    (
        "canon_powershot_g7x_iii",
        [
            "canon powershot g7 x mark iii",
            "canon powershot g7x mark iii",
            "canon powershot g7x iii",
            "powershot g7 x mark iii",
            "powershot g7x mark iii",
            "powershot g7x iii",
            "canon g7x mark iii",
            "canon g7x iii",
            "canon g7 x iii",
            "g7x mark iii",
            "g7 x mark iii",
            "g7x iii",
            "g7xiii",
            "g7x3",
            "g7x",
            "powershot g7x",
            "vlog compact",
            "snapshot flash compact",
            "1-inch stacked",
            "1.0-type stacked",
        ],
    ),
    (
        "fujifilm_x_e5",
        [
            "fujifilm x-e5",
            "fujifilm xe5",
            "fuji x-e5",
            "fuji xe5",
            "x-e5",
            "xe5",
            "x-e 5",
            "film simulation dial",
            "reala ace street",
            "reala ace",
            "40.2mp aps-c",
            "x-trans 5 hr",
            "xf 27mm",
            "xf 27mm f2.8",
            "best travel camera",
            "travel camera",
            "travel photography",
        ],
    ),
    (
        "nikon_z50_ii",
        [
            "nikon z50 ii",
            "nikon z50 mark ii",
            "nikon z50ii",
            "nikon z 50 ii",
            "z50 ii",
            "z50ii",
            "z50 mark ii",
            "z50m2",
            "picture control button",
            "expeed 7 aps-c",
            "expeed 7 dx",
            "nikkor z dx 24mm",
            "z dx 24mm",
        ],
    ),
    (
        "om_system_om5_ii",
        [
            "om system om-5 mark ii",
            "om system om-5 ii",
            "om system om5 mark ii",
            "om system om5 ii",
            "om system om-5",
            "om system om5",
            "om-5 mark ii",
            "om-5 ii",
            "om5 mark ii",
            "om5 ii",
            "om5ii",
            "om-5",
            "om5",
            "ip53 weather sealed",
            "ip53",
            "7.5-stop sync is",
            "handheld high-res",
            "live nd16",
            "m.zuiko pro",
            "m.zuiko 12-40mm",
        ],
    ),
    (
        "om_system_om3",
        [
            "om system om-3",
            "om system om3",
            "om-3",
            "om3",
            "fomapan 400",
            "fomapan",
            "monochrome profile control",
            "creative dial monochrome",
            "creative dial",
            "m.zuiko 17mm f/1.8 ii",
        ],
    ),
    (
        "panasonic_lumix_g97",
        [
            "panasonic lumix g97",
            "panasonic g97",
            "lumix g97",
            "dc-g97",
            "g97",
            "panasonic dc-g97",
            "v-log l mft",
            "5-axis dual is 2",
            "dual is 2",
            "leica dg 12-60mm",
            "venus engine mft",
        ],
    ),
    (
        "sony_a7c_ii",
        [
            "sony alpha 7c ii",
            "sony a7c ii",
            "sony a7c mark ii",
            "sony a7cii",
            "alpha 7c ii",
            "a7c ii",
            "a7cii",
            "a7c mark ii",
            "a7cm2",
            "ilce-7cm2",
            "compact full frame",
            "compact full-frame",
            "fe 40mm f2.5",
            "fe 40mm f/2.5",
        ],
    ),
    (
        "nikon_d850",
        [
            "nikon d850",
            "d850",
            "best dslr overall",
            "best dslr",
            "45.7mp dslr",
            "base iso 64 dslr",
            "iso 64 dslr",
            "af-s nikkor 105mm f/1.4e",
            "105mm f/1.4e",
            "multi-cam 20k",
            "olpf-less full-frame dslr",
        ],
    ),
    (
        "nikon_d500",
        [
            "nikon d500",
            "d500",
            "best dslr for sports and action",
            "dx sports dslr",
            "af-s nikkor 500mm f/5.6e pf",
            "500mm pf",
            "af-s dx 16-80mm",
        ],
    ),
    (
        "nikon_d780",
        [
            "nikon d780",
            "d780",
            "best full-frame dslr for enthusiasts",
            "900s shutter",
            "af-s nikkor 24-120mm",
        ],
    ),
    (
        "nikon_d3500",
        [
            "nikon d3500",
            "d3500",
            "best beginner dslr",
            "af-s dx nikkor 35mm f/1.8g",
            "af-p dx 18-55mm",
        ],
    ),
    (
        "canon_eos_5d_iv",
        [
            "canon eos 5d mark iv",
            "canon eos 5d iv",
            "canon 5d mark iv",
            "canon 5d iv",
            "eos 5d mark iv",
            "5d mark iv",
            "5d iv",
            "5div",
            "5d4",
            "best professional dslr",
            "dual pixel raw dslr",
            "ef 85mm f/1.4l",
        ],
    ),
    (
        "canon_eos_5d_iii",
        [
            "canon eos 5d mark iii",
            "canon eos 5d iii",
            "canon 5d mark iii",
            "canon 5d iii",
            "eos 5d mark iii",
            "5d mark iii",
            "5d iii",
            "5diii",
            "5d3",
            "best cheap dslr",
            "ef 50mm f/1.2l",
            "ef 85mm f/1.2l ii",
        ],
    ),
    (
        "canon_eos_90d",
        [
            "canon eos 90d",
            "canon 90d",
            "eos 90d",
            "90d",
            "best dslr for enthusiasts",
            "32.5mp aps-c dslr",
            "ef-s 17-55mm f/2.8",
        ],
    ),
    (
        "canon_eos_850d",
        [
            "canon eos 850d",
            "canon 850d",
            "eos 850d",
            "850d",
            "canon eos rebel t8i",
            "canon rebel t8i",
            "rebel t8i",
            "t8i",
            "best dslr for travel",
            "ef-s 18-135mm",
        ],
    ),
    (
        "canon_eos_250d",
        [
            "canon eos 250d",
            "canon 250d",
            "eos 250d",
            "250d",
            "canon eos rebel sl3",
            "canon rebel sl3",
            "rebel sl3",
            "sl3 dslr",
            "best lightweight dslr",
            "ef 50mm f/1.8 stm",
        ],
    ),
    (
        "pentax_k1_ii",
        [
            "pentax k-1 mark ii",
            "pentax k-1 ii",
            "pentax k1 mark ii",
            "pentax k1 ii",
            "pentax k-1",
            "pentax k1",
            "k-1 mark ii",
            "k1 mark ii",
            "k-1 ii",
            "k1 ii",
            "best value full-frame dslr",
            "pixel shift resolution ii",
            "astrotracer",
            "hd pentax-d fa* 50mm",
            "fa 77mm f/1.8 limited",
        ],
    ),
    (
        "sony_fx5",
        [
            "sony fx5",
            "ilme-fx5",
            "ilme fx5",
            "fx5",
            "5k open gate",
            "triple base iso",
            "734-gram",
        ],
    ),
    (
        "sony_fx3",
        [
            "sony fx3",
            "ilme-fx3",
            "ilme fx3",
            "fx3",
            "fx3a",
            "sony x3",
        ],
    ),
    (
        "sony_fx6",
        [
            "sony fx6",
            "ilme-fx6",
            "ilme fx6",
            "fx6",
            "electronic variable nd",
            "run-and-gun variable nd",
        ],
    ),
    (
        "sony_fx9",
        [
            "sony fx9",
            "pxw-fx9",
            "pxw fx9",
            "fx9",
            "6k oversampled cinema",
            "6k oversampled",
            "xdca-fx9",
        ],
    ),
    (
        "sony_burano",
        [
            "sony burano",
            "mpc-2610",
            "burano",
            "pl-mount ibis",
            "8.6k x-ocn",
        ],
    ),
    (
        "sony_venice",
        [
            "sony venice 6k",
            "sony venice",
            "mpc-3610",
            "dual base iso 500",
            "venice 1",
        ],
    ),
    (
        "sony_a6700",
        [
            "sony a6700",
            "sony alpha 6700",
            "ilce-6700",
            "ilce 6700",
            "a6700",
            "sigma 18-50mm f/2.8 dc dn",
        ],
    ),
    (
        "sony_fx30",
        [
            "sony fx30",
            "ilme-fx30",
            "ilme fx30",
            "fx30",
            "super 35 cinema line",
        ],
    ),
    (
        "sony_a9_iii",
        [
            "sony a9 iii",
            "sony alpha 9 iii",
            "ilce-9m3",
            "a9 iii",
            "a9iii",
            "global shutter",
            "1/80,000",
        ],
    ),
    (
        "sony_a7_v",
        [
            "sony a7 v",
            "sony alpha 7 v",
            "ilce-7m5",
            "a7 v",
            "a7v",
            "partially-stacked sony",
        ],
    ),
    (
        "sony_a7cr",
        [
            "sony a7cr",
            "sony alpha 7cr",
            "ilce-7cr",
            "a7cr",
            "a7c r",
        ],
    ),
    (
        "canon_eos_r7",
        [
            "canon eos r7",
            "canon r7",
            "eos r7",
            "r7",
            "rf-s",
            "32.5mp aps-c rf",
        ],
    ),
    (
        "canon_eos_r3",
        [
            "canon eos r3",
            "canon r3",
            "eos r3",
            "r3",
            "eye control af",
        ],
    ),
    (
        "canon_eos_r5_c",
        [
            "canon eos r5 c",
            "canon r5 c",
            "canon r5c",
            "eos r5c",
            "r5 c",
            "r5c",
        ],
    ),
    (
        "canon_eos_c80",
        [
            "canon eos c80",
            "canon c80",
            "eos c80",
            "c80",
            "triple base iso canon",
        ],
    ),
    (
        "nikon_z8",
        [
            "nikon z8",
            "nikon z 8",
            "z 8",
            "z8",
            "8.3k n-raw",
        ],
    ),
    (
        "nikon_z6_iii",
        [
            "nikon z6 iii",
            "nikon z 6 iii",
            "nikon z6iii",
            "z6 iii",
            "z 6 iii",
            "z6iii",
            "4000-nit evf",
        ],
    ),
    (
        "nikon_zf",
        [
            "nikon zf",
            "nikon z f",
            "z f",
            "nikon heritage mirrorless",
        ],
    ),
]


def auto_select_profile(scene: Union[str, SceneInput]) -> str:
    """Intelligently route a scene description or SceneInput to the optimal camera profile."""
    if isinstance(scene, SceneInput):
        if scene.reference and scene.reference.mode == ReferenceMode.DEPIXELATE_GFX100RF:
            return "fujifilm_gfx100rf"
        if scene.reference and scene.reference.mode == ReferenceMode.DEPIXELATE_V2:
            if scene.is_monochrome:
                return "leica_q3_monochrom"
            if scene.content_type and scene.content_type.is_flat_reproduction:
                return "sony_a7rv"
            return "sony_a7rv"
        if scene.has_depixelate_v2:
            if scene.is_monochrome:
                return "leica_q3_monochrom"
            if scene.content_type and scene.content_type.is_flat_reproduction:
                return "sony_a7rv"
            return "sony_a7rv"
        if scene.reference and scene.reference.mode == ReferenceMode.PRODUCT_LOCK:
            return "phase_one_iq4"
        if scene.is_anamorphic:
            return "arri_alexa_35"
        if scene.has_product_lock:
            return "phase_one_iq4"
        text = f"{scene.subject} {scene.framing or ''} {scene.environment or ''} {scene.mood or ''} {scene.camera_angle or ''} {scene.crowd_action or ''} {scene.sku_color or ''} {scene.cap_geometry or ''}".lower()
    else:
        text = str(scene).lower()

    explicit_cinema_models = {
        "sony venice 2",
        "sony venice",
        "sony venice 6k",
        "mpc-3610",
        "sony burano",
        "mpc-2610",
        "burano",
        "sony fx9",
        "pxw-fx9",
        "pxw fx9",
        "fx9",
        "sony fx6",
        "ilme-fx6",
        "ilme fx6",
        "fx6",
        "sony fx5",
        "ilme-fx5",
        "ilme fx5",
        "fx5",
        "sony fx3",
        "ilme-fx3",
        "ilme fx3",
        "fx3",
        "fx3a",
        "sony x3",
        "leica m-a hammertone",
        "leica m-a",
        "m-a hammertone",
        "hammertone m-a",
        "leica m11-p hammertone",
        "leica m11-p",
        "leica m-11p",
        "leica m-11-p",
        "m11-p",
        "m-11p",
        "m-11 p",
        "sony a6700",
        "sony alpha 6700",
        "ilce-6700",
        "a6700",
        "sony fx30",
        "ilme-fx30",
        "fx30",
        "sony a9 iii",
        "sony alpha 9 iii",
        "ilce-9m3",
        "a9 iii",
        "sony a7 v",
        "sony alpha 7 v",
        "ilce-7m5",
        "a7 v",
        "sony a7cr",
        "sony alpha 7cr",
        "ilce-7cr",
        "a7cr",
        "canon eos r7",
        "canon r7",
        "eos r7",
        "canon eos r3",
        "canon r3",
        "eos r3",
        "canon eos r5 c",
        "canon r5 c",
        "canon r5c",
        "eos r5c",
        "canon eos c80",
        "canon c80",
        "eos c80",
        "nikon z8",
        "nikon z 8",
        "nikon z6 iii",
        "nikon z 6 iii",
        "z6 iii",
        "nikon zf",
        "nikon z f",
        "om system om-3",
        "om system om3",
        "om-3",
        "om3",
        "fomapan 400",
        "monochrome profile control",
        "leica q3 43 monochrom",
        "q3 43 monochrom",
        "leica q3 43",
        "q3 43",
        "apo-summicron 43mm",
        "43mm f/2",
        "43mm f2",
    }

    best_profile: Optional[str] = None
    longest_match_len = 0

    for profile_id, keywords in CAMERA_ROUTER_RULES:
        for kw in keywords:
            pattern = r"(?<!\w)" + re.escape(kw) + r"(?!\w)"
            if re.search(pattern, text):
                weight = len(kw) + (20 if kw in explicit_cinema_models else 0)
                if weight > longest_match_len:
                    longest_match_len = weight
                    best_profile = profile_id

    if best_profile:
        return best_profile

    # Default fallback to flagship 150MP Trichromatic medium format reference
    return "phase_one_iq4"


# Built-in Phase One IQ4 profile fallback to ensure zero runtime file lookup issues
PHASE_ONE_IQ4_DEFAULT = CameraProfile(
    profile_id="phase_one_iq4",
    title="CAMERA MODULE A — Phase One Maximum Resolving Authority",
    schema_version="2.0",
    purpose="Maximum-fidelity full-body and three-quarter portrait rendering emphasizing resolving power, dimensional skin, individual hair definition, textile structure, deep tonal separation, and controlled studio precision.",
    sensor_and_optics=SensorOptics(
        camera_system="Phase One XF IQ4 150MP",
        sensor_type="53.4 x 40.0mm BSI CMOS medium format (151 MP, 14204 x 10652, 3.76 µm pixel pitch)",
        sensor_dimensions="53.4x40.0mm medium-format sensor",
        full_frame_equivalent="~68mm full-frame equivalent normal portrait perspective",
        lens="Schneider Kreuznach 110mm LS f/2.8 Blue Ring",
        aperture_sweet_spot="f/8",
        iso_base="ISO 50 base sensor sensitivity (16-bit Opticolor+)",
        dynamic_range="16-bit Opticolor+ tonal range with 15 f-stops dynamic latitude",
        shutter="Leaf shutter with 1/1600s high-speed flash sync",
    ),
    lighting_and_exposure=LightingSetup(
        primary_lighting="High-quality studio strobe, 1/1600s leaf shutter sync, ISO 50 quality baseline, 16-bit Opticolor+",
        light_transport="Key light 35-45 degrees off camera axis, minimal controlled fill, black foam-core negative fill for dimensional modeling, subtle edge rim separation, defined photographic light preserving smooth highlight transitions on skin",
    ),
    micro_detail_and_physics=MicroPhysics(
        surface_rendering=[
            "Natural epidermal skin texture with resolved pores, fine vellus hair, and accurate subsurface scattering without artificial blur or waxy specularities",
            "Extremely high native-looking information density without digital oversharpening; strong but natural microcontrast emerging from local tonal separation rather than halos",
            "Dimensional rendering with authentic pores, fine facial hair, beard texture, wrinkles, folds, freckles, age spots, and subtle skin variation only where optically plausible",
            "Resolve individual hair strands, overlapping strand groups, roots, flyaways, specular variation, and natural density without wire-like sharpening",
            "Highest local precision at iris, eyelashes, wetline, catchlight boundaries, and natural scleral texture; preserve fabric weave, stitching, seams, fibers, embroidery, leather grain, and metallic reflectance",
        ],
        depth_and_optics=[
            "Natural medium-format perspective generated through realistic camera distance; optically progressive depth transition with zero segmentation-mask blur",
            "Believable optical defocus with continuous transitions and structurally believable highlights; crisp subject edges without cutout halos",
            "Essentially zero chromatic aberration and zero wide-angle body distortion, oversized hands, oversized feet, stretched limbs, or receding head proportions",
        ],
    ),
    negative_embeddings=NegativeShield(
        render_defects=[
            "CGI",
            "3D render",
            "illustration",
            "digital oversharpening",
            "digital sharpening halos",
            "white edge halos",
            "chromatic aberration",
            "denoise smearing",
            "compression artifacts",
            "AI swirls",
            "wire-like hair sharpening",
        ],
        skin_and_lighting_drift=[
            "pore stamping",
            "engraved skin",
            "metallic skin",
            "worm-like microtexture",
            "lace-like skin patterns",
            "synthetic repetitive pores",
            "over-sharpened wrinkles",
            "plastic smoothing",
            "HDR skin",
            "wax skin",
            "hyper-HDR",
            "fake depth blur",
            "invented microdetail",
            "airbrushed skin",
            "computational bokeh",
            "beauty filter glow",
            "blown highlights",
            "crushed shadows",
        ],
        anatomical_drift=[
            "beautification drift",
            "body slimming unless requested",
            "body enlargement unless requested",
            "age reduction",
            "face redesign",
            "AI-perfect symmetry",
            "mutated hands",
            "extra digits",
            "fused limbs",
            "asymmetrical pupil dilation",
            "deformed facial features",
            "wide-angle body distortion",
            "oversized hands",
            "oversized feet",
            "stretched limbs",
        ],
    ),
    execution_directive="Enforce Phase One XF + IQ4 150MP maximum resolving authority with Schneider Kreuznach 110mm LS f/2.8 Blue Ring at f/8, ISO 50. The image should feel as though enormous resolving power existed at capture, not as though a lower-resolution image was sharpened afterward. Human skin realism overrides perceived resolution; skin remains softer than eyelashes, iris, hair strands, and textiles.",
)


def load_profile(
    name_or_path: str = "phase_one_iq4",
    scene: Optional[Union[str, SceneInput]] = None,
) -> CameraProfile:
    """Load a CameraProfile from an ID, profile name, direct filepath, or 'auto'.

    Args:
        name_or_path: 'auto', 'phase_one_iq4', path to JSON file, or filename in profiles directory.
        scene: Optional scene context used to intelligently select the camera when name_or_path is 'auto'.

    Returns:
        CameraProfile instance.
    """
    if name_or_path == "auto":
        target_id = auto_select_profile(scene) if scene else "phase_one_iq4"
        return load_profile(target_id)

    PROFILE_ALIASES = {
        "module_a": "phase_one_iq4",
        "module_b": "hasselblad_x2d_ii_100c",
        "module_c": "fujifilm_gfx100ii",
        "phase_one": "phase_one_iq4",
        "phase_one_iq4": "phase_one_iq4",
        "phase_one_150mp": "phase_one_iq4",
        "iq4": "phase_one_iq4",
        "iq4_150mp": "phase_one_iq4",
        "hasselblad_x2d": "hasselblad_x2d_ii_100c",
        "hasselblad_x2d_100c": "hasselblad_x2d_ii_100c",
        "x2d": "hasselblad_x2d_ii_100c",
        "x2d_ii": "hasselblad_x2d_ii_100c",
        "fujifilm_gfx100ii": "fujifilm_gfx100ii",
        "gfx100ii": "fujifilm_gfx100ii",
        "gfx_100ii": "fujifilm_gfx100ii",
        "gfx100_ii": "fujifilm_gfx100ii",
        "leica_sl3": "leica_sl3_p",
        "sl3": "leica_sl3_p",
        "leica_sl3_p": "leica_sl3_p",
        "leica_m11": "leica_m11",
        "m11": "leica_m11",
        "leica_ma_hammertone": "leica_ma_hammertone",
        "leica_ma": "leica_ma_hammertone",
        "leica_m_a": "leica_ma_hammertone",
        "m_a": "leica_ma_hammertone",
        "ma_hammertone": "leica_ma_hammertone",
        "hammertone_ma": "leica_ma_hammertone",
        "leica_m11p_hammertone": "leica_m11p_hammertone",
        "leica_m11p": "leica_m11p_hammertone",
        "leica_m11_p": "leica_m11p_hammertone",
        "leica_m_11p": "leica_m11p_hammertone",
        "leica_m_11_p": "leica_m11p_hammertone",
        "m11p": "leica_m11p_hammertone",
        "m11_p": "leica_m11p_hammertone",
        "m_11p": "leica_m11p_hammertone",
        "m_11_p": "leica_m11p_hammertone",
        "hammertone_m11p": "leica_m11p_hammertone",
        "sony_alpha_7r_vi": "sony_a7r_vi",
        "sony_a7r_vi": "sony_a7r_vi",
        "sony_a7rvi": "sony_a7r_vi",
        "sony_a7r_6": "sony_a7r_vi",
        "sony_a7r6": "sony_a7r_vi",
        "alpha_7r_vi": "sony_a7r_vi",
        "a7r_vi": "sony_a7r_vi",
        "a7rvi": "sony_a7r_vi",
        "a7r6": "sony_a7r_vi",
        "ilce_7rm6": "sony_a7r_vi",
        "7rm6": "sony_a7r_vi",
        "sony_alpha_7r_v": "sony_a7rv",
        "sony_a7r_v": "sony_a7rv",
        "sony_a7r5": "sony_a7rv",
        "a7rv": "sony_a7rv",
        "a7r5": "sony_a7rv",
        "sony_a7rv": "sony_a7rv",
        "sony_a1": "sony_a1_ii",
        "sony_a1_ii": "sony_a1_ii",
        "a1_ii": "sony_a1_ii",
        "a1m2": "sony_a1_ii",
        "leica_q3_43_monochrom": "leica_q3_43_monochrom",
        "leica_q3_43": "leica_q3_43_monochrom",
        "q3_43_monochrom": "leica_q3_43_monochrom",
        "q3_43": "leica_q3_43_monochrom",
        "q343": "leica_q3_43_monochrom",
        "q343m": "leica_q3_43_monochrom",
        "leica_q3_monochrom": "leica_q3_monochrom",
        "leica_q3": "leica_q3_monochrom",
        "q3_monochrom": "leica_q3_monochrom",
        "q3m": "leica_q3_monochrom",
        "q3": "leica_q3_monochrom",
        "imax": "imax_msm_9802",
        "imax_65mm": "imax_msm_9802",
        "imax_9802": "imax_msm_9802",
        "imax_msm": "imax_msm_9802",
        "alexa_265": "arri_alexa_265",
        "arri_265": "arri_alexa_265",
        "alexa265": "arri_alexa_265",
        "fm2": "nikon_fm2",
        "nikon_fm_2": "nikon_fm2",
        "c645": "contax_645",
        "contax645": "contax_645",
        "xpan": "hasselblad_xpan",
        "hasselblad_panoramic": "hasselblad_xpan",
        "deardorff": "deardorff_8x10",
        "deardorff8x10": "deardorff_8x10",
        "wet_plate": "antique_view_8x10",
        "wet_plate_8x10": "antique_view_8x10",
        "antique_view": "antique_view_8x10",
        "antique_view_camera": "antique_view_8x10",
        "t2": "contax_t2",
        "contaxt2": "contax_t2",
        "gr_iv": "ricoh_gr_iv",
        "griv": "ricoh_gr_iv",
        "gr4": "ricoh_gr_iv",
        "ricoh_gr": "ricoh_gr_iv",
        "mavic_4_pro": "dji_mavic_4_pro",
        "dji_mavic": "dji_mavic_4_pro",
        "mavic": "dji_mavic_4_pro",
        "rz67": "mamiya_rz67",
        "mamiya_rz_67": "mamiya_rz67",
        "polaroid_20x24": "polaroid_20x24",
        "polaroid_20_24": "polaroid_20x24",
        "polaroid20x24": "polaroid_20x24",
        "canon_eos_r5_ii": "canon_eos_r5_ii",
        "canon_eos_r5_mark_ii": "canon_eos_r5_ii",
        "canon_r5_ii": "canon_eos_r5_ii",
        "canon_r5_mark_ii": "canon_eos_r5_ii",
        "eos_r5_ii": "canon_eos_r5_ii",
        "eos_r5_mark_ii": "canon_eos_r5_ii",
        "r5_ii": "canon_eos_r5_ii",
        "r5ii": "canon_eos_r5_ii",
        "r5_mark_ii": "canon_eos_r5_ii",
        "canon_eos_r6_iii": "canon_eos_r6_iii",
        "canon_eos_r6_mark_iii": "canon_eos_r6_iii",
        "canon_r6_iii": "canon_eos_r6_iii",
        "canon_r6_mark_iii": "canon_eos_r6_iii",
        "eos_r6_iii": "canon_eos_r6_iii",
        "eos_r6_mark_iii": "canon_eos_r6_iii",
        "r6_iii": "canon_eos_r6_iii",
        "r6iii": "canon_eos_r6_iii",
        "r6_mark_iii": "canon_eos_r6_iii",
        "nikon_z5_ii": "nikon_z5_ii",
        "nikon_z5_mark_ii": "nikon_z5_ii",
        "nikon_z_5_ii": "nikon_z5_ii",
        "nikon_z5ii": "nikon_z5_ii",
        "nikon_z5": "nikon_z5_ii",
        "z5_ii": "nikon_z5_ii",
        "z5ii": "nikon_z5_ii",
        "z5": "nikon_z5_ii",
        "canon_powershot_g7x_iii": "canon_powershot_g7x_iii",
        "canon_powershot_g7_x_mark_iii": "canon_powershot_g7x_iii",
        "canon_powershot_g7x_mark_iii": "canon_powershot_g7x_iii",
        "powershot_g7x_iii": "canon_powershot_g7x_iii",
        "powershot_g7_x_mark_iii": "canon_powershot_g7x_iii",
        "powershot_g7x_mark_iii": "canon_powershot_g7x_iii",
        "canon_g7x_iii": "canon_powershot_g7x_iii",
        "canon_g7x_mark_iii": "canon_powershot_g7x_iii",
        "canon_g7_x_iii": "canon_powershot_g7x_iii",
        "canon_g7_x_mark_iii": "canon_powershot_g7x_iii",
        "g7x_iii": "canon_powershot_g7x_iii",
        "g7x_mark_iii": "canon_powershot_g7x_iii",
        "g7_x_mark_iii": "canon_powershot_g7x_iii",
        "g7xiii": "canon_powershot_g7x_iii",
        "g7x3": "canon_powershot_g7x_iii",
        "g7x": "canon_powershot_g7x_iii",
        "powershot_g7x": "canon_powershot_g7x_iii",
        "fujifilm_x_e5": "fujifilm_x_e5",
        "fujifilm_xe5": "fujifilm_x_e5",
        "fuji_x_e5": "fujifilm_x_e5",
        "fuji_xe5": "fujifilm_x_e5",
        "x_e5": "fujifilm_x_e5",
        "xe5": "fujifilm_x_e5",
        "x_e_5": "fujifilm_x_e5",
        "nikon_z50_ii": "nikon_z50_ii",
        "nikon_z50_mark_ii": "nikon_z50_ii",
        "nikon_z_50_ii": "nikon_z50_ii",
        "nikon_z50ii": "nikon_z50_ii",
        "nikon_z50": "nikon_z50_ii",
        "z50_ii": "nikon_z50_ii",
        "z50ii": "nikon_z50_ii",
        "z50_mark_ii": "nikon_z50_ii",
        "z50m2": "nikon_z50_ii",
        "z50": "nikon_z50_ii",
        "om_system_om_5_mark_ii": "om_system_om5_ii",
        "om_system_om_5_ii": "om_system_om5_ii",
        "om_system_om5_mark_ii": "om_system_om5_ii",
        "om_system_om5_ii": "om_system_om5_ii",
        "om_system_om_5": "om_system_om5_ii",
        "om_system_om5": "om_system_om5_ii",
        "om_5_mark_ii": "om_system_om5_ii",
        "om_5_ii": "om_system_om5_ii",
        "om5_mark_ii": "om_system_om5_ii",
        "om5_ii": "om_system_om5_ii",
        "om5ii": "om_system_om5_ii",
        "om_5": "om_system_om5_ii",
        "om5": "om_system_om5_ii",
        "olympus_om5": "om_system_om5_ii",
        "olympus_om_5": "om_system_om5_ii",
        "om_system_om3": "om_system_om3",
        "om_system_om_3": "om_system_om3",
        "om_3": "om_system_om3",
        "om3": "om_system_om3",
        "olympus_om3": "om_system_om3",
        "olympus_om_3": "om_system_om3",
        "panasonic_lumix_g97": "panasonic_lumix_g97",
        "panasonic_g97": "panasonic_lumix_g97",
        "lumix_g97": "panasonic_lumix_g97",
        "dc_g97": "panasonic_lumix_g97",
        "dcg97": "panasonic_lumix_g97",
        "g97": "panasonic_lumix_g97",
        "sony_alpha_7c_ii": "sony_a7c_ii",
        "sony_a7c_ii": "sony_a7c_ii",
        "sony_a7c_mark_ii": "sony_a7c_ii",
        "sony_a7cii": "sony_a7c_ii",
        "alpha_7c_ii": "sony_a7c_ii",
        "a7c_ii": "sony_a7c_ii",
        "a7cii": "sony_a7c_ii",
        "a7c_mark_ii": "sony_a7c_ii",
        "a7cm2": "sony_a7c_ii",
        "ilce_7cm2": "sony_a7c_ii",
        "nikon_d850": "nikon_d850",
        "d850": "nikon_d850",
        "nikon_d_850": "nikon_d850",
        "nikon_d500": "nikon_d500",
        "d500": "nikon_d500",
        "nikon_d_500": "nikon_d500",
        "nikon_d780": "nikon_d780",
        "d780": "nikon_d780",
        "nikon_d_780": "nikon_d780",
        "nikon_d3500": "nikon_d3500",
        "d3500": "nikon_d3500",
        "nikon_d_3500": "nikon_d3500",
        "canon_eos_5d_iv": "canon_eos_5d_iv",
        "canon_eos_5d_mark_iv": "canon_eos_5d_iv",
        "canon_5d_mark_iv": "canon_eos_5d_iv",
        "canon_5d_iv": "canon_eos_5d_iv",
        "eos_5d_mark_iv": "canon_eos_5d_iv",
        "eos_5d_iv": "canon_eos_5d_iv",
        "5d_mark_iv": "canon_eos_5d_iv",
        "5d_iv": "canon_eos_5d_iv",
        "5div": "canon_eos_5d_iv",
        "5d4": "canon_eos_5d_iv",
        "canon_5d4": "canon_eos_5d_iv",
        "canon_eos_5d_iii": "canon_eos_5d_iii",
        "canon_eos_5d_mark_iii": "canon_eos_5d_iii",
        "canon_5d_mark_iii": "canon_eos_5d_iii",
        "canon_5d_iii": "canon_eos_5d_iii",
        "eos_5d_mark_iii": "canon_eos_5d_iii",
        "eos_5d_iii": "canon_eos_5d_iii",
        "5d_mark_iii": "canon_eos_5d_iii",
        "5d_iii": "canon_eos_5d_iii",
        "5diii": "canon_eos_5d_iii",
        "5d3": "canon_eos_5d_iii",
        "canon_5d3": "canon_eos_5d_iii",
        "canon_eos_90d": "canon_eos_90d",
        "canon_90d": "canon_eos_90d",
        "eos_90d": "canon_eos_90d",
        "90d": "canon_eos_90d",
        "canon_eos_850d": "canon_eos_850d",
        "canon_850d": "canon_eos_850d",
        "eos_850d": "canon_eos_850d",
        "850d": "canon_eos_850d",
        "canon_eos_rebel_t8i": "canon_eos_850d",
        "canon_rebel_t8i": "canon_eos_850d",
        "eos_rebel_t8i": "canon_eos_850d",
        "rebel_t8i": "canon_eos_850d",
        "t8i": "canon_eos_850d",
        "canon_eos_250d": "canon_eos_250d",
        "canon_250d": "canon_eos_250d",
        "eos_250d": "canon_eos_250d",
        "250d": "canon_eos_250d",
        "canon_eos_rebel_sl3": "canon_eos_250d",
        "canon_rebel_sl3": "canon_eos_250d",
        "eos_rebel_sl3": "canon_eos_250d",
        "rebel_sl3": "canon_eos_250d",
        "pentax_k1_ii": "pentax_k1_ii",
        "pentax_k_1_mark_ii": "pentax_k1_ii",
        "pentax_k1_mark_ii": "pentax_k1_ii",
        "pentax_k_1_ii": "pentax_k1_ii",
        "pentax_k_1": "pentax_k1_ii",
        "pentax_k1": "pentax_k1_ii",
        "k_1_mark_ii": "pentax_k1_ii",
        "k1_mark_ii": "pentax_k1_ii",
        "k_1_ii": "pentax_k1_ii",
        "k1_ii": "pentax_k1_ii",
        "k1ii": "pentax_k1_ii",
        "sony_fx5": "sony_fx5",
        "ilme_fx5": "sony_fx5",
        "fx5": "sony_fx5",
        "sony_fx3": "sony_fx3",
        "ilme_fx3": "sony_fx3",
        "fx3": "sony_fx3",
        "fx3a": "sony_fx3",
        "sony_x3": "sony_fx3",
        "x3": "sony_fx3",
        "sony_fx6": "sony_fx6",
        "ilme_fx6": "sony_fx6",
        "fx6": "sony_fx6",
        "sony_fx9": "sony_fx9",
        "pxw_fx9": "sony_fx9",
        "fx9": "sony_fx9",
        "sony_burano": "sony_burano",
        "burano": "sony_burano",
        "mpc_2610": "sony_burano",
        "sony_venice": "sony_venice",
        "venice": "sony_venice",
        "venice_1": "sony_venice",
        "mpc_3610": "sony_venice",
        "sony_a6700": "sony_a6700",
        "sony_alpha_6700": "sony_a6700",
        "ilce_6700": "sony_a6700",
        "a6700": "sony_a6700",
        "sony_fx30": "sony_fx30",
        "ilme_fx30": "sony_fx30",
        "fx30": "sony_fx30",
        "sony_a9_iii": "sony_a9_iii",
        "sony_alpha_9_iii": "sony_a9_iii",
        "ilce_9m3": "sony_a9_iii",
        "a9_iii": "sony_a9_iii",
        "a9iii": "sony_a9_iii",
        "sony_a7_v": "sony_a7_v",
        "sony_alpha_7_v": "sony_a7_v",
        "ilce_7m5": "sony_a7_v",
        "a7_v": "sony_a7_v",
        "a7v": "sony_a7_v",
        "sony_a7cr": "sony_a7cr",
        "sony_alpha_7cr": "sony_a7cr",
        "ilce_7cr": "sony_a7cr",
        "a7cr": "sony_a7cr",
        "canon_eos_r7": "canon_eos_r7",
        "canon_r7": "canon_eos_r7",
        "eos_r7": "canon_eos_r7",
        "r7": "canon_eos_r7",
        "canon_eos_r3": "canon_eos_r3",
        "canon_r3": "canon_eos_r3",
        "eos_r3": "canon_eos_r3",
        "r3": "canon_eos_r3",
        "canon_eos_r5_c": "canon_eos_r5_c",
        "canon_eos_r5c": "canon_eos_r5_c",
        "canon_r5_c": "canon_eos_r5_c",
        "canon_r5c": "canon_eos_r5_c",
        "eos_r5c": "canon_eos_r5_c",
        "r5_c": "canon_eos_r5_c",
        "r5c": "canon_eos_r5_c",
        "canon_eos_c80": "canon_eos_c80",
        "canon_c80": "canon_eos_c80",
        "eos_c80": "canon_eos_c80",
        "c80": "canon_eos_c80",
        "nikon_z8": "nikon_z8",
        "nikon_z_8": "nikon_z8",
        "z8": "nikon_z8",
        "z_8": "nikon_z8",
        "nikon_z6_iii": "nikon_z6_iii",
        "nikon_z_6_iii": "nikon_z6_iii",
        "nikon_z6iii": "nikon_z6_iii",
        "z6_iii": "nikon_z6_iii",
        "z6iii": "nikon_z6_iii",
        "nikon_zf": "nikon_zf",
        "nikon_z_f": "nikon_zf",
        "zf": "nikon_zf",
        "z_f": "nikon_zf",
    }
    normalized_key = name_or_path.strip().lower().replace("-", "_").replace(" ", "_")
    target_name = PROFILE_ALIASES.get(normalized_key, name_or_path)

    # 1. Direct path check
    direct_path = Path(target_name)
    if direct_path.is_file():
        with open(direct_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return CameraProfile.from_dict(data)

    # 2. Check in standard or package profiles directory
    for pdir in (DEFAULT_PROFILES_DIR, PACKAGE_PROFILES_DIR):
        candidate = pdir / f"{target_name}.json"
        if candidate.is_file():
            with open(candidate, "r", encoding="utf-8") as f:
                data = json.load(f)
            return CameraProfile.from_dict(data)

    # 3. Check for home directory CAMERA_PHASE_ONE.json if requested
    home_candidate = Path.home() / "CAMERA_PHASE_ONE.json"
    if (
        name_or_path in ("phase_one_iq4", "phase_one", "default")
        and home_candidate.is_file()
    ):
        with open(home_candidate, "r", encoding="utf-8") as f:
            data = json.load(f)
        data.setdefault("profile_id", "phase_one_iq4")
        return CameraProfile.from_dict(data)

    # 4. Fallback to bundled constant
    if name_or_path in ("phase_one_iq4", "phase_one", "default"):
        return copy.deepcopy(PHASE_ONE_IQ4_DEFAULT)

    raise FileNotFoundError(
        f"Could not resolve camera profile: '{name_or_path}'. "
        f"Checked direct path '{direct_path}' and profiles dir '{DEFAULT_PROFILES_DIR}'."
    )


def apply_overrides(profile: CameraProfile, scene: SceneInput) -> CameraProfile:
    """Return a new CameraProfile with optical overrides from the SceneInput applied."""
    p = copy.deepcopy(profile)

    # Lighting preset application
    if scene.lighting_preset:
        preset = LightingPreset.from_str(scene.lighting_preset)
        if preset and preset in LIGHTING_PRESET_DESCRIPTIONS:
            primary, transport = LIGHTING_PRESET_DESCRIPTIONS[preset]
            if not scene.lighting:
                p.lighting_and_exposure.primary_lighting = primary
            p.lighting_and_exposure.light_transport = f"{transport}, {p.lighting_and_exposure.light_transport}"

    # Capture mode application
    if scene.capture_mode:
        cm = CaptureMode.from_str(scene.capture_mode)
        if cm and cm in CAPTURE_MODE_DIRECTIVES:
            directive = CAPTURE_MODE_DIRECTIVES[cm]
            p.micro_detail_and_physics.surface_rendering.insert(0, directive)

    if scene.aperture:
        p.sensor_and_optics.aperture_sweet_spot = scene.aperture
    if scene.lens:
        p.sensor_and_optics.lens = scene.lens
    if scene.lighting:
        p.lighting_and_exposure.primary_lighting = scene.lighting
    if scene.shutter_speed:
        p.sensor_and_optics.shutter = scene.shutter_speed
    if scene.film_stock:
        p.sensor_and_optics.iso_base = scene.film_stock
    if scene.lighting_modifier:
        p.lighting_and_exposure.light_transport = f"{scene.lighting_modifier}, {p.lighting_and_exposure.light_transport}"

    if scene.custom_negatives:
        p.negative_embeddings.render_defects.extend(scene.custom_negatives)

    if scene.camera_angle:
        p.micro_detail_and_physics.depth_and_optics.insert(0, f"Camera angle: {scene.camera_angle}")

    if scene.crowd_action:
        p.micro_detail_and_physics.surface_rendering.append(f"Crowd action: {scene.crowd_action}")

    if scene.is_monochrome:
        mono_text = "Restrained black-and-white, indie-cinema monochrome, gentle highlight roll-off, clean midtones, no HDR, fine consistent organic film grain"
        if mono_text not in p.sensor_and_optics.dynamic_range:
            p.sensor_and_optics.dynamic_range = f"{p.sensor_and_optics.dynamic_range}, {mono_text}"

    # Anamorphic Cinema Optics & Flare Engine
    if scene.is_anamorphic:
        squeeze_val = scene.anamorphic_squeeze.value if scene.anamorphic_squeeze else "2.0x"
        flare_val = scene.streak_flare.value.replace("_", " ") if scene.streak_flare else "cyan/blue"
        blades_val = scene.iris_blades.value.replace("_", " ") if scene.iris_blades else "14-blade circular"
        if not scene.lens:
            p.sensor_and_optics.lens = (
                f"Cooke Anamorphic /i Full Frame Plus 2x Squeeze ({squeeze_val} cylindrical front element, "
                f"{flare_val} horizontal streak flare, {blades_val} iris)"
            )
        anamorphic_bokeh_directive = (
            f"Cinema anamorphic optical signature: {squeeze_val} squeeze factor rendering 2:1 vertical elliptical oval bokeh discs, "
            f"horizontal {flare_val} streak flares on bright specular light sources, subtle edge astigmatism, gentle anamorphic barrel curvature"
        )
        p.micro_detail_and_physics.depth_and_optics.insert(0, anamorphic_bokeh_directive)

    # Commercial Advertising Suite: Gobo & Grip Modifiers & Lighting Ratios
    if scene.gobo:
        gobo_desc = scene.gobo.value.replace("_", " ")
        gobo_directive = f"Optical gobo projection cookie: {gobo_desc} casting architectural shadow pattern across subject/background with organic edge diffusion"
        p.lighting_and_exposure.light_transport = f"{gobo_directive}, {p.lighting_and_exposure.light_transport}"

    if scene.grip_modifier:
        grip_desc = scene.grip_modifier.value.replace("_", " ")
        p.lighting_and_exposure.light_transport = f"Studio grip: {grip_desc}, {p.lighting_and_exposure.light_transport}"

    if scene.lighting_ratio:
        ratio_desc = f"{scene.lighting_ratio.value} key-to-fill lighting contrast ratio"
        p.lighting_and_exposure.primary_lighting = f"{p.lighting_and_exposure.primary_lighting} ({ratio_desc})"

    # Commercial Advertising Suite: Copy-Space & Ad Safe-Zones
    if scene.has_copy_space:
        if scene.copy_space and scene.copy_space != CopySpace.NONE:
            cs_desc = scene.copy_space.value.replace("_", " ")
            p.micro_detail_and_physics.depth_and_optics.append(
                f"Commercial advertising framing: Asymmetric negative copy-space strictly reserved in {cs_desc} with calm, uncluttered background for brand headline and typography"
            )
        if scene.ad_safe_zone and scene.ad_safe_zone != AdSafeZone.NONE:
            sz_desc = scene.ad_safe_zone.value.replace("_", " ")
            p.micro_detail_and_physics.depth_and_optics.append(
                f"Social advertising safe-zone: Composition strictly formatted for {sz_desc}, keeping all critical subject matter and focal points safely clear of UI overlay zones"
            )

    # Biomechanical Hand & Finger Precision Gate
    if scene.has_hand_lock:
        grip_desc = scene.grip_type.value.replace("_", " ") if scene.grip_type else "ergonomic contact grip"
        details = f" ({scene.hand_details})" if scene.hand_details else ""
        hand_directive = (
            f"Biomechanical 5-Point Hand Precision Gate ({grip_desc}{details}): "
            "5-ray metacarpal architecture with correct anatomical proportions (2:3:4:3.5:2.5 length ratio), "
            "distinct MCP, PIP, and DIP articulation, authentic palmar and digital flexion creases, "
            "natural contact blanching (micro-capillary blood displacement and tissue compression where skin contacts object), "
            "translucent nail beds with visible lunula crescents, authentic cuticles, and natural skin pores on thenar eminence. "
            "Zero missing knuckles, zero fused digits, zero clipping through objects, zero rubber fingers."
        )
        p.micro_detail_and_physics.surface_rendering.insert(0, hand_directive)

    # Body Morphology & Proportional Volume Calibration
    if scene.has_body_morphology:
        regions = scene.body_volume or (", ".join(scene.body_morphology.volume_regions) if scene.body_morphology and scene.body_morphology.volume_regions else "biceps, chest, gut")
        wt = f" (target body mass: {scene.weight_lb} lbs)" if scene.weight_lb else ""
        morph_directive = (
            f"Body Morphology & Proportional Volume Calibration ({regions}{wt}): "
            "Proportional volume scaling strictly anchored to skeletal frame, limb length, and torso width. "
            "Preserve authentic human bilateral asymmetry without mechanical mirroring or cloned forms. "
            "Realistic soft-tissue gravitational physics, seated tissue compression, and continuous anatomical contours into adjacent musculature. "
            "Clothing must conform and stretch naturally over enlarged forms without altered garment structure or broken patterns. "
            "Strict anti-exaggeration lock: Zero extreme bodybuilding, zero balloon muscles, zero impossible insertions."
        )
        p.micro_detail_and_physics.surface_rendering.insert(0, morph_directive)

    # 4D Volumetric & Premium Material Engine
    if scene.has_material_style:
        mat_name = scene.material_style.value.replace("_", " ") if scene.material_style and scene.material_style != MaterialStyle.NONE else "dimensional volumetric finish"
        mat_directive = (
            f"4D Volumetric & Premium Material Engine ({mat_name}): "
            "High-fidelity dimensional volume with clear foreground-background separation, precise contour rim lighting, "
            "controlled specular highlight curvature, and deep tonal separation. "
            "Material response features realistic surface curvature, high micro-contrast, and clean edge definition without cheap plastic appearance or flat CGI shading."
        )
        p.micro_detail_and_physics.surface_rendering.insert(0, mat_directive)

    # Print-Calibrated Prepress & Exhibition Lab Matrix
    if scene.is_print_calibrated:
        paper_name = scene.paper_profile.value.replace("_", " ") if scene.paper_profile and scene.paper_profile != PaperProfile.NONE else (scene.print_spec.paper.value.replace("_", " ") if scene.print_spec and scene.print_spec.paper != PaperProfile.NONE else "exhibition fine-art paper")
        prepress_directive = (
            f"Exhibition Prepress Calibration ({paper_name}): "
            "Tonal mapping and contrast curve calibrated for fine-art exhibition print media with authentic paper Dmax response and zero digital banding."
        )
        p.lighting_and_exposure.light_transport = f"{prepress_directive}, {p.lighting_and_exposure.light_transport}"

    # Specialized Skin & Texture Lighting Modifier
    if scene.has_skin_lighting:
        skin_light_directive = SKIN_LIGHTING_DESCRIPTIONS.get(scene.skin_lighting)
        if skin_light_directive:
            p.lighting_and_exposure.primary_lighting = f"{skin_light_directive}, {p.lighting_and_exposure.primary_lighting}"
            p.micro_detail_and_physics.surface_rendering.insert(0, f"Specialized skin lighting: {skin_light_directive}.")

    # Universal Medium Format Portrait Override
    if scene.has_universal_medium_format_override:
        p.execution_directive = (
            f"{p.execution_directive} UNIVERSAL MASTER OVERRIDE ACTIVE: "
            "Photographic realism above synthetic perceived resolution. "
            "Skin realism overrides sharpening (never convert skin into the sharpest texture). "
            "Hair resolves sharper than skin only within focal plane. "
            "HDR means expanded recoverable tonal range, not halos or tone-mapping glow. "
            "Deep blacks must remain dense with subtle near-black texture. "
            "Depth of field behaves optically and progressively without segmentation blur. "
            "Zero anatomical or identity drift."
        )
        p.micro_detail_and_physics.surface_rendering.insert(
            0,
            "Human skin realism overrides sharpening: skin must remain slightly softer than eyelashes, iris detail, individual hair strands, jewelry, fabric edges, and typography."
        )

    # Policy-Safe Compliance Recovery Layer
    if scene.is_policy_safe:
        p.execution_directive = f"Policy-Safe Compliance Layer Active: {p.execution_directive} Modify only minimum required elements to ensure 100% compliance while preserving all camera optics, lighting geometry, and realism."

    return p


def list_available_profiles() -> list[dict[str, str]]:
    """Scan and return all available camera profiles."""
    profiles = []
    seen = set()

    # 1. Built-in defaults
    profiles.append({
        "id": PHASE_ONE_IQ4_DEFAULT.profile_id,
        "title": PHASE_ONE_IQ4_DEFAULT.title,
        "purpose": PHASE_ONE_IQ4_DEFAULT.purpose,
        "sensor": PHASE_ONE_IQ4_DEFAULT.sensor_and_optics.camera_system,
        "lens": PHASE_ONE_IQ4_DEFAULT.sensor_and_optics.lens,
        "aperture": PHASE_ONE_IQ4_DEFAULT.sensor_and_optics.aperture_sweet_spot,
    })
    seen.add(PHASE_ONE_IQ4_DEFAULT.profile_id)

    # 2. Check profiles directories
    for pdir in (DEFAULT_PROFILES_DIR, PACKAGE_PROFILES_DIR):
        if pdir.is_dir():
            for json_file in sorted(pdir.glob("*.json")):
                profile_id = json_file.stem
                if profile_id not in seen:
                    try:
                        with open(json_file, "r", encoding="utf-8") as f:
                            data = json.load(f)
                        if "sensor_and_optics" not in data:
                            continue
                        profiles.append({
                            "id": data.get("profile_id", profile_id),
                            "title": data.get("title", profile_id.replace("_", " ").title()),
                            "purpose": data.get("purpose", ""),
                            "sensor": data.get("sensor_and_optics", {}).get("camera_system", ""),
                            "lens": data.get("sensor_and_optics", {}).get("lens", ""),
                            "aperture": data.get("sensor_and_optics", {}).get("aperture_sweet_spot", ""),
                        })
                        seen.add(profile_id)
                    except Exception:
                        continue

    return profiles
