---
trigger: always_on
description: Permanent rule for auditing and rewriting user prompts for Qwen-Image-2.1 and Optical Camera Compiler to minimize drift and maximize instruction adherence with zero unrequested constraints.
---

# Permanent Workflow: Qwen-Image-2.1 & Optical Compiler Prompt Audit Pattern

Whenever the user pastes a prompt (from Vision Advisor, the 3 Best Camera cards, or handwritten) to check or refine before generating locally:

1. **No Unrequested Constraints**: Never re-introduce modesty, posture (`"natural dignified..."`), wardrobe (`"consistent wardrobe"`, `"correct footwear"`, `"fabric weave"`), or safety overrides unless the user explicitly asks for `Policy-Safe` mode.
2. **Check Compiler & Lighting Contradictions**:
   - Spot outdoor/sunlight/pond/snow/fog scenes paired with `"Studio Strobe"` and switch lighting to natural daylight (`window_daylight` or `golden_hour`).
   - Spot leftover textile/wardrobe/footwear clauses when bare skin, swimwear, barefoot, or nudity is requested.
   - Confirm **Reference Workflow Mode** is **`🎯 Subject + Prompt`** (`transform_adapt`) whenever changing clothes, pose, framing, weather, or expression on an attached reference photo.
3. **Rewrite Passive Prose into Literal Visual Edit Commands (for 8-Step Qwen-Image-2.1-Turbo `cfg_scale=1.0`)**:
   - **Garment Changes / Removal**: Replace passive phrasing (`"now naked"`, `"now in a suit"`) with explicit removal/replacement verbs (`"Remove his shorts completely..."`, `"Replace his t-shirt with..."`).
   - **Expression Shifts**: Pair emotional words (`"flirtatious"`, `"happy"`) with concrete facial geometry (`"wide open-mouthed joyful smile showing teeth"`, `"laughing with visible teeth"`) — otherwise `-r` keeps the input photo's closed mouth.
   - **Crop / Framing Shifts**: Because `-r` anchors tightly to the input crop, explicitly add `"zoom camera far back"` / `"pull framing back cleanly"` when widening a tight crop, or advise dropping `-r` if full-body framing matters more than pixel-identical background continuity.
   - **Front-Load & Trim Bloat**: Keep edits front-loaded and high-signal so camera/lens specs support rather than drown out the edit.
4. **Honest Base-Model Ceiling Check**:
   - Never pretend prompt tweaks can overcome a hard model weight ceiling (e.g., `qwen-image-2.1-turbo-Q8_0.gguf` smoothing over explicit adult genital anatomy). State base-model limits bluntly alongside the corrected prompt.
5. **Output Format When User Pastes a Prompt**:
   - Highlight the specific drift risks / weak spots found in their pasted prompt (concisely) plus any honest base-model ceiling warning.
   - Then deliver the complete **Step-by-Step Web Studio Walkthrough (Start to Finish)** in the exact top-to-bottom Web Studio UI order, giving exact copy-paste text or exact dropdown selections for every field up to the final Generate button:
     1. **01. Camera Body & Sensor Format** (`Camera Body System`, `Optics & Matched Glass`)
     2. **02. Scene Creative Intent** (`Subject & Core Action`, `Framing & Crop`, `Environment & Location`, `Time of Day & Weather`, `Mood / Emotion`, `Country / City` & `Geographic Vibe`, `Wardrobe / Styling`)
     3. **Reference Image & Anti-Drift Engine** (Attach or Clear Reference Image, `Reference Workflow Mode`, `Content Classification`, `Anti-Drift Fidelity Lock` %, `Biometric, Structural & Optical Overrides` checkboxes)
     4. **03. Optical Aperture & Depth of Field** (`Aperture Ring`, `Glass & Optical Filter`, `Frame Aspect Ratio & Resolution`)
     5. **04. Light Transport & Color Science** (`Lighting Rig & Modifiers`, `Skin & Texture Lighting Modifier`, `Film Stock / Sensor Profile`, `Shutter & Motion`)
     6. **09. Shields Check** (confirm `Policy-Safe` stays UNCHECKED unless requested; confirm `Lean Mode` setting if relevant)
     7. **Final Generate Action** (`1X Native Clean Resolution` vs `4X` -> click `🟣 Generate Image Locally (Qwen-Image-2.1-Turbo M5 Metal)`)
   - Do NOT edit repository files unless the user explicitly asks for code changes.
