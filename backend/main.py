"""
main.py — Cultural Lens v2 FastAPI Backend

Endpoints:
  POST /analyze   → GPT-4o cultural analysis (returns swaps)
  POST /segment   → Grounding DINO + SAM masking (returns masks per swap)
  POST /inpaint   → Sequential DALL-E 2 inpainting (returns final image)
  GET  /health    → sanity check
"""

import io
import base64
import json

from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
from openai import OpenAI

from models import get_masks
from inpainting import run_sequential_inpainting

app = FastAPI(title="Cultural Lens API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "version": "2.0.0"}


# ── Step 1: Analyze ───────────────────────────────────────────────────────────

@app.post("/analyze")
async def analyze(
    image: UploadFile = File(...),
    source_country: str = Form(...),
    target_country: str = Form(...),
    api_key: str = Form(...),
):
    """
    Send image + countries to GPT-4o.
    Returns a list of cultural swap suggestions (no bboxes — SAM handles that).
    """
    image_bytes = await image.read()
    b64 = base64.b64encode(image_bytes).decode()

    system_prompt = f"""You are a cultural anthropologist and visual analyst.
Given an image from {source_country} and a target culture ({target_country}), identify 4–6 culturally salient objects visible in the scene.
For each object, propose a culturally appropriate replacement from {target_country}.

Respond ONLY with valid JSON — no markdown, no preamble:
{{
  "swaps": [
    {{
      "id": 1,
      "original": "<object name, simple and specific — e.g. 'taco', 'sombrero', 'pickup truck'>",
      "replacement": "<culturally appropriate replacement in {target_country}>",
      "reasoning": "<1–2 sentence anthropological explanation>",
      "inpaint_prompt": "<DALL-E prompt: describe the replacement object in context, photorealistic, blending naturally into the scene>"
    }}
  ]
}}

Focus on objects that are distinctly cultural: food, clothing, signage, architecture details, vehicles, decor.
Keep 'original' as a short simple noun — it will be used as a Grounding DINO detection prompt."""

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model="gpt-4o",
        max_tokens=1500,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": system_prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{b64}",
                            "detail": "high",
                        },
                    },
                ],
            }
        ],
    )

    raw = response.choices[0].message.content.strip().replace("```json", "").replace("```", "").strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail="GPT-4o returned malformed JSON")

    if "swaps" not in parsed:
        raise HTTPException(status_code=500, detail="No swaps in GPT-4o response")

    return {"swaps": parsed["swaps"]}


# ── Step 2: Segment ───────────────────────────────────────────────────────────

@app.post("/segment")
async def segment(
    image: UploadFile = File(...),
    swaps: str = Form(...),  # JSON string
):
    """
    Run Grounding DINO + SAM for each swap label.
    Returns the swaps list enriched with mask_rle, bbox, score, found.
    """
    image_bytes = await image.read()
    image_pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    try:
        swaps_list = json.loads(swaps)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid swaps JSON")

    labels = [s["original"] for s in swaps_list]
    mask_results = get_masks(image_pil, labels)

    # Merge mask results back into swaps
    mask_by_label = {r["label"]: r for r in mask_results}
    for swap in swaps_list:
        m = mask_by_label.get(swap["original"], {})
        swap["found"]    = m.get("found", False)
        swap["bbox"]     = m.get("bbox", None)
        swap["score"]    = m.get("score", 0.0)
        swap["mask_rle"] = m.get("mask_rle", None)

    return {"swaps": swaps_list}


# ── Step 3: Inpaint ───────────────────────────────────────────────────────────

@app.post("/inpaint")
async def inpaint(
    image: UploadFile = File(...),
    swaps: str = Form(...),   # JSON string — must include mask_rle
    api_key: str = Form(...),
    target_country: str = Form(...),
):
    """
    Run sequential DALL-E 2 inpainting, one swap at a time.
    Returns the final composited image as base64 PNG.
    """
    image_bytes = await image.read()
    image_pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    try:
        swaps_list = json.loads(swaps)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid swaps JSON")

    # Enrich inpaint prompts with target country context
    for swap in swaps_list:
        swap["inpaint_prompt"] = (
            f"In a {target_country} cultural setting: {swap['inpaint_prompt']}, "
            f"photorealistic, blending naturally into the scene"
        )

    result_pil = run_sequential_inpainting(
        api_key=api_key,
        image_pil=image_pil,
        swaps=swaps_list,
    )

    # Return as base64 PNG
    buf = io.BytesIO()
    result_pil.save(buf, format="PNG")
    b64_result = base64.b64encode(buf.getvalue()).decode()

    return {"image_b64": b64_result, "format": "png"}
