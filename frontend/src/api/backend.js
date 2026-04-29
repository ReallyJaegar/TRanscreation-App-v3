import { API_BASE } from "../utils/constants";

/**
 * Step 1 — GPT-4o cultural analysis
 */
export async function analyzeImage({ imageFile, sourceCountry, targetCountry, apiKey }) {
  const form = new FormData();
  form.append("image", imageFile);
  form.append("source_country", sourceCountry);
  form.append("target_country", targetCountry);
  form.append("api_key", apiKey);

  const res = await fetch(`${API_BASE}/analyze`, { method: "POST", body: form });
  if (!res.ok) {
    const e = await res.json();
    throw new Error(e.detail || `Analyze failed (${res.status})`);
  }
  return res.json(); // { swaps: [...] }
}

/**
 * Step 2 — Grounding DINO + SAM segmentation
 */
export async function segmentSwaps({ imageFile, swaps }) {
  const form = new FormData();
  form.append("image", imageFile);
  form.append("swaps", JSON.stringify(swaps));

  const res = await fetch(`${API_BASE}/segment`, { method: "POST", body: form });
  if (!res.ok) {
    const e = await res.json();
    throw new Error(e.detail || `Segment failed (${res.status})`);
  }
  return res.json(); // { swaps: [...enriched with mask_rle, bbox, found] }
}

/**
 * Step 3 — DALL-E 2 sequential inpainting
 */
export async function inpaintImage({ imageFile, swaps, apiKey, targetCountry }) {
  const form = new FormData();
  form.append("image", imageFile);
  form.append("swaps", JSON.stringify(swaps));
  form.append("api_key", apiKey);
  form.append("target_country", targetCountry);

  const res = await fetch(`${API_BASE}/inpaint`, { method: "POST", body: form });
  if (!res.ok) {
    const e = await res.json();
    throw new Error(e.detail || `Inpaint failed (${res.status})`);
  }
  return res.json(); // { image_b64, format }
}
