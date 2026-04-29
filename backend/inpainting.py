"""
inpainting.py
Runs DALL-E 2 inpainting sequentially — one call per swap.
Each call feeds its output as the input to the next.
Uses pixel-accurate SAM masks instead of bounding boxes.
"""

import io
import numpy as np
from PIL import Image
from openai import OpenAI


def _rle_to_mask(rle: dict) -> np.ndarray:
    """Decode RLE dict back to a boolean numpy mask."""
    H, W = rle["height"], rle["width"]
    counts = rle["counts"]
    flat = np.zeros(H * W, dtype=bool)
    idx = 0
    val = False
    for run in counts:
        if val:
            flat[idx: idx + run] = True
        idx += run
        val = not val
    return flat.reshape(H, W)


def _pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _mask_to_dalle_alpha(mask_bool: np.ndarray, size: tuple[int, int]) -> Image.Image:
    """
    Convert a boolean mask to a DALL-E 2 mask image.
    - Transparent (alpha=0)  → inpaint here
    - Black opaque (alpha=255) → keep this
    Size should match the image (512x512).
    """
    H, W = mask_bool.shape
    rgba = np.zeros((H, W, 4), dtype=np.uint8)
    # Where mask is True (the object) → transparent
    rgba[mask_bool, 3] = 0
    # Where mask is False (background) → black opaque
    rgba[~mask_bool] = [0, 0, 0, 255]

    mask_img = Image.fromarray(rgba, "RGBA")
    if (W, H) != size:
        mask_img = mask_img.resize(size, Image.NEAREST)
    return mask_img


def run_sequential_inpainting(
    api_key: str,
    image_pil: Image.Image,
    swaps: list[dict],
) -> Image.Image:
    """
    For each swap (which has mask_rle + inpaint_prompt), run DALL-E 2 inpainting.
    The output of swap N becomes the input of swap N+1.

    swaps: list of dicts with keys:
        label, inpaint_prompt, mask_rle (from SAM), found
    """
    client = OpenAI(api_key=api_key)

    TARGET_SIZE = (512, 512)
    current_image = image_pil.convert("RGBA").resize(TARGET_SIZE, Image.LANCZOS)

    for i, swap in enumerate(swaps):
        if not swap.get("found") or not swap.get("mask_rle"):
            print(f"[inpaint] Skipping swap {i+1} ({swap['label']}) — not detected")
            continue

        print(f"[inpaint] Swap {i+1}/{len(swaps)}: {swap['label']} → {swap['replacement']}")

        mask_bool = _rle_to_mask(swap["mask_rle"])
        mask_img  = _mask_to_dalle_alpha(mask_bool, TARGET_SIZE)

        # Convert current image to RGB PNG (DALL-E 2 needs RGBA for the image too)
        img_rgba = current_image.convert("RGBA")
        img_bytes  = _pil_to_png_bytes(img_rgba)
        mask_bytes = _pil_to_png_bytes(mask_img)

        response = client.images.edit(
            model="dall-e-2",
            image=io.BytesIO(img_bytes),
            mask=io.BytesIO(mask_bytes),
            prompt=swap["inpaint_prompt"],
            n=1,
            size="512x512",
        )

        # Download result and use as next input
        import requests
        result_url = response.data[0].url
        result_bytes = requests.get(result_url).content
        current_image = Image.open(io.BytesIO(result_bytes)).convert("RGBA")
        print(f"[inpaint] Swap {i+1} done.")

    return current_image.convert("RGB")
