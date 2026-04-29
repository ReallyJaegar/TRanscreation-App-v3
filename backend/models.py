"""
models.py
Loads Grounding DINO and SAM once at startup and exposes
a single function: get_masks(image_pil, labels) -> list of mask dicts.
"""

import os
import numpy as np
import torch
from PIL import Image

# ── Grounding DINO ────────────────────────────────────────────────────────────
from groundingdino.util.inference import load_model as gdino_load_model
from groundingdino.util.inference import predict as gdino_predict
import groundingdino.datasets.transforms as T

# ── SAM ───────────────────────────────────────────────────────────────────────
from segment_anything import sam_model_registry, SamPredictor

# ─────────────────────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

GDINO_CONFIG  = os.path.join(os.path.dirname(__file__), "weights/GroundingDINO_SwinT_OGC.py")
GDINO_WEIGHTS = os.path.join(os.path.dirname(__file__), "weights/groundingdino_swint_ogc.pth")
SAM_WEIGHTS   = os.path.join(os.path.dirname(__file__), "weights/sam_vit_b_01ec64.pth")
SAM_TYPE      = "vit_b"

# Thresholds — kept low so we don't miss objects
BOX_THRESHOLD  = 0.25
TEXT_THRESHOLD = 0.20


def _load_gdino():
    print(f"[models] Loading Grounding DINO on {DEVICE}…")
    model = gdino_load_model(GDINO_CONFIG, GDINO_WEIGHTS, device=DEVICE)
    model.eval()
    return model


def _load_sam():
    print(f"[models] Loading SAM ({SAM_TYPE}) on {DEVICE}…")
    sam = sam_model_registry[SAM_TYPE](checkpoint=SAM_WEIGHTS)
    sam.to(device=DEVICE)
    return SamPredictor(sam)


# Load once at import time (FastAPI imports this module on startup)
gdino_model  = _load_gdino()
sam_predictor = _load_sam()


# ── Grounding DINO transform ──────────────────────────────────────────────────
_gdino_transform = T.Compose([
    T.RandomResize([800], max_size=1333),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def _pil_to_gdino_tensor(image_pil: Image.Image):
    img_rgb = image_pil.convert("RGB")
    tensor, _ = _gdino_transform(img_rgb, None)
    return tensor


# ── Public API ────────────────────────────────────────────────────────────────
def get_masks(image_pil: Image.Image, labels: list[str]) -> list[dict]:
    """
    For each label, detect the best bounding box with Grounding DINO,
    then produce a pixel-accurate mask with SAM.

    Returns a list of dicts:
    {
        "label":      str,        # original label
        "bbox":       [x,y,w,h], # in original image pixels
        "score":      float,
        "mask_rle":   list[list[int]], # run-length encoded rows (for JSON transport)
        "found":      bool
    }
    """
    W, H = image_pil.size
    tensor = _pil_to_gdino_tensor(image_pil)

    # Build a single text prompt with all labels joined by " . "
    text_prompt = " . ".join(labels) + " ."

    boxes_norm, scores, pred_labels = gdino_predict(
        model=gdino_model,
        image=tensor,
        caption=text_prompt,
        box_threshold=BOX_THRESHOLD,
        text_threshold=TEXT_THRESHOLD,
        device=DEVICE,
    )

    # boxes_norm is [N, 4] in cx,cy,w,h normalised format
    # Convert to absolute xyxy
    boxes_abs = boxes_norm.clone()
    boxes_abs[:, 0] = (boxes_norm[:, 0] - boxes_norm[:, 2] / 2) * W
    boxes_abs[:, 1] = (boxes_norm[:, 1] - boxes_norm[:, 3] / 2) * H
    boxes_abs[:, 2] = (boxes_norm[:, 0] + boxes_norm[:, 2] / 2) * W
    boxes_abs[:, 3] = (boxes_norm[:, 1] + boxes_norm[:, 3] / 2) * H
    boxes_abs = boxes_abs.cpu().numpy()

    # Set up SAM with the image
    img_np = np.array(image_pil.convert("RGB"))
    sam_predictor.set_image(img_np)

    results = []
    for label in labels:
        # Find the highest-scoring detection whose predicted label overlaps
        best_idx = None
        best_score = -1
        for i, (pl, sc) in enumerate(zip(pred_labels, scores.tolist())):
            if label.lower() in pl.lower() or pl.lower() in label.lower():
                if sc > best_score:
                    best_score = sc
                    best_idx = i

        if best_idx is None:
            # Nothing found — return a "not found" placeholder
            results.append({"label": label, "found": False, "bbox": None, "mask_rle": None, "score": 0.0})
            continue

        box_xyxy = boxes_abs[best_idx]  # [x1, y1, x2, y2]

        # SAM prompt: bounding box
        masks, mask_scores, _ = sam_predictor.predict(
            box=box_xyxy,
            multimask_output=True,
        )
        # Pick highest-confidence mask
        best_mask = masks[np.argmax(mask_scores)]  # bool array [H, W]

        # Encode mask as RLE (list of row run-lengths) for JSON transport
        mask_rle = _mask_to_rle(best_mask)

        x1, y1, x2, y2 = box_xyxy.tolist()
        results.append({
            "label":    label,
            "found":    True,
            "score":    float(best_score),
            "bbox":     [int(x1), int(y1), int(x2 - x1), int(y2 - y1)],  # x,y,w,h
            "mask_rle": mask_rle,
        })

    return results


def _mask_to_rle(mask: np.ndarray) -> dict:
    """Encode a boolean mask as {height, width, counts: list[int]} RLE."""
    H, W = mask.shape
    flat = mask.flatten().astype(np.uint8)
    counts = []
    current = 0
    val = 0
    for px in flat:
        if px == val:
            current += 1
        else:
            counts.append(current)
            current = 1
            val = px
    counts.append(current)
    return {"height": H, "width": W, "counts": counts}
