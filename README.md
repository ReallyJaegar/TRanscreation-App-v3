# Cultural Lens v2

AI pipeline that transforms images from one cultural context to another using a proper 4-stage architecture.

```
GPT-4o Vision          → identifies what to swap and why
Grounding DINO         → detects objects with accurate bounding boxes  
SAM (Segment Anything) → generates pixel-accurate masks from those boxes
DALL-E 2               → inpaints each swap sequentially (one call per object)
```

---

## Project Structure

```
cultural-lens-v2/
├── backend/
│   ├── main.py          # FastAPI — /analyze, /segment, /inpaint endpoints
│   ├── models.py        # Grounding DINO + SAM loader and inference
│   ├── inpainting.py    # Sequential DALL-E 2 inpainting loop
│   ├── requirements.txt
│   └── setup.sh         # Downloads model weights (run once)
│
└── frontend/
    ├── src/
    │   ├── api/
    │   │   └── backend.js        # All fetch() calls to FastAPI
    │   ├── components/
    │   │   ├── SwapCard.jsx      # Expandable swap card with mask overlay
    │   │   └── MaskOverlay.jsx   # Canvas that renders SAM mask + bbox
    │   ├── hooks/
    │   │   └── useTransform.js   # Pipeline state machine
    │   ├── utils/
    │   │   └── constants.js      # Countries, colors, step enums
    │   ├── App.jsx
    │   └── index.css
    ├── vite.config.js   # Proxies /api → localhost:8000
    └── package.json
```

---

## Setup

### Backend

```bash
cd backend

# 1. Install dependencies
pip install -r requirements.txt

# Also install GroundingDINO from source (required)
pip install git+https://github.com/IDEA-Research/GroundingDINO.git

# 2. Download model weights (SAM ViT-B + Grounding DINO SwinT)
chmod +x setup.sh && ./setup.sh

# 3. Start server
uvicorn main:app --reload --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open [http://localhost:5173](http://localhost:5173)

---

## How it works

### `/analyze` — GPT-4o
Sends image + countries. Returns swap list with `original`, `replacement`, `reasoning`, `inpaint_prompt`. No bounding boxes here — that's DINO's job.

### `/segment` — Grounding DINO + SAM
Takes swap labels and runs them as text prompts through Grounding DINO to get accurate bounding boxes. Those boxes are then fed into SAM as point/box prompts to get pixel-accurate masks. Masks are RLE-encoded for JSON transport.

### `/inpaint` — DALL-E 2 (sequential)
For each detected swap, runs a separate DALL-E 2 image edit call. The output of swap N is the input of swap N+1. Uses the SAM mask (not a rectangle) so only the exact object pixels are regenerated.

---

## Notes

- GPU recommended for Grounding DINO + SAM (falls back to CPU but is slow)
- SAM ViT-B is used (smaller/faster) — swap to `vit_h` in `models.py` for better masks
- DALL-E 2 requires 512×512 RGBA PNG with transparent mask regions
- The frontend proxies `/api/*` to `localhost:8000` via Vite — no CORS issues in dev
