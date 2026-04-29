#!/bin/bash
# Run this once to download model weights

set -e

echo "=== Cultural Lens v2 — Backend Setup ==="

# Create weights directory
mkdir -p weights

# Download SAM ViT-B checkpoint (smaller, faster — good enough for masking)
SAM_URL="https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
SAM_PATH="weights/sam_vit_b_01ec64.pth"
if [ ! -f "$SAM_PATH" ]; then
  echo "Downloading SAM ViT-B weights..."
  wget -q --show-progress "$SAM_URL" -O "$SAM_PATH"
else
  echo "SAM weights already present."
fi

# Download Grounding DINO config + weights
GDINO_CONFIG_URL="https://raw.githubusercontent.com/IDEA-Research/GroundingDINO/main/groundingdino/config/GroundingDINO_SwinT_OGC.py"
GDINO_WEIGHTS_URL="https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth"

if [ ! -f "weights/GroundingDINO_SwinT_OGC.py" ]; then
  echo "Downloading Grounding DINO config..."
  wget -q "$GDINO_CONFIG_URL" -O "weights/GroundingDINO_SwinT_OGC.py"
fi

if [ ! -f "weights/groundingdino_swint_ogc.pth" ]; then
  echo "Downloading Grounding DINO weights..."
  wget -q --show-progress "$GDINO_WEIGHTS_URL" -O "weights/groundingdino_swint_ogc.pth"
fi

echo ""
echo "=== Setup complete ==="
echo "Run: uvicorn main:app --reload --port 8000"
