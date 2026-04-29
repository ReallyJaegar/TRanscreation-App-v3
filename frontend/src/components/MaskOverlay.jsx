import { useEffect, useRef } from "react";

function rleToMask(rle) {
  const { height: H, width: W, counts } = rle;
  const flat = new Uint8Array(H * W);
  let idx = 0, val = 0;
  for (const run of counts) {
    if (val) flat.fill(1, idx, idx + run);
    idx += run;
    val ^= 1;
  }
  return { H, W, flat };
}

export default function MaskOverlay({ imageDataUrl, maskRle, bbox, color, label }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    if (!canvasRef.current || !imageDataUrl) return;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");
    const img = new Image();

    img.onload = () => {
      canvas.width  = img.naturalWidth;
      canvas.height = img.naturalHeight;
      ctx.drawImage(img, 0, 0);

      // Draw pixel-accurate SAM mask if available
      if (maskRle) {
        const { H, W, flat } = rleToMask(maskRle);
        const scaleX = img.naturalWidth  / W;
        const scaleY = img.naturalHeight / H;

        // Draw mask as colored overlay
        const offscreen = document.createElement("canvas");
        offscreen.width  = W;
        offscreen.height = H;
        const offCtx = offscreen.getContext("2d");
        const imgData = offCtx.createImageData(W, H);

        // Parse hex color to RGB
        const r = parseInt(color.slice(1, 3), 16);
        const g = parseInt(color.slice(3, 5), 16);
        const b = parseInt(color.slice(5, 7), 16);

        for (let i = 0; i < flat.length; i++) {
          if (flat[i]) {
            imgData.data[i * 4 + 0] = r;
            imgData.data[i * 4 + 1] = g;
            imgData.data[i * 4 + 2] = b;
            imgData.data[i * 4 + 3] = 100; // semi-transparent
          }
        }
        offCtx.putImageData(imgData, 0, 0);

        ctx.save();
        ctx.scale(scaleX, scaleY);
        ctx.drawImage(offscreen, 0, 0);
        ctx.restore();
      }

      // Draw bounding box outline
      if (bbox) {
        const [x, y, w, h] = bbox;
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.strokeRect(x, y, w, h);

        // Label
        ctx.fillStyle = color;
        ctx.font = "bold 13px Inter, sans-serif";
        const labelY = y - 6 > 0 ? y - 6 : y + 18;
        ctx.fillText(label, x + 4, labelY);
      }
    };

    img.src = imageDataUrl;
  }, [imageDataUrl, maskRle, bbox, color, label]);

  return (
    <canvas
      ref={canvasRef}
      style={{ width: "100%", height: "auto", display: "block", borderRadius: 6, border: `1.5px solid ${color}` }}
    />
  );
}
