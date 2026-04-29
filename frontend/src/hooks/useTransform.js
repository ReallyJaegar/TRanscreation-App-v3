import { useState, useCallback } from "react";
import { analyzeImage, segmentSwaps, inpaintImage } from "../api/backend";
import { STEPS } from "../utils/constants";

export function useTransform() {
  const [step, setStep]         = useState(STEPS.IDLE);
  const [swaps, setSwaps]       = useState([]);
  const [resultB64, setResult]  = useState(null);
  const [error, setError]       = useState("");
  const [statusMsg, setStatus]  = useState("");

  const run = useCallback(async ({ imageFile, imageDataUrl, sourceCountry, targetCountry, apiKey }) => {
    setStep(STEPS.ANALYZING);
    setError("");
    setSwaps([]);
    setResult(null);

    try {
      // ── Step 1: GPT-4o ──────────────────────────────────────────────────
      setStatus("GPT-4o scanning for cultural objects…");
      const { swaps: rawSwaps } = await analyzeImage({ imageFile, sourceCountry, targetCountry, apiKey });

      // ── Step 2: Grounding DINO + SAM ────────────────────────────────────
      setStep(STEPS.SEGMENTING);
      setStatus("Grounding DINO detecting objects…");
      const { swaps: segSwaps } = await segmentSwaps({ imageFile, swaps: rawSwaps });
      setSwaps(segSwaps);
      setStep(STEPS.READY);
      setStatus("");

    } catch (e) {
      setError(e.message);
      setStep(STEPS.ERROR);
    }
  }, []);

  const applyInpainting = useCallback(async ({ imageFile, swaps, apiKey, targetCountry }) => {
    setStep(STEPS.INPAINTING);
    setError("");

    const found = swaps.filter(s => s.found);
    setStatus(`Inpainting ${found.length} swaps sequentially with DALL·E 2…`);

    try {
      const { image_b64 } = await inpaintImage({ imageFile, swaps, apiKey, targetCountry });
      setResult(image_b64);
      setStep(STEPS.DONE);
      setStatus("");
    } catch (e) {
      setError(e.message);
      setStep(STEPS.ERROR);
    }
  }, []);

  const reset = useCallback(() => {
    setStep(STEPS.IDLE);
    setSwaps([]);
    setResult(null);
    setError("");
    setStatus("");
  }, []);

  return { step, swaps, resultB64, error, statusMsg, run, applyInpainting, reset };
}
