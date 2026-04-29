export const COUNTRIES = [
  "India","Japan","Mexico","France","USA","Italy","China","Brazil",
  "Morocco","Egypt","Nigeria","South Korea","Germany","Turkey","Greece",
  "Thailand","Argentina","Russia","Saudi Arabia","Indonesia","Vietnam",
  "Spain","Portugal","Peru","Ethiopia","Iran","Pakistan","Ukraine",
];

export const COLORS = [
  "#6c63ff","#3ecf8e","#f87171","#fbbf24","#38bdf8","#fb7185",
];

export const STEPS = {
  IDLE:       "idle",
  ANALYZING:  "analyzing",    // GPT-4o
  SEGMENTING: "segmenting",   // Grounding DINO + SAM
  READY:      "ready",        // swaps + masks ready, waiting for user
  INPAINTING: "inpainting",   // DALL-E 2 sequential
  DONE:       "done",
  ERROR:      "error",
};

export const API_BASE = "/api";
