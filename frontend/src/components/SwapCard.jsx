import { useState } from "react";
import MaskOverlay from "./MaskOverlay";
import styles from "./SwapCard.module.css";

export default function SwapCard({ swap, color, imageDataUrl }) {
  const [open, setOpen] = useState(false);

  return (
    <div className={styles.card} style={{ "--c": color }}>
      <button className={styles.header} onClick={() => setOpen(v => !v)}>
        <span className={styles.dot} />
        <div className={styles.swapLine}>
          <span className={styles.orig}>{swap.original}</span>
          <span className={styles.arr}>→</span>
          <span className={styles.repl}>{swap.replacement}</span>
        </div>
        <div className={styles.meta}>
          {swap.found === false && <span className={styles.notFound}>not detected</span>}
          {swap.found === true  && swap.score > 0 && (
            <span className={styles.score}>{(swap.score * 100).toFixed(0)}%</span>
          )}
        </div>
        <span className={`${styles.chevron} ${open ? styles.open : ""}`}>›</span>
      </button>

      {open && (
        <div className={styles.body}>
          <p className={styles.reasoning}>{swap.reasoning}</p>

          <div className={styles.promptBox}>
            <span className={styles.boxLabel}>inpaint prompt</span>
            <code className={styles.promptText}>"{swap.inpaint_prompt}"</code>
          </div>

          {swap.found && swap.mask_rle && (
            <div className={styles.maskSection}>
              <span className={styles.boxLabel}>
                SAM mask{swap.bbox ? ` · bbox [${swap.bbox.join(", ")}]` : ""}
              </span>
              <MaskOverlay
                imageDataUrl={imageDataUrl}
                maskRle={swap.mask_rle}
                bbox={swap.bbox}
                color={color}
                label={swap.original}
              />
            </div>
          )}

          {swap.found === false && (
            <div className={styles.notFoundBox}>
              Grounding DINO could not detect "{swap.original}" in the image.
              This swap will be skipped during inpainting.
            </div>
          )}
        </div>
      )}
    </div>
  );
}
