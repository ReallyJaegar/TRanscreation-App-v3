import { useState, useRef } from "react";
import SwapCard from "./components/SwapCard";
import { useTransform } from "./hooks/useTransform";
import { COUNTRIES, COLORS, STEPS } from "./utils/constants";
import styles from "./App.module.css";

export default function App() {
  const [apiKey, setApiKey]               = useState("");
  const [sourceCountry, setSourceCountry] = useState("Mexico");
  const [targetCountry, setTargetCountry] = useState("India");
  const [imageFile, setImageFile]         = useState(null);
  const [imageDataUrl, setImageDataUrl]   = useState(null);
  const fileRef = useRef(null);

  const { step, swaps, resultB64, error, statusMsg, run, applyInpainting, reset } = useTransform();

  const handleUpload = (e) => {
    const file = e.target.files[0];
    if (!file) return;
    setImageFile(file);
    const reader = new FileReader();
    reader.onload = (ev) => setImageDataUrl(ev.target.result);
    reader.readAsDataURL(file);
    reset();
  };

  const handleRun = () => run({ imageFile, imageDataUrl, sourceCountry, targetCountry, apiKey });
  const handleInpaint = () => applyInpainting({ imageFile, swaps, apiKey, targetCountry });

  const handleReset = () => {
    setImageFile(null);
    setImageDataUrl(null);
    reset();
  };

  const isRunning = [STEPS.ANALYZING, STEPS.SEGMENTING, STEPS.INPAINTING].includes(step);
  const foundCount = swaps.filter(s => s.found).length;

  return (
    <div className={styles.app}>
      {/* ── Header ─────────────────────────────────────────────────────── */}
      <header className={styles.header}>
        <div className={styles.logo}>
          <span className={styles.logoIcon}>◈</span>
          <div>
            <h1 className={styles.logoTitle}>Cultural Lens</h1>
            <p className={styles.logoSub}>GPT-4o · Grounding DINO · SAM · DALL·E 2</p>
          </div>
        </div>
        <div className={styles.headerBadges}>
          {["analyze", "segment", "inpaint"].map((s, i) => (
            <span key={s} className={`${styles.stepBadge} ${
              (step === STEPS.ANALYZING  && i === 0) ||
              (step === STEPS.SEGMENTING && i === 1) ||
              (step === STEPS.INPAINTING && i === 2) ? styles.stepActive :
              (step === STEPS.DONE || (step === STEPS.READY && i < 2) ||
               (step === STEPS.INPAINTING && i < 2)) ? styles.stepDone : ""
            }`}>
              {i + 1}. {s}
            </span>
          ))}
        </div>
      </header>

      <div className={styles.layout}>
        {/* ── Left Sidebar ─────────────────────────────────────────────── */}
        <aside className={styles.sidebar}>

          <div className={styles.field}>
            <label className={styles.label}>OpenAI API Key</label>
            <input type="password" value={apiKey} onChange={e => setApiKey(e.target.value)} placeholder="sk-..." className={styles.mono} />
          </div>

          <div className={styles.field}>
            <label className={styles.label}>Cultural Translation</label>
            <div className={styles.countryRow}>
              <div>
                <p className={styles.subLabel}>From</p>
                <select value={sourceCountry} onChange={e => setSourceCountry(e.target.value)}>
                  {COUNTRIES.map(c => <option key={c}>{c}</option>)}
                </select>
              </div>
              <span className={styles.arrow}>→</span>
              <div>
                <p className={styles.subLabel}>To</p>
                <select value={targetCountry} onChange={e => setTargetCountry(e.target.value)}>
                  {COUNTRIES.map(c => <option key={c}>{c}</option>)}
                </select>
              </div>
            </div>
          </div>

          <div className={styles.field}>
            <label className={styles.label}>Input Image</label>
            <div className={`${styles.dropzone} ${imageDataUrl ? styles.hasImg : ""}`} onClick={() => fileRef.current?.click()}>
              {imageDataUrl
                ? <img src={imageDataUrl} alt="upload" className={styles.preview} />
                : <div className={styles.dropHint}><span>⊕</span><p>Click to upload</p><p className={styles.dropSub}>JPG · PNG · WebP</p></div>
              }
              <input ref={fileRef} type="file" accept="image/*" style={{ display: "none" }} onChange={handleUpload} />
            </div>
          </div>

          {/* Actions */}
          <div className={styles.actions}>
            {step === STEPS.IDLE && (
              <button className={styles.btnPrimary} onClick={handleRun} disabled={!apiKey || !imageFile}>
                Analyze + Segment →
              </button>
            )}

            {isRunning && (
              <div className={styles.status}>
                <span className={styles.spinner} />
                <span>{statusMsg}</span>
              </div>
            )}

            {step === STEPS.READY && (
              <>
                <div className={styles.readyNote}>
                  {foundCount}/{swaps.length} objects detected. Review masks below, then inpaint.
                </div>
                <button className={styles.btnSuccess} onClick={handleInpaint}>
                  Apply {foundCount} Swap{foundCount !== 1 ? "s" : ""} →
                </button>
                <button className={styles.btnGhost} onClick={handleReset}>↺ Start over</button>
              </>
            )}

            {step === STEPS.DONE && (
              <button className={styles.btnGhost} onClick={handleReset}>↺ Start over</button>
            )}

            {step === STEPS.ERROR && (
              <div className={styles.errorBox}>
                <p>{error}</p>
                <button onClick={handleReset}>Retry</button>
              </div>
            )}
          </div>

          {/* Pipeline legend */}
          <div className={styles.legend}>
            {[
              { icon: "①", label: "GPT-4o",          sub: "cultural analysis" },
              { icon: "②", label: "Grounding DINO",  sub: "object detection"  },
              { icon: "③", label: "SAM",             sub: "pixel masks"       },
              { icon: "④", label: "DALL·E 2",        sub: "sequential inpaint"},
            ].map(item => (
              <div key={item.label} className={styles.legendItem}>
                <span className={styles.legendIcon}>{item.icon}</span>
                <div>
                  <span className={styles.legendLabel}>{item.label}</span>
                  <span className={styles.legendSub}> — {item.sub}</span>
                </div>
              </div>
            ))}
          </div>
        </aside>

        {/* ── Main Content ─────────────────────────────────────────────── */}
        <main className={styles.main}>
          {swaps.length === 0 && step !== STEPS.DONE && (
            <div className={styles.empty}>
              <div className={styles.emptyIcon}>◈</div>
              <p className={styles.emptyTitle}>Upload an image to begin</p>
              <p className={styles.emptyText}>
                GPT-4o identifies culturally salient objects → Grounding DINO detects them →
                SAM generates pixel masks → DALL·E 2 inpaints each one sequentially.
              </p>
            </div>
          )}

          {swaps.length > 0 && (
            <section className={styles.section}>
              <div className={styles.sectionHead}>
                <h2 className={styles.sectionTitle}>Cultural Swaps</h2>
                <span className={styles.pill}>{swaps.length} objects · {foundCount} detected</span>
              </div>
              <div className={styles.swapList}>
                {swaps.map((swap, i) => (
                  <SwapCard
                    key={swap.id}
                    swap={swap}
                    color={COLORS[i % COLORS.length]}
                    imageDataUrl={imageDataUrl}
                  />
                ))}
              </div>
            </section>
          )}

          {step === STEPS.DONE && resultB64 && (
            <section className={styles.section}>
              <div className={styles.sectionHead}>
                <h2 className={styles.sectionTitle}>Result — {targetCountry}</h2>
                <a
                  href={`data:image/png;base64,${resultB64}`}
                  download="cultural_transform.png"
                  className={styles.downloadBtn}
                >
                  ↓ Download PNG
                </a>
              </div>
              <div className={styles.compare}>
                <div className={styles.compareItem}>
                  <span className={styles.compareLabel}>Original · {sourceCountry}</span>
                  <img src={imageDataUrl} alt="original" className={styles.compareImg} />
                </div>
                <div className={styles.compareItem}>
                  <span className={styles.compareLabel}>Transformed · {targetCountry}</span>
                  <img src={`data:image/png;base64,${resultB64}`} alt="result" className={styles.compareImg} />
                </div>
              </div>
            </section>
          )}
        </main>
      </div>
    </div>
  );
}
