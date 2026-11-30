import { useEffect, useRef } from "react";
import type { Prediction } from "../lib/model";

interface PredictionPanelProps {
  prediction: Prediction | null;
  preview: Uint8Array | null;
  modelReady: boolean;
  error: string | null;
}

function Preview({ preview }: { preview: Uint8Array | null }) {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.fillStyle = "#08090c";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    if (!preview) return;
    const tile = document.createElement("canvas");
    tile.width = 28;
    tile.height = 28;
    const tctx = tile.getContext("2d")!;
    const image = tctx.createImageData(28, 28);
    for (let i = 0; i < 784; i += 1) {
      image.data[i * 4] = preview[i];
      image.data[i * 4 + 1] = preview[i];
      image.data[i * 4 + 2] = preview[i];
      image.data[i * 4 + 3] = 255;
    }
    tctx.putImageData(image, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(tile, 0, 0, canvas.width, canvas.height);
  }, [preview]);

  return <canvas ref={ref} className="preview-canvas" width={112} height={112} />;
}

export default function PredictionPanel({
  prediction,
  preview,
  modelReady,
  error,
}: PredictionPanelProps) {
  const top = prediction?.top;
  const topFive = prediction?.ranked.slice(0, 5) ?? [];

  return (
    <div className="card result-card">
      <div className="card-head">
        <div>
          <h2>Prediction</h2>
          <p className="card-sub">Softmax over 36 classes</p>
        </div>
        <span className={`status ${modelReady ? "ok" : "wait"}`}>
          <i />
          {modelReady ? "model ready" : "loading weights"}
        </span>
      </div>

      <div className="result-body">
        <div className="result-glyph">
          {top ? (
            <span className="glyph">{top.label}</span>
          ) : (
            <span className="glyph ghost-glyph">?</span>
          )}
          <div className="glyph-caption">
            <span className="mono">{top ? `${(top.probability * 100).toFixed(1)}%` : "—"}</span>
            <span>confidence</span>
          </div>
        </div>

        <div className="result-bars">
          {topFive.length > 0 ? (
            topFive.map((entry, index) => (
              <div className={`bar-row ${index === 0 ? "is-top" : ""}`} key={entry.label + entry.index}>
                <span className="bar-label mono">{entry.label}</span>
                <div className="bar-track">
                  <div
                    className="bar-fill"
                    style={{ width: `${Math.max(entry.probability * 100, 0.8)}%` }}
                  />
                </div>
                <span className="bar-value mono">{(entry.probability * 100).toFixed(1)}%</span>
              </div>
            ))
          ) : (
            <div className="bars-empty">
              <p>{error ?? (modelReady ? "Draw a character and hit Predict." : "Loading the CNN weights…")}</p>
              <p className="muted">
                The top five class probabilities will appear here after inference.
              </p>
            </div>
          )}
        </div>
      </div>

      <div className="result-foot">
        <div className="preview-block">
          <Preview preview={preview} />
          <div>
            <p className="preview-title">Model input</p>
            <p className="muted small">
              28 × 28 · cropped, scaled to a 20px box, centred by mass
            </p>
          </div>
        </div>
        <div className="latency mono">
          {prediction ? `${prediction.latencyMs.toFixed(1)} ms` : "—"}
          <span>forward pass</span>
        </div>
      </div>
    </div>
  );
}
