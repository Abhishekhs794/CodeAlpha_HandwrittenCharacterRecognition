import { useEffect, useMemo, useRef, useState } from "react";
import type { SampleFile } from "../lib/types";
import { decodePixels } from "../lib/preprocess";

interface DatasetViewerProps {
  data: SampleFile | null;
  onUse: (index: number) => void;
}

function SampleCanvas({ pixels, size }: { pixels: Uint8Array | null; size: number }) {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.fillStyle = "#08090c";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    if (!pixels) return;
    const tile = document.createElement("canvas");
    tile.width = 28;
    tile.height = 28;
    const tctx = tile.getContext("2d")!;
    const image = tctx.createImageData(28, 28);
    for (let i = 0; i < 784; i += 1) {
      image.data[i * 4] = pixels[i];
      image.data[i * 4 + 1] = pixels[i];
      image.data[i * 4 + 2] = pixels[i];
      image.data[i * 4 + 3] = 255;
    }
    tctx.putImageData(image, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(tile, 0, 0, canvas.width, canvas.height);
  }, [pixels]);

  return <canvas ref={ref} width={size} height={size} className="sample-canvas" />;
}

export default function DatasetViewer({ data, onUse }: DatasetViewerProps) {
  const [filter, setFilter] = useState<number | "all">("all");
  const [selected, setSelected] = useState(0);

  const decoded = useMemo(
    () => (data ? data.images.map((image) => decodePixels(image)) : []),
    [data]
  );

  const visible = useMemo(() => {
    if (!data) return [];
    return decoded
      .map((pixels, index) => ({ pixels, index }))
      .filter(({ index }) => filter === "all" || data.labels[index] === filter);
  }, [data, decoded, filter]);

  const agreement = useMemo(() => {
    if (!data) return 0;
    const hits = data.labels.reduce((sum, label, index) => sum + (label === data.preds[index] ? 1 : 0), 0);
    return data.labels.length ? hits / data.labels.length : 0;
  }, [data]);

  const active = data && selected < data.images.length ? selected : 0;
  const activeLabel = data?.labels[active] ?? 0;
  const activePred = data?.preds[active] ?? 0;

  return (
    <div className="card dataset-card">
      <div className="card-head">
        <div>
          <h2>MNIST dataset viewer</h2>
          <p className="card-sub">
            {data
              ? `${data.images.length} images from the held-out test split · 12 per digit · model agrees on ${(
                  agreement * 100
                ).toFixed(1)}%`
              : "Loading sample images…"}
          </p>
        </div>
        <span className="pill mono">28 × 28 px</span>
      </div>

      <div className="chips" role="tablist" aria-label="Filter samples by digit">
        <button
          type="button"
          className={`chip ${filter === "all" ? "active" : ""}`}
          onClick={() => setFilter("all")}
        >
          All
        </button>
        {Array.from({ length: 10 }, (_, digit) => (
          <button
            type="button"
            key={digit}
            className={`chip mono ${filter === digit ? "active" : ""}`}
            onClick={() => setFilter(digit)}
          >
            {digit}
          </button>
        ))}
      </div>

      <div className="dataset-body">
        <div className="thumb-grid">
          {visible.map(({ pixels, index }) => {
            const wrong = data ? data.labels[index] !== data.preds[index] : false;
            return (
              <button
                type="button"
                key={index}
                className={`thumb ${active === index ? "selected" : ""}`}
                onClick={() => setSelected(index)}
                title={data ? `label ${data.labels[index]} · predicted ${data.labels[index] === data.preds[index] ? data.labels[index] : data.preds[index]}` : ""}
              >
                <SampleCanvas pixels={pixels} size={56} />
                <span className="thumb-label mono">{data?.labels[index]}</span>
                {wrong && <span className="thumb-flag" title="model got this one wrong" />}
              </button>
            );
          })}
          {!data && <p className="muted small">Loading…</p>}
        </div>

        <aside className="sample-detail">
          <div className="detail-figure">
            <SampleCanvas pixels={decoded[active] ?? null} size={132} />
            <span className="detail-tag mono">true label {activeLabel}</span>
          </div>

          <div className="detail-rows">
            <div className="detail-row">
              <span>Model prediction</span>
              <strong className="mono">{data?.preds[active]}</strong>
            </div>
            <div className="detail-row">
              <span>Confidence</span>
              <strong className="mono">{data ? `${(data.confidence[active] * 100).toFixed(1)}%` : "—"}</strong>
            </div>
            <div className="detail-row">
              <span>Result</span>
              <strong className={activeLabel === activePred ? "good" : "bad"}>
                {activeLabel === activePred ? "correct" : "misclassified"}
              </strong>
            </div>
          </div>

          <div className="detail-top3">
            <p className="detail-caption">Top-3</p>
            {(data?.top3[active] ?? []).map((entry) => (
              <div className="mini-bar" key={entry.label}>
                <span className="mono">{entry.label}</span>
                <div className="bar-track slim">
                  <div className="bar-fill" style={{ width: `${Math.max(entry.p * 100, 1)}%` }} />
                </div>
                <span className="mono">{(entry.p * 100).toFixed(1)}%</span>
              </div>
            ))}
          </div>

          <button type="button" className="btn ghost full" onClick={() => onUse(active)} disabled={!data}>
            Load into pad →
          </button>
          <p className="muted small">{data?.source}</p>
        </aside>
      </div>
    </div>
  );
}
