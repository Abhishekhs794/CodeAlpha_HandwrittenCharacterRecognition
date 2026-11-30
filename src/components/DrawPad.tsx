import { useEffect, useRef, useState } from "react";
import type { RefObject } from "react";
import { PAD_PIXELS, paintPadBackground, resetPad } from "../lib/preprocess";

interface DrawPadProps {
  canvasRef: RefObject<HTMLCanvasElement>;
  onPredict: () => void;
  onClear: () => void;
  onStroke: () => void;
  hasInk: boolean;
  modelReady: boolean;
  predicting: boolean;
}

export default function DrawPad({
  canvasRef,
  onPredict,
  onClear,
  onStroke,
  hasInk,
  modelReady,
  predicting,
}: DrawPadProps) {
  const [brush, setBrush] = useState(20);
  const brushRef = useRef(brush);
  const drawing = useRef(false);
  const last = useRef<{ x: number; y: number } | null>(null);

  brushRef.current = brush;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    paintPadBackground(ctx);
  }, [canvasRef]);

  const toCanvasPoint = (event: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = event.currentTarget;
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((event.clientX - rect.left) / rect.width) * canvas.width,
      y: ((event.clientY - rect.top) / rect.height) * canvas.height,
    };
  };

  const strokeTo = (point: { x: number; y: number }) => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    const width = brushRef.current * (PAD_PIXELS / 320);
    ctx.strokeStyle = "#f4f7fb";
    ctx.fillStyle = "#f4f7fb";
    ctx.lineWidth = width;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    const previous = last.current;
    if (!previous) {
      ctx.beginPath();
      ctx.arc(point.x, point.y, width / 2, 0, Math.PI * 2);
      ctx.fill();
    } else {
      ctx.beginPath();
      ctx.moveTo(previous.x, previous.y);
      ctx.lineTo(point.x, point.y);
      ctx.stroke();
    }
    last.current = point;
  };

  const handleDown = (event: React.PointerEvent<HTMLCanvasElement>) => {
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    drawing.current = true;
    last.current = null;
    strokeTo(toCanvasPoint(event));
    onStroke();
  };

  const handleMove = (event: React.PointerEvent<HTMLCanvasElement>) => {
    if (!drawing.current) return;
    event.preventDefault();
    strokeTo(toCanvasPoint(event));
  };

  const handleUp = (event: React.PointerEvent<HTMLCanvasElement>) => {
    if (!drawing.current) return;
    drawing.current = false;
    last.current = null;
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
    onStroke();
  };

  const clear = () => {
    const canvas = canvasRef.current;
    if (canvas) resetPad(canvas);
    onClear();
  };

  return (
    <div className="card pad-card">
      <div className="card-head">
        <div>
          <h2>Drawing pad</h2>
          <p className="card-sub">One glyph per prediction — digits 0–9 or letters A–Z</p>
        </div>
        <span className="pill mono">28 × 28</span>
      </div>

      <div className="pad-shell">
        <canvas
          ref={canvasRef}
          className="pad"
          width={PAD_PIXELS}
          height={PAD_PIXELS}
          onPointerDown={handleDown}
          onPointerMove={handleMove}
          onPointerUp={handleUp}
          onPointerLeave={handleUp}
          onPointerCancel={handleUp}
        />
        <div className="pad-grid" aria-hidden="true" />
        {!hasInk && (
          <div className="pad-hint" aria-hidden="true">
            <span className="pad-hint-glyph">A</span>
            <span>draw here with your mouse or finger</span>
          </div>
        )}
      </div>

      <div className="pad-tools">
        <label className="brush-control">
          <span>Brush</span>
          <input
            type="range"
            min={8}
            max={40}
            step={2}
            value={brush}
            onChange={(event) => setBrush(Number(event.target.value))}
            aria-label="Brush size"
          />
          <span className="mono brush-value">{brush}px</span>
        </label>
        <div className="pad-actions">
          <button className="btn ghost" type="button" onClick={clear} disabled={!hasInk}>
            Clear
          </button>
          <button
            className="btn primary"
            type="button"
            onClick={onPredict}
            disabled={!modelReady || predicting}
          >
            {predicting ? "Reading" : "Predict"}
            <span className="btn-arrow" aria-hidden="true">
              →
            </span>
          </button>
        </div>
      </div>
    </div>
  );
}
