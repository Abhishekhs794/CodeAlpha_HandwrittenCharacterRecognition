import { useState } from "react";
import type { MetricsFile, SplitMetrics } from "../lib/types";

interface EvaluationPanelProps {
  metrics: MetricsFile | null;
}

const pct = (value: number) => `${(value * 100).toFixed(2)}%`;

function Sparkline({ metrics }: { metrics: MetricsFile }) {
  const width = 320;
  const height = 96;
  const padding = 6;
  const series = [
    { key: "mnistAcc" as const, label: "MNIST test", color: "#1e40af" },
    { key: "lettersAcc" as const, label: "EMNIST test", color: "#78716c" },
    { key: "trainAcc" as const, label: "Train batch", color: "#b45309" },
  ];
  const values = metrics.history.flatMap((record) => [
    record.mnistAcc,
    record.lettersAcc,
    record.trainAcc,
  ]);
  const min = Math.min(...values) - 0.01;
  const max = Math.max(...values);
  const x = (index: number) =>
    padding + (index / Math.max(metrics.history.length - 1, 1)) * (width - padding * 2);
  const y = (value: number) =>
    height - padding - ((value - min) / Math.max(max - min, 0.001)) * (height - padding * 2);

  return (
    <div className="sparkline">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Accuracy per training epoch">
        {[0, 0.5, 1].map((tick) => (
          <line
            key={tick}
            x1={padding}
            x2={width - padding}
            y1={padding + tick * (height - padding * 2)}
            y2={padding + tick * (height - padding * 2)}
            className="spark-grid"
          />
        ))}
        {series.map((entry) => (
          <polyline
            key={entry.key}
            fill="none"
            stroke={entry.color}
            strokeWidth={1.5}
            strokeLinejoin="round"
            strokeLinecap="round"
            points={metrics.history
              .map((record, index) => `${x(index)},${y(record[entry.key])}`)
              .join(" ")}
          />
        ))}
      </svg>
      <div className="spark-legend">
        {series.map((entry) => (
          <span key={entry.key}>
            <i style={{ background: entry.color }} />
            {entry.label}
          </span>
        ))}
      </div>
    </div>
  );
}

function ConfusionMatrix({ split }: { split: SplitMetrics }) {
  const max = Math.max(...split.confusion.flat());
  const labels = split.perClass.map((entry) => entry.label);
  const compact = labels.length > 12;

  return (
    <div className="matrix-wrap">
      <div
        className={`matrix ${compact ? "compact" : ""}`}
        style={{ gridTemplateColumns: `28px repeat(${labels.length}, minmax(0, 1fr))` }}
      >
        <div />
        {labels.map((label) => (
          <div className="matrix-axis" key={`col-${label}`}>
            {label}
          </div>
        ))}
        {split.confusion.map((row, rowIndex) => (
          <div className="matrix-row" key={`row-${labels[rowIndex]}`}>
            <div className="matrix-axis row-axis">{labels[rowIndex]}</div>
            {row.map((count, colIndex) => {
              const ratio = count / max;
              const diagonal = rowIndex === colIndex;
              return (
                <div
                  key={`${rowIndex}-${colIndex}`}
                  className={`matrix-cell ${diagonal ? "diagonal" : ""}`}
                  style={{
                    background: count
                      ? `rgba(${diagonal ? "30, 64, 175" : "185, 28, 28"}, ${(0.1 + ratio * 0.9).toFixed(3)})`
                      : "rgba(28, 25, 23, 0.035)",
                  }}
                  title={`true ${labels[rowIndex]} · predicted ${labels[colIndex]}: ${count}`}
                >
                  {!compact && count > 0 ? count : ""}
                </div>
              );
            })}
          </div>
        ))}
      </div>
      <p className="matrix-legend muted small">
        Rows are the true label, columns the prediction. Diagonal cells are correct calls.
      </p>
    </div>
  );
}

export default function EvaluationPanel({ metrics }: EvaluationPanelProps) {
  const [split, setSplit] = useState<"digits" | "letters">("digits");

  if (!metrics) {
    return (
      <div className="card eval-card">
        <p className="muted">Loading evaluation results…</p>
      </div>
    );
  }

  const active = split === "digits" ? metrics.digits : metrics.letters;
  const setName = split === "digits" ? "MNIST test" : "EMNIST Letters test";

  return (
    <div className="card eval-card">
      <div className="card-head">
        <div>
          <h2>CNN model evaluation</h2>
          <p className="card-sub">
            {setName} · {active.support.toLocaleString("en-US")} held-out images · never seen during
            training
          </p>
        </div>
        <div className="segmented" role="tablist" aria-label="Evaluation set">
          <button
            type="button"
            role="tab"
            aria-selected={split === "digits"}
            className={split === "digits" ? "active" : ""}
            onClick={() => setSplit("digits")}
          >
            Digits
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={split === "letters"}
            className={split === "letters" ? "active" : ""}
            onClick={() => setSplit("letters")}
          >
            Letters
          </button>
        </div>
      </div>

      <div className="metric-cards">
        <div className="metric-card">
          <span className="metric-label">Accuracy</span>
          <strong className="metric-value">{pct(active.accuracy)}</strong>
          <span className="metric-note">
            {Math.round(active.accuracy * active.support).toLocaleString("en-US")} /{" "}
            {active.support.toLocaleString("en-US")} correct
          </span>
        </div>
        <div className="metric-card">
          <span className="metric-label">Precision</span>
          <strong className="metric-value">{pct(active.macro.precision)}</strong>
          <span className="metric-note">macro over {active.perClass.length} classes</span>
        </div>
        <div className="metric-card">
          <span className="metric-label">Recall</span>
          <strong className="metric-value">{pct(active.macro.recall)}</strong>
          <span className="metric-note">macro over {active.perClass.length} classes</span>
        </div>
        <div className="metric-card">
          <span className="metric-label">F1-score</span>
          <strong className="metric-value">{pct(active.macro.f1)}</strong>
          <span className="metric-note">weighted F1 {pct(active.weighted.f1)}</span>
        </div>
      </div>

      <div className="eval-grid">
        <div className="eval-block">
          <div className="block-head">
            <h3>Per-class scores</h3>
            <span className="muted small">precision · recall · F1</span>
          </div>
          <div className="class-table">
            <div className="class-row head">
              <span>Class</span>
              <span>Precision</span>
              <span>Recall</span>
              <span>F1</span>
              <span>Support</span>
            </div>
            {active.perClass.map((entry) => (
              <div className="class-row" key={entry.label}>
                <span className="class-label mono">{entry.label}</span>
                <span className="class-cell">
                  <span className="mono">{pct(entry.precision)}</span>
                  <span className="micro-bar">
                    <i style={{ width: `${entry.precision * 100}%` }} />
                  </span>
                </span>
                <span className="class-cell">
                  <span className="mono">{pct(entry.recall)}</span>
                  <span className="micro-bar">
                    <i style={{ width: `${entry.recall * 100}%` }} />
                  </span>
                </span>
                <span className="class-cell">
                  <span className="mono">{pct(entry.f1)}</span>
                  <span className="micro-bar">
                    <i style={{ width: `${entry.f1 * 100}%` }} />
                  </span>
                </span>
                <span className="mono muted">{entry.support}</span>
              </div>
            ))}
          </div>
        </div>

        <div className="eval-block">
          <div className="block-head">
            <h3>Confusion matrix</h3>
            <span className="muted small">{split === "digits" ? "10 × 10" : "26 × 26"}</span>
          </div>
          <ConfusionMatrix split={active} />
        </div>
      </div>

      <div className="eval-footer">
        <div className="training-block">
          <h3>Training run</h3>
          <div className="training-grid">
            <span>Training images</span>
            <strong className="mono">{metrics.training.trainSize.toLocaleString("en-US")}</strong>
            <span>MNIST / EMNIST</span>
            <strong className="mono">
              {metrics.training.mnistTrain.toLocaleString("en-US")} /{" "}
              {metrics.training.emnistTrain.toLocaleString("en-US")}
            </strong>
            <span>Parameters</span>
            <strong className="mono">{metrics.training.parameters.toLocaleString("en-US")}</strong>
            <span>Optimizer</span>
            <strong className="mono">
              {metrics.training.optimizer} · lr {metrics.training.learningRate}
            </strong>
            <span>Epochs / batch</span>
            <strong className="mono">
              {metrics.training.epochs} / {metrics.training.batchSize}
            </strong>
            <span>Augmentation</span>
            <strong>{metrics.training.augmentation}</strong>
            <span>Wall clock</span>
            <strong className="mono">{Math.round(metrics.training.durationSec)}s</strong>
          </div>
        </div>
        <div className="history-block">
          <div className="block-head">
            <h3>Accuracy per epoch</h3>
            <span className="muted small">
              final loss {metrics.history[metrics.history.length - 1]?.trainLoss.toFixed(3)}
            </span>
          </div>
          <Sparkline metrics={metrics} />
        </div>
      </div>
    </div>
  );
}
