import { useCallback, useEffect, useRef, useState } from "react";
import DrawPad from "./components/DrawPad";
import PredictionPanel from "./components/PredictionPanel";
import DatasetViewer from "./components/DatasetViewer";
import EvaluationPanel from "./components/EvaluationPanel";
import { loadModel, type CnnModel, type Prediction } from "./lib/model";
import { canvasToMnistTensor, decodePixels, drawPixelsToPad, padHasInk } from "./lib/preprocess";
import type { MetricsFile, SampleFile } from "./lib/types";

const ARCH_ROWS: [string, string, string, string][] = [
  ["1", "Input", "28 × 28 × 1", "0"],
  ["2", "Convolution 3×3 · 12 filters · ReLU", "28 × 28 × 12", "120"],
  ["3", "Max pool 2×2", "14 × 14 × 12", "0"],
  ["4", "Convolution 3×3 · 24 filters · ReLU", "14 × 14 × 24", "2,616"],
  ["5", "Max pool 2×2", "7 × 7 × 24", "0"],
  ["6", "Flatten", "1,176", "0"],
  ["7", "Dense 128 · ReLU", "128", "150,656"],
  ["8", "Dense 36 · softmax", "36", "4,644"],
];

export default function App() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const modelRef = useRef<CnnModel | null>(null);
  const [modelReady, setModelReady] = useState(false);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [preview, setPreview] = useState<Uint8Array | null>(null);
  const [hasInk, setHasInk] = useState(false);
  const [predicting, setPredicting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [metrics, setMetrics] = useState<MetricsFile | null>(null);
  const [samples, setSamples] = useState<SampleFile | null>(null);

  useEffect(() => {
    let cancelled = false;
    const json = async (url: string) => {
      const response = await fetch(url);
      if (!response.ok) throw new Error(`${url} → ${response.status}`);
      return response.json();
    };

    (async () => {
      try {
        const [model, metricsData, sampleData] = await Promise.all([
          loadModel(),
          json("/data/metrics.json") as Promise<MetricsFile>,
          json("/data/samples.json") as Promise<SampleFile>,
        ]);
        if (cancelled) return;
        modelRef.current = model;
        setMetrics(metricsData);
        setSamples(sampleData);
        setModelReady(true);
      } catch (caught) {
        if (cancelled) return;
        setLoadError(caught instanceof Error ? caught.message : "Could not load the model");
      }
    })();

    return () => {
      cancelled = true;
    };
  }, []);

  const runPrediction = useCallback(() => {
    const canvas = canvasRef.current;
    const model = modelRef.current;
    if (!canvas || !model) return;
    const tensor = canvasToMnistTensor(canvas);
    if (!tensor) {
      setError("Nothing to read yet — draw a digit or a letter first.");
      return;
    }
    setError(null);
    setPredicting(true);
    window.setTimeout(() => {
      const result = model.predict(tensor.input);
      setPrediction(result);
      setPreview(tensor.preview);
      setHasInk(true);
      setPredicting(false);
    }, 40);
  }, []);

  const handleStroke = useCallback(() => {
    const canvas = canvasRef.current;
    if (canvas) setHasInk(padHasInk(canvas));
    setError(null);
  }, []);

  const handleClear = useCallback(() => {
    setPrediction(null);
    setPreview(null);
    setHasInk(false);
    setError(null);
  }, []);

  const useSample = useCallback(
    (index: number) => {
      const canvas = canvasRef.current;
      if (!canvas || !samples) return;
      drawPixelsToPad(canvas, decodePixels(samples.images[index]));
      setHasInk(true);
      document.getElementById("recognize")?.scrollIntoView({ behavior: "smooth", block: "start" });
      runPrediction();
    },
    [samples, runPrediction]
  );

  return (
    <div className="app">
      <header className="masthead">
        <div className="masthead-row">
          <span className="kicker mono">Handwriting recognition · CNN</span>
          <nav className="masthead-nav">
            <a href="#recognize">Recognize</a>
            <a href="#dataset">Dataset</a>
            <a href="#evaluation">Evaluation</a>
          </nav>
        </div>
        <h1>
          Handwritten Digit &amp; Character Recognition{" "}
          <span className="title-dataset">(MNIST / EMNIST)</span>
        </h1>
        <p className="masthead-facts mono">
          <span>36 output classes</span>
          <span>
            {metrics ? metrics.training.parameters.toLocaleString("en-US") : "158,036"} parameters
          </span>
          <span>local inference · no uploads</span>
        </p>
      </header>

      <main id="top">
        {loadError && (
          <p className="load-error">
            Could not load model files ({loadError}). Run <code>bun run dev</code> from the project
            root so <code>/data/*.json</code> is served.
          </p>
        )}

        <section id="recognize" className="recognize-section">
          <div className="recognize-grid">
            <DrawPad
              canvasRef={canvasRef}
              onPredict={runPrediction}
              onClear={handleClear}
              onStroke={handleStroke}
              hasInk={hasInk}
              modelReady={modelReady}
              predicting={predicting}
            />
            <PredictionPanel
              prediction={prediction}
              preview={preview}
              modelReady={modelReady}
              error={error}
            />
          </div>
          <p className="section-note muted small">
            The network sees exactly what the training pipeline saw: the stroke is cropped, scaled
            into a 20&times;20 box and centred by mass before a 28&times;28 forward pass.
          </p>
        </section>

        <section className="architecture" aria-labelledby="architecture-title">
          <div className="arch-head">
            <h2 id="architecture-title">Network architecture</h2>
            <span className="muted small mono">PyTorch export · float32 weights</span>
          </div>
          <table className="arch-table">
            <thead>
              <tr>
                <th scope="col">Stage</th>
                <th scope="col">Layer</th>
                <th scope="col">Output</th>
                <th scope="col">Parameters</th>
              </tr>
            </thead>
            <tbody>
              {ARCH_ROWS.map(([stage, layer, output, params]) => (
                <tr key={stage}>
                  <td className="mono">{stage}</td>
                  <td>{layer}</td>
                  <td className="mono num">{output}</td>
                  <td className="mono num">{params}</td>
                </tr>
              ))}
            </tbody>
            <tfoot>
              <tr>
                <td colSpan={3}>Total trainable parameters</td>
                <td className="mono num">158,036</td>
              </tr>
            </tfoot>
          </table>
        </section>

        <section id="dataset" className="section">
          <DatasetViewer data={samples} onUse={useSample} />
        </section>

        <section id="evaluation" className="section">
          <EvaluationPanel metrics={metrics} />
        </section>
      </main>

      <footer className="footer">
        <p className="muted small">
          Trained offline in PyTorch on MNIST and EMNIST Letters. Weights are exported as float32
          and evaluated with a hand-written TypeScript CNN runtime.
        </p>
        <p className="footer-meta mono small">
          {metrics
            ? `${metrics.training.trainSize.toLocaleString("en-US")} training images · ${Math.round(
                metrics.training.durationSec
              )} s`
            : ""}
        </p>
      </footer>
    </div>
  );
}
