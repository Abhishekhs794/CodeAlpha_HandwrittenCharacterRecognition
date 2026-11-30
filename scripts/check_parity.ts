/**
 * Verifies the TypeScript CNN runtime against PyTorch's outputs.
 * Usage: bun scripts/check_parity.ts
 */
import { readFileSync } from "node:fs";
import { CnnModel, type ModelFile } from "../src/lib/model";

const modelFile = JSON.parse(readFileSync("public/data/model.json", "utf8")) as ModelFile;
const parity = JSON.parse(readFileSync("scripts/parity.json", "utf8")) as {
  inputs: number[][];
  probs: number[][];
  labels: number[];
};

const model = new CnnModel(modelFile);

let worst = 0;
parity.inputs.forEach((values, i) => {
  const result = model.predict(Float32Array.from(values));
  const reference = parity.probs[i];
  let diff = 0;
  for (let c = 0; c < reference.length; c += 1) {
    diff = Math.max(diff, Math.abs(result.probabilities[c] - reference[c]));
  }
  worst = Math.max(worst, diff);
  console.log(
    `sample ${i}: label ${parity.labels[i]}  ts=${result.top.label} (${(
      result.top.probability * 100
    ).toFixed(2)}%)  py=${(
      Math.max(...reference) * 100
    ).toFixed(2)}%  max|Δp|=${diff.toExponential(2)}  ${(result.latencyMs).toFixed(1)}ms`
  );
});

console.log(`\nworst absolute probability difference: ${worst.toExponential(2)}`);
if (worst > 1e-4) {
  console.error("FAIL: TypeScript runtime does not match PyTorch");
  process.exit(1);
}
console.log("PASS: TypeScript runtime matches PyTorch");
