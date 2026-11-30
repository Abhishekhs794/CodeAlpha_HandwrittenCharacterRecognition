/**
 * Minimal CNN runtime for the exported GlyphNet weights.
 * Mirrors the PyTorch forward pass:
 *   conv(1->12,3,pad1) -> relu -> maxpool2
 *   conv(12->24,3,pad1) -> relu -> maxpool2
 *   flatten -> linear(1176->128) -> relu -> linear(128->36)
 */

export interface ModelFile {
  arch: {
    conv: { channels: number; kernel: number; padding: number }[];
    hidden: number;
    classes: number;
    input: number;
  };
  classes: string[];
  normalization: { mean: number; std: number };
  params: Record<string, { shape: number[]; data: string }>;
}

export interface Prediction {
  /** Sorted best-first list of class indices and probabilities. */
  ranked: { index: number; label: string; probability: number }[];
  top: { index: number; label: string; probability: number };
  /** Probability of every class, in class order. */
  probabilities: Float32Array;
  latencyMs: number;
}

function decodeFloat32(b64: string): Float32Array {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

interface Layer {
  weight: Float32Array;
  bias: Float32Array;
}

interface Activation {
  data: Float32Array;
  channels: number;
  height: number;
  width: number;
}

function conv2d(
  input: Float32Array,
  inChannels: number,
  height: number,
  width: number,
  layer: Layer,
  outChannels: number,
  kernel: number,
  padding: number
): { data: Float32Array; height: number; width: number; channels: number } {
  const outH = height + padding * 2 - kernel + 1;
  const outW = width + padding * 2 - kernel + 1;
  const out = new Float32Array(outChannels * outH * outW);

  for (let oc = 0; oc < outChannels; oc += 1) {
    const bias = layer.bias[oc];
    const kernelBase = oc * inChannels * kernel * kernel;
    for (let y = 0; y < outH; y += 1) {
      for (let x = 0; x < outW; x += 1) {
        let sum = bias;
        for (let ic = 0; ic < inChannels; ic += 1) {
          const inputBase = ic * height * width;
          const weightBase = kernelBase + ic * kernel * kernel;
          for (let ky = 0; ky < kernel; ky += 1) {
            const iy = y + ky - padding;
            if (iy < 0 || iy >= height) continue;
            const rowBase = inputBase + iy * width;
            const wRow = weightBase + ky * kernel;
            for (let kx = 0; kx < kernel; kx += 1) {
              const ix = x + kx - padding;
              if (ix < 0 || ix >= width) continue;
              sum += input[rowBase + ix] * layer.weight[wRow + kx];
            }
          }
        }
        out[(oc * outH + y) * outW + x] = sum > 0 ? sum : 0; // ReLU fused
      }
    }
  }
  return { data: out, height: outH, width: outW, channels: outChannels };
}

function maxPool2(
  input: Float32Array,
  channels: number,
  height: number,
  width: number
): { data: Float32Array; height: number; width: number; channels: number } {
  const outH = Math.floor(height / 2);
  const outW = Math.floor(width / 2);
  const out = new Float32Array(channels * outH * outW);
  for (let c = 0; c < channels; c += 1) {
    for (let y = 0; y < outH; y += 1) {
      for (let x = 0; x < outW; x += 1) {
        const y0 = y * 2;
        const x0 = x * 2;
        const base = c * height * width;
        const a = input[base + y0 * width + x0];
        const b = input[base + y0 * width + x0 + 1];
        const d = input[base + (y0 + 1) * width + x0];
        const e = input[base + (y0 + 1) * width + x0 + 1];
        out[(c * outH + y) * outW + x] = Math.max(a, b, d, e);
      }
    }
  }
  return { data: out, height: outH, width: outW, channels };
}

export class CnnModel {
  readonly classes: string[];
  private readonly normalization: { mean: number; std: number };
  private readonly convs: { layer: Layer; channels: number; kernel: number; padding: number }[] = [];
  private readonly fc1: Layer;
  private readonly fc2: Layer;
  private readonly hidden: number;

  constructor(file: ModelFile) {
    const p = file.params;
    this.classes = file.classes;
    this.normalization = file.normalization;
    file.arch.conv.forEach((c, i) => {
      const n = i + 1;
      this.convs.push({
        channels: c.channels,
        kernel: c.kernel,
        padding: c.padding,
        layer: {
          weight: decodeFloat32(p[`conv${n}.weight`].data),
          bias: decodeFloat32(p[`conv${n}.bias`].data),
        },
      });
    });
    this.hidden = file.arch.hidden;
    this.fc1 = {
      weight: decodeFloat32(p["fc1.weight"].data),
      bias: decodeFloat32(p["fc1.bias"].data),
    };
    this.fc2 = {
      weight: decodeFloat32(p["fc2.weight"].data),
      bias: decodeFloat32(p["fc2.bias"].data),
    };
  }

  /** input: 784 values in [0,1], row-major 28x28 (MNIST convention). */
  predict(input: Float32Array): Prediction {
    const start = performance.now();
    const size = 28;
    const normalized = new Float32Array(input.length);
    for (let i = 0; i < input.length; i += 1) {
      normalized[i] = (input[i] - this.normalization.mean) / this.normalization.std;
    }

    let act: Activation = { data: normalized, channels: 1, height: size, width: size };
    for (const conv of this.convs) {
      act = conv2d(
        act.data,
        act.channels,
        act.height,
        act.width,
        conv.layer,
        conv.channels,
        conv.kernel,
        conv.padding
      );
      act = maxPool2(act.data, act.channels, act.height, act.width);
    }

    // Fully connected block, PyTorch flatten order is (channel, y, x).
    const features = act.data;
    const hidden = new Float32Array(this.hidden);
    for (let h = 0; h < this.hidden; h += 1) {
      let sum = this.fc1.bias[h];
      const row = h * features.length;
      for (let f = 0; f < features.length; f += 1) sum += features[f] * this.fc1.weight[row + f];
      hidden[h] = sum > 0 ? sum : 0;
    }

    const nClasses = this.classes.length;
    const logits = new Float32Array(nClasses);
    for (let c = 0; c < nClasses; c += 1) {
      let sum = this.fc2.bias[c];
      const row = c * this.hidden;
      for (let h = 0; h < this.hidden; h += 1) sum += hidden[h] * this.fc2.weight[row + h];
      logits[c] = sum;
    }

    let max = -Infinity;
    for (let c = 0; c < nClasses; c += 1) if (logits[c] > max) max = logits[c];
    let total = 0;
    const probabilities = new Float32Array(nClasses);
    for (let c = 0; c < nClasses; c += 1) {
      const e = Math.exp(logits[c] - max);
      probabilities[c] = e;
      total += e;
    }
    for (let c = 0; c < nClasses; c += 1) probabilities[c] /= total;

    const ranked = Array.from(probabilities, (probability, index) => ({
      index,
      label: this.classes[index],
      probability,
    })).sort((a, b) => b.probability - a.probability);

    return {
      ranked,
      top: ranked[0],
      probabilities,
      latencyMs: performance.now() - start,
    };
  }
}

export async function loadModel(url = "/data/model.json"): Promise<CnnModel> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not load model weights (${response.status})`);
  return new CnnModel((await response.json()) as ModelFile);
}
