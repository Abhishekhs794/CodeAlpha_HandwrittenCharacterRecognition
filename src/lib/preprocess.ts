/**
 * Turns the drawing canvas into the exact 28x28 tensor MNIST-style models expect:
 * crop to the ink, scale the longest side into a 20px box, centre by centre of mass.
 */

export const PAD_PIXELS = 560;

export function paintPadBackground(ctx: CanvasRenderingContext2D) {
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = "#08090c";
  ctx.fillRect(0, 0, PAD_PIXELS, PAD_PIXELS);
  ctx.restore();
}

export function resetPad(canvas: HTMLCanvasElement) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  paintPadBackground(ctx);
}

/** Nearest-neighbour free 28x28 raster of a pixel buffer (white ink on black). */
export function drawPixelsToPad(canvas: HTMLCanvasElement, pixels: Uint8Array) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  paintPadBackground(ctx);

  const tile = document.createElement("canvas");
  tile.width = 28;
  tile.height = 28;
  const tileCtx = tile.getContext("2d")!;
  const image = tileCtx.createImageData(28, 28);
  for (let i = 0; i < 784; i += 1) {
    const v = pixels[i];
    image.data[i * 4] = v;
    image.data[i * 4 + 1] = v;
    image.data[i * 4 + 2] = v;
    image.data[i * 4 + 3] = 255;
  }
  tileCtx.putImageData(image, 0, 0);

  const target = PAD_PIXELS * 0.68;
  const offset = (PAD_PIXELS - target) / 2;
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(tile, offset, offset, target, target);
}

export function padHasInk(canvas: HTMLCanvasElement): boolean {
  const ctx = canvas.getContext("2d");
  if (!ctx) return false;
  const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
  for (let i = 0; i < data.length; i += 4) {
    if (data[i] > 24) return true;
  }
  return false;
}

/** Returns a 784-value [0,1] tensor plus the 28x28 buffer for previewing. */
export function canvasToMnistTensor(canvas: HTMLCanvasElement): { input: Float32Array; preview: Uint8Array } | null {
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  const { width, height } = canvas;
  const { data } = ctx.getImageData(0, 0, width, height);

  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      if (data[(y * width + x) * 4] > 24) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < 0) return null;

  const boxW = maxX - minX + 1;
  const boxH = maxY - minY + 1;
  const scale = 20 / Math.max(boxW, boxH);

  const small = document.createElement("canvas");
  small.width = 28;
  small.height = 28;
  const sctx = small.getContext("2d")!;
  sctx.fillStyle = "#000";
  sctx.fillRect(0, 0, 28, 28);
  sctx.imageSmoothingEnabled = true;
  sctx.imageSmoothingQuality = "high";
  const drawW = boxW * scale;
  const drawH = boxH * scale;
  sctx.drawImage(canvas, minX, minY, boxW, boxH, (28 - drawW) / 2, (28 - drawH) / 2, drawW, drawH);

  const raw = sctx.getImageData(0, 0, 28, 28).data;
  const grid = new Float32Array(784);
  let mass = 0;
  let cx = 0;
  let cy = 0;
  for (let y = 0; y < 28; y += 1) {
    for (let x = 0; x < 28; x += 1) {
      const v = raw[(y * 28 + x) * 4] / 255;
      grid[y * 28 + x] = v;
      mass += v;
      cx += v * x;
      cy += v * y;
    }
  }
  if (mass === 0) return null;

  // Shift so the centre of mass sits at the middle of the frame (13.5, 13.5).
  const shiftX = 13.5 - cx / mass;
  const shiftY = 13.5 - cy / mass;
  const shifted = new Float32Array(784);
  const ix = Math.trunc(shiftX);
  const iy = Math.trunc(shiftY);
  const fx = shiftX - ix;
  const fy = shiftY - iy;
  for (let y = 0; y < 28; y += 1) {
    for (let x = 0; x < 28; x += 1) {
      const sample = (sy: number, sx: number) => {
        const yy = y + sy;
        const xx = x + sx;
        return yy >= 0 && yy < 28 && xx >= 0 && xx < 28 ? grid[yy * 28 + xx] : 0;
      };
      const value =
        sample(iy, ix) * (1 - fy) * (1 - fx) +
        sample(iy, ix + 1) * (1 - fy) * fx +
        sample(iy + 1, ix) * fy * (1 - fx) +
        sample(iy + 1, ix + 1) * fy * fx;
      shifted[y * 28 + x] = value;
    }
  }

  return { input: shifted, preview: Uint8Array.from(shifted, (v) => Math.round(v * 255)) };
}

export function decodePixels(b64: string): Uint8Array {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  return bytes;
}
