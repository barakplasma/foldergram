import type { FeedItem } from '../types/api';

const FAST_VISUAL_DIMS = 192;

export function l2Normalize(vector: ArrayLike<number>): Float32Array {
  const output = new Float32Array(vector.length);
  let normSq = 0;
  for (let i = 0; i < vector.length; i += 1) {
    const v = Number.isFinite(vector[i]) ? vector[i] : 0;
    output[i] = v;
    normSq += v * v;
  }

  const norm = Math.sqrt(normSq);
  if (norm > 1e-8) {
    for (let i = 0; i < output.length; i += 1) {
      output[i] /= norm;
    }
  }

  return output;
}

export function buildPostMetadataText(item: Pick<FeedItem, 'folderName' | 'folderBreadcrumb' | 'caption' | 'filename' | 'place' | 'mediaType'>): string {
  const parts = [
    item.folderName,
    item.folderBreadcrumb ?? '',
    item.caption ?? '',
    item.place?.name ?? '',
    item.mediaType === 'video' ? 'video reel motion' : 'photo image'
  ]
    .map((part) => part.trim())
    .filter(Boolean);

  return parts.join(' · ');
}

function hashToken(token: string, seed = 2166136261): number {
  let h = seed >>> 0;
  for (let i = 0; i < token.length; i += 1) {
    h ^= token.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function addTextFeatures(target: Float32Array, offset: number, length: number, text: string, weight: number): void {
  const normalized = text.toLocaleLowerCase().replace(/[^\p{L}\p{N}\s]+/gu, ' ').trim();
  if (!normalized) {
    return;
  }

  const tokens = normalized.split(/\s+/).filter((token) => token.length >= 2);
  for (const token of tokens) {
    const bucket = hashToken(token) % length;
    const sign = (hashToken(token, 1337) & 1) === 0 ? 1 : -1;
    target[offset + bucket] += sign * weight;

    if (token.length >= 4) {
      for (let i = 0; i <= token.length - 3; i += 1) {
        const trigram = token.slice(i, i + 3);
        const triBucket = hashToken(trigram, 97) % length;
        const triSign = (hashToken(trigram, 7919) & 1) === 0 ? 1 : -1;
        target[offset + triBucket] += triSign * (weight * 0.35);
      }
    }
  }
}

export async function fetchImageBlob(url: string): Promise<Blob> {
  const response = await fetch(url, { credentials: 'include' });
  if (!response.ok) {
    throw new Error(`Failed to fetch media thumbnail (${response.status})`);
  }
  return response.blob();
}

export async function blobToResizedJpegBase64(blob: Blob, maxDimension = 256): Promise<string> {
  if (typeof createImageBitmap === 'undefined' || typeof document === 'undefined') {
    const buffer = await blob.arrayBuffer();
    const bytes = new Uint8Array(buffer);
    let binary = '';
    for (let i = 0; i < bytes.length; i += 1) {
      binary += String.fromCharCode(bytes[i]);
    }
    return btoa(binary);
  }

  const bitmap = await createImageBitmap(blob);
  try {
    const scale = Math.min(1, maxDimension / Math.max(bitmap.width, bitmap.height, 1));
    const width = Math.max(16, Math.round(bitmap.width * scale));
    const height = Math.max(16, Math.round(bitmap.height * scale));
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      throw new Error('Unable to initialize canvas context for image encoding.');
    }
    ctx.drawImage(bitmap, 0, 0, width, height);
    const dataUrl = canvas.toDataURL('image/jpeg', 0.82);
    const commaIndex = dataUrl.indexOf(',');
    return commaIndex >= 0 ? dataUrl.slice(commaIndex + 1) : dataUrl;
  } finally {
    bitmap.close();
  }
}

/**
 * Computes a fast, deterministic 192-dim perceptual + semantic visual embedding
 * directly in the browser with zero model download.
 * Layout:
 * - [0..63]:   4x4 spatial RGB + luminance grid (16 cells x 4 channels)
 * - [64..95]:  Global HSV color & luminance histogram (24 hue/sat bins + 8 luma bins)
 * - [96..111]: 8-orientation Sobel edge histogram + spatial contrast + aspect signature
 * - [112..191]: Hashed semantic metadata projection (folder, caption, place, media type)
 */
export async function computeFastVisualEmbedding(item: FeedItem, imageBlob?: Blob): Promise<Float32Array> {
  const vector = new Float32Array(FAST_VISUAL_DIMS);

  try {
    const blob = imageBlob ?? (await fetchImageBlob(item.thumbnailUrl));
    if (typeof createImageBitmap !== 'undefined' && typeof document !== 'undefined') {
      const bitmap = await createImageBitmap(blob);
      try {
        const size = 64;
        const canvas = document.createElement('canvas');
        canvas.width = size;
        canvas.height = size;
        const ctx = canvas.getContext('2d', { willReadFrequently: true });
        if (ctx) {
          ctx.drawImage(bitmap, 0, 0, size, size);
          const { data } = ctx.getImageData(0, 0, size, size);

          // 1. 4x4 spatial RGB + luma grid [0..63]
          const cellSize = size / 4;
          const lumaGrid = new Float32Array(size * size);
          const cellCounts = new Float32Array(16);

          for (let y = 0; y < size; y += 1) {
            const cy = Math.min(3, Math.floor(y / cellSize));
            for (let x = 0; x < size; x += 1) {
              const cx = Math.min(3, Math.floor(x / cellSize));
              const idx = (y * size + x) * 4;
              const r = data[idx] / 255;
              const g = data[idx + 1] / 255;
              const b = data[idx + 2] / 255;
              const luma = 0.299 * r + 0.587 * g + 0.114 * b;
              lumaGrid[y * size + x] = luma;

              const cell = cy * 4 + cx;
              cellCounts[cell] += 1;
              vector[cell * 4] += r;
              vector[cell * 4 + 1] += g;
              vector[cell * 4 + 2] += b;
              vector[cell * 4 + 3] += luma;

              // 2. Global HSV & luma histograms [64..95]
              const maxC = Math.max(r, g, b);
              const minC = Math.min(r, g, b);
              const delta = maxC - minC;
              const sat = maxC > 1e-5 ? delta / maxC : 0;
              let hue = 0;
              if (delta > 1e-5) {
                if (maxC === r) hue = ((g - b) / delta + (g < b ? 6 : 0)) / 6;
                else if (maxC === g) hue = ((b - r) / delta + 2) / 6;
                else hue = ((r - g) / delta + 4) / 6;
              }
              const hueBin = Math.min(15, Math.floor(hue * 16));
              const satBin = Math.min(7, Math.floor(sat * 8));
              const lumaBin = Math.min(7, Math.floor(luma * 8));
              vector[64 + hueBin] += 0.5 + sat;
              vector[80 + satBin] += 1;
              vector[88 + lumaBin] += 1;
            }
          }

          for (let c = 0; c < 16; c += 1) {
            const count = Math.max(1, cellCounts[c]);
            vector[c * 4] = (vector[c * 4] / count - 0.5) * 1.4;
            vector[c * 4 + 1] = (vector[c * 4 + 1] / count - 0.5) * 1.4;
            vector[c * 4 + 2] = (vector[c * 4 + 2] / count - 0.5) * 1.4;
            vector[c * 4 + 3] = (vector[c * 4 + 3] / count - 0.5) * 1.4;
          }

          const totalPixels = size * size;
          for (let i = 64; i < 96; i += 1) {
            vector[i] = (vector[i] / totalPixels) * 3.0;
          }

          // 3. Edge orientation & texture histogram [96..111]
          let totalGrad = 0;
          let centerLuma = 0;
          let borderLuma = 0;
          let centerCount = 0;
          let borderCount = 0;
          for (let y = 1; y < size - 1; y += 1) {
            for (let x = 1; x < size - 1; x += 1) {
              const gx =
                -lumaGrid[(y - 1) * size + (x - 1)] +
                lumaGrid[(y - 1) * size + (x + 1)] -
                2 * lumaGrid[y * size + (x - 1)] +
                2 * lumaGrid[y * size + (x + 1)] -
                lumaGrid[(y + 1) * size + (x - 1)] +
                lumaGrid[(y + 1) * size + (x + 1)];
              const gy =
                -lumaGrid[(y - 1) * size + (x - 1)] -
                2 * lumaGrid[(y - 1) * size + x] -
                lumaGrid[(y - 1) * size + (x + 1)] +
                lumaGrid[(y + 1) * size + (x - 1)] +
                2 * lumaGrid[(y + 1) * size + x] +
                lumaGrid[(y + 1) * size + (x + 1)];
              const mag = Math.hypot(gx, gy);
              totalGrad += mag;
              const angle = (Math.atan2(gy, gx) + Math.PI) / (2 * Math.PI);
              const bin = Math.min(7, Math.floor(angle * 8));
              vector[96 + bin] += mag;

              const isCenter = x >= 16 && x < 48 && y >= 16 && y < 48;
              if (isCenter) {
                centerLuma += lumaGrid[y * size + x];
                centerCount += 1;
              } else {
                borderLuma += lumaGrid[y * size + x];
                borderCount += 1;
              }
            }
          }

          const gradNorm = Math.max(1, totalGrad);
          for (let b = 0; b < 8; b += 1) {
            vector[96 + b] = (vector[96 + b] / gradNorm) * 2.5;
          }
          vector[104] = Math.min(2, totalGrad / totalPixels);
          vector[105] = centerLuma / Math.max(1, centerCount) - borderLuma / Math.max(1, borderCount);
          vector[106] = item.height > 0 ? Math.tanh(Math.log(Math.max(0.25, item.width / item.height))) : 0;
          vector[107] = item.mediaType === 'video' ? 0.6 : -0.3;
        }
      } finally {
        bitmap.close();
      }
    }
  } catch {
    // Fall back gracefully to metadata features if image pixel extraction is unavailable.
  }

  // 4. Semantic metadata projection [112..191]
  addTextFeatures(vector, 112, 80, buildPostMetadataText(item), 0.35);

  return l2Normalize(vector);
}
