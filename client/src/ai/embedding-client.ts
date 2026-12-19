import { requestJson } from '../api/http';
import type { FeedItem } from '../types/api';
import {
  type AlgorithmSettings,
  type LocalEmbeddingModelId,
  type ModelLoadProgress
} from './types';
import {
  blobToResizedJpegBase64,
  buildPostMetadataText,
  computeFastVisualEmbedding,
  fetchImageBlob,
  l2Normalize
} from './visual-descriptor';

interface WorkerProgressEvent {
  type: 'progress';
  modelId: string;
  status: 'loading' | 'ready';
  progress: number;
  file?: string;
  device?: 'webgpu' | 'wasm';
}

interface WorkerResultEvent {
  type: 'result';
  requestId: number;
  vector: Float32Array;
  device?: 'webgpu' | 'wasm';
}

interface WorkerPreloadedEvent {
  type: 'preloaded';
  requestId: number;
  modelId: string;
  device?: 'webgpu' | 'wasm';
}

interface WorkerErrorEvent {
  type: 'error';
  requestId: number;
  error: string;
}

type WorkerEvent = WorkerProgressEvent | WorkerResultEvent | WorkerPreloadedEvent | WorkerErrorEvent;

let workerInstance: Worker | null = null;
let nextRequestId = 1;
const pendingWorkerRequests = new Map<
  number,
  {
    resolve: (value: Float32Array | null) => void;
    reject: (error: Error) => void;
  }
>();
let progressListener: ((progress: ModelLoadProgress) => void) | null = null;

export function setModelProgressListener(listener: ((progress: ModelLoadProgress) => void) | null): void {
  progressListener = listener;
}

function getOrCreateWorker(): Worker {
  if (workerInstance) {
    return workerInstance;
  }

  if (typeof Worker === 'undefined') {
    throw new Error('Web Workers are not supported in this environment.');
  }

  const worker = new Worker(new URL('./embedding.worker.ts', import.meta.url), { type: 'module' });
  worker.addEventListener('message', (event: MessageEvent<WorkerEvent>) => {
    const data = event.data;
    if (data.type === 'progress') {
      progressListener?.({
        status: data.status,
        progress: data.progress,
        file: data.file,
        device: data.device
      });
      return;
    }

    const pending = pendingWorkerRequests.get(data.requestId);
    if (!pending) {
      return;
    }
    pendingWorkerRequests.delete(data.requestId);

    if (data.type === 'result') {
      pending.resolve(data.vector);
    } else if (data.type === 'preloaded') {
      pending.resolve(null);
    } else if (data.type === 'error') {
      progressListener?.({
        status: 'error',
        progress: 0,
        error: data.error
      });
      pending.reject(new Error(data.error));
    }
  });

  worker.addEventListener('error', (event) => {
    const err = new Error(event.message || 'Browser AI worker crashed.');
    progressListener?.({ status: 'error', progress: 0, error: err.message });
    for (const pending of pendingWorkerRequests.values()) {
      pending.reject(err);
    }
    pendingWorkerRequests.clear();
    workerInstance = null;
  });

  workerInstance = worker;
  return worker;
}

export async function preloadLocalModel(modelId: LocalEmbeddingModelId): Promise<void> {
  if (modelId === 'browser-fast-visual') {
    progressListener?.({ status: 'ready', progress: 100, device: 'canvas' });
    return;
  }

  const worker = getOrCreateWorker();
  const requestId = nextRequestId++;
  await new Promise<void>((resolve, reject) => {
    pendingWorkerRequests.set(requestId, {
      resolve: () => resolve(),
      reject
    });
    worker.postMessage({ type: 'preload', requestId, modelId });
  });
}

async function embedWithBrowserWorker(modelId: LocalEmbeddingModelId, imageBlob: Blob): Promise<Float32Array> {
  const worker = getOrCreateWorker();
  const requestId = nextRequestId++;
  return new Promise<Float32Array>((resolve, reject) => {
    pendingWorkerRequests.set(requestId, {
      resolve: (vector) => {
        if (!vector) {
          reject(new Error('Embedding worker returned empty vector.'));
          return;
        }
        resolve(vector);
      },
      reject
    });
    worker.postMessage({ type: 'embed', requestId, modelId, imageBlob });
  });
}

async function embedWithGeminiEndpoint(item: FeedItem, imageBlob: Blob): Promise<Float32Array> {
  const imageBase64 = await blobToResizedJpegBase64(imageBlob, 256);
  const text = buildPostMetadataText(item);

  const payload = await requestJson<{ embedding: number[]; model: string; dims: number }>('/api/ai/embed', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      imageBase64,
      mimeType: 'image/jpeg',
      text
    })
  });

  if (!Array.isArray(payload.embedding) || payload.embedding.length === 0) {
    throw new Error('Gemini Embedding 2 returned an empty vector.');
  }

  progressListener?.({ status: 'ready', progress: 100, device: 'remote' });
  return l2Normalize(payload.embedding);
}

export function extractVectorFromRemotePayload(payload: unknown): number[] | null {
  if (!payload || typeof payload !== 'object') {
    return null;
  }

  const obj = payload as Record<string, unknown>;

  if (Array.isArray(obj.embedding) && obj.embedding.every((v) => typeof v === 'number')) {
    return obj.embedding as number[];
  }

  if (Array.isArray(obj.embeddings) && obj.embeddings.length > 0) {
    const first = obj.embeddings[0];
    if (Array.isArray(first) && first.every((v) => typeof v === 'number')) {
      return first as number[];
    }
  }

  if (Array.isArray(obj.data) && obj.data.length > 0) {
    const first = obj.data[0] as Record<string, unknown> | undefined;
    if (first && Array.isArray(first.embedding) && first.embedding.every((v) => typeof v === 'number')) {
      return first.embedding as number[];
    }
  }

  if (Array.isArray(obj.vector) && obj.vector.every((v) => typeof v === 'number')) {
    return obj.vector as number[];
  }

  return null;
}

function buildCustomRemoteBody(
  settings: AlgorithmSettings,
  text: string,
  imageBase64?: string
): Record<string, unknown> {
  const model = settings.remoteModel.trim() || 'embeddinggemma';
  const format = settings.remoteFormat;
  const urlLower = settings.remoteEndpointUrl.trim().toLowerCase();

  const resolvedFormat =
    format !== 'auto'
      ? format
      : urlLower.includes('/api/embed') || urlLower.includes('11434')
        ? 'ollama'
        : urlLower.includes('/v1/embeddings')
          ? 'openai'
          : 'custom';

  if (resolvedFormat === 'ollama') {
    return {
      model,
      input: text || 'photo',
      ...(imageBase64 ? { images: [imageBase64] } : {})
    };
  }

  if (resolvedFormat === 'openai') {
    return {
      model,
      input: text || 'photo',
      ...(imageBase64 ? { image: `data:image/jpeg;base64,${imageBase64}` } : {})
    };
  }

  return {
    model,
    input: text || 'photo',
    text: text || 'photo',
    ...(imageBase64
      ? {
          image: `data:image/jpeg;base64,${imageBase64}`,
          imageBase64,
          mimeType: 'image/jpeg'
        }
      : {})
  };
}

async function embedWithCustomRemoteEndpoint(
  settings: AlgorithmSettings,
  item: FeedItem,
  imageBlob: Blob
): Promise<Float32Array> {
  const endpointUrl = settings.remoteEndpointUrl.trim();
  if (!endpointUrl) {
    throw new Error('Configure a remote embedding endpoint URL in Settings.');
  }

  const imageBase64 = await blobToResizedJpegBase64(imageBlob, 256);
  const text = buildPostMetadataText(item);
  const body = buildCustomRemoteBody(settings, text, imageBase64);

  const response = await fetch(endpointUrl, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(body)
  });

  if (!response.ok) {
    const detail = await response.text().catch(() => '');
    throw new Error(`Remote embedding endpoint error (${response.status})${detail ? `: ${detail.slice(0, 140)}` : ''}`);
  }

  const data = (await response.json()) as unknown;
  const vector = extractVectorFromRemotePayload(data);
  if (!vector || vector.length === 0) {
    throw new Error('Remote endpoint response did not include a recognized embedding vector.');
  }

  progressListener?.({ status: 'ready', progress: 100, device: 'remote' });
  return l2Normalize(vector);
}

export async function testRemoteEmbeddingEndpoint(
  settings: AlgorithmSettings
): Promise<{ ok: boolean; dims: number; latencyMs: number; message: string }> {
  const start = performance.now();

  if (settings.provider === 'gemini-embedding-2') {
    const payload = await requestJson<{ embedding: number[]; model: string; dims: number }>('/api/ai/embed', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ text: 'Foldergram connection test photo' })
    });
    const latencyMs = Math.round(performance.now() - start);
    return {
      ok: true,
      dims: payload.dims ?? payload.embedding.length,
      latencyMs,
      message: `Connected to ${payload.model} (${payload.dims ?? payload.embedding.length}-dim)`
    };
  }

  const endpointUrl = settings.remoteEndpointUrl.trim();
  if (!endpointUrl) {
    throw new Error('Enter a remote endpoint URL first.');
  }

  const body = buildCustomRemoteBody(settings, 'Foldergram connection test photo');
  const response = await fetch(endpointUrl, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(body)
  });

  if (!response.ok) {
    const detail = await response.text().catch(() => '');
    throw new Error(`Endpoint returned HTTP ${response.status}${detail ? `: ${detail.slice(0, 140)}` : ''}`);
  }

  const data = (await response.json()) as unknown;
  const vector = extractVectorFromRemotePayload(data);
  if (!vector || vector.length === 0) {
    throw new Error('Endpoint responded, but no embedding array was found in the JSON payload.');
  }

  const latencyMs = Math.round(performance.now() - start);
  return {
    ok: true,
    dims: vector.length,
    latencyMs,
    message: `Connected (${vector.length}-dim vector in ${latencyMs} ms)`
  };
}

export async function computePostEmbedding(item: FeedItem, settings: AlgorithmSettings): Promise<Float32Array> {
  if (settings.provider === 'local-browser' && settings.localModelId === 'browser-fast-visual') {
    progressListener?.({ status: 'ready', progress: 100, device: 'canvas' });
    return computeFastVisualEmbedding(item);
  }

  const imageBlob = await fetchImageBlob(item.thumbnailUrl);

  if (settings.provider === 'local-browser') {
    return embedWithBrowserWorker(settings.localModelId, imageBlob);
  }

  if (settings.provider === 'gemini-embedding-2') {
    return embedWithGeminiEndpoint(item, imageBlob);
  }

  return embedWithCustomRemoteEndpoint(settings, item, imageBlob);
}
