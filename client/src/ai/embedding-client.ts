import { requestJson } from '../api/http';
import type { FeedItem } from '../types/api';
import {
  resolveActiveLocalModelId,
  type AlgorithmSettings,
  type BrowserExecutionCapabilities,
  type BrowserExecutionProvider,
  type ModelLoadProgress,
  type ResolvedBrowserDevice,
  type WebNNPowerPreference
} from './types';
import {
  blobToResizedJpegBase64,
  buildPostMetadataText,
  computeFastVisualEmbedding,
  fetchImageBlob,
  l2Normalize
} from './visual-descriptor';

type EmbeddingTask = 'multimodal-embedding-gemma2' | 'image-feature-extraction' | 'feature-extraction';

interface WorkerProgressEvent {
  type: 'progress';
  modelId: string;
  status: 'loading' | 'ready';
  progress: number;
  file?: string;
  device?: ResolvedBrowserDevice;
}

interface WorkerResultEvent {
  type: 'result';
  requestId: number;
  vector: Float32Array;
  device?: ResolvedBrowserDevice;
}

interface WorkerPreloadedEvent {
  type: 'preloaded';
  requestId: number;
  modelId: string;
  device?: ResolvedBrowserDevice;
}

interface WorkerCapabilitiesEvent {
  type: 'capabilities';
  requestId: number;
  capabilities: BrowserExecutionCapabilities;
}

interface WorkerErrorEvent {
  type: 'error';
  requestId: number;
  error: string;
}

type WorkerEvent =
  | WorkerProgressEvent
  | WorkerResultEvent
  | WorkerPreloadedEvent
  | WorkerCapabilitiesEvent
  | WorkerErrorEvent;

let workerInstance: Worker | null = null;
let nextRequestId = 1;
const pendingWorkerRequests = new Map<
  number,
  {
    resolve: (value: Float32Array | BrowserExecutionCapabilities | null) => void;
    reject: (error: Error) => void;
  }
>();
let progressListener: ((progress: ModelLoadProgress) => void) | null = null;

export function setModelProgressListener(listener: ((progress: ModelLoadProgress) => void) | null): void {
  progressListener = listener;
}

export function resolveLocalModelTask(modelId: string): EmbeddingTask {
  const lower = modelId.toLowerCase();
  if (lower.includes('embeddinggemma-2') || lower.includes('embedding_gemma2')) {
    return 'multimodal-embedding-gemma2';
  }
  if (lower.includes('siglip') || lower.includes('clip') || lower.includes('dino') || lower.includes('vit')) {
    return 'image-feature-extraction';
  }
  return 'feature-extraction';
}

function fuseWeightedVectors(primary: Float32Array, secondary: Float32Array, primaryWeight = 0.72): Float32Array {
  const secondaryWeight = 1 - primaryWeight;
  const combined = new Float32Array(primary.length + secondary.length);
  for (let i = 0; i < primary.length; i += 1) {
    combined[i] = primary[i] * primaryWeight;
  }
  for (let i = 0; i < secondary.length; i += 1) {
    combined[primary.length + i] = secondary[i] * secondaryWeight;
  }
  return l2Normalize(combined);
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
    } else if (data.type === 'capabilities') {
      pending.resolve(data.capabilities);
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

export async function detectBrowserExecutionCapabilities(): Promise<BrowserExecutionCapabilities> {
  if (typeof Worker === 'undefined') {
    return {
      webnn: false,
      webnnNpu: false,
      webnnGpu: false,
      webnnCpu: false,
      webgpu: false,
      wasm: true
    };
  }

  try {
    const worker = getOrCreateWorker();
    const requestId = nextRequestId++;
    const result = await new Promise<BrowserExecutionCapabilities>((resolve, reject) => {
      pendingWorkerRequests.set(requestId, {
        resolve: (value) => {
          if (value && typeof value === 'object' && 'wasm' in value) {
            resolve(value as BrowserExecutionCapabilities);
            return;
          }
          resolve({
            webnn: false,
            webnnNpu: false,
            webnnGpu: false,
            webnnCpu: false,
            webgpu: false,
            wasm: true
          });
        },
        reject
      });
      worker.postMessage({ type: 'capabilities', requestId });
    });
    return result;
  } catch {
    return {
      webnn: false,
      webnnNpu: false,
      webnnGpu: false,
      webnnCpu: false,
      webgpu: false,
      wasm: true
    };
  }
}

export async function preloadLocalModel(
  settings: Pick<
    AlgorithmSettings,
    'localModelId' | 'customLocalModelId' | 'localExecutionProvider' | 'webnnPowerPreference'
  >
): Promise<void> {
  if (settings.localModelId === 'browser-fast-visual') {
    progressListener?.({ status: 'ready', progress: 100, device: 'canvas' });
    return;
  }

  const modelId = resolveActiveLocalModelId(settings);
  const task = resolveLocalModelTask(modelId);
  const worker = getOrCreateWorker();
  const requestId = nextRequestId++;
  await new Promise<void>((resolve, reject) => {
    pendingWorkerRequests.set(requestId, {
      resolve: () => resolve(),
      reject
    });
    worker.postMessage({
      type: 'preload',
      requestId,
      modelId,
      task,
      executionProvider: settings.localExecutionProvider,
      powerPreference: settings.webnnPowerPreference
    });
  });
}

async function embedWithBrowserWorker(
  modelId: string,
  task: EmbeddingTask,
  executionProvider: BrowserExecutionProvider,
  powerPreference: WebNNPowerPreference,
  payload: { imageBlob?: Blob; text?: string }
): Promise<Float32Array> {
  const worker = getOrCreateWorker();
  const requestId = nextRequestId++;
  return new Promise<Float32Array>((resolve, reject) => {
    pendingWorkerRequests.set(requestId, {
      resolve: (value) => {
        if (!(value instanceof Float32Array)) {
          reject(new Error('Embedding worker returned empty vector.'));
          return;
        }
        resolve(value);
      },
      reject
    });
    worker.postMessage({
      type: 'embed',
      requestId,
      modelId,
      task,
      executionProvider,
      powerPreference,
      imageBlob: payload.imageBlob,
      text: payload.text
    });
  });
}

async function embedWithGeminiEndpoint(
  settings: AlgorithmSettings,
  item: FeedItem,
  imageBlob: Blob
): Promise<Float32Array> {
  const imageBase64 = await blobToResizedJpegBase64(imageBlob, 256);
  const text = buildPostMetadataText(item);
  const model = settings.geminiModel.trim() || 'gemini-embedding-2';
  const baseUrl = settings.geminiBaseUrl.trim() || undefined;

  const payload = await requestJson<{ embedding: number[]; model: string; dims: number }>('/api/ai/embed', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      imageBase64,
      mimeType: 'image/jpeg',
      text,
      model,
      baseUrl
    })
  });

  if (!Array.isArray(payload.embedding) || payload.embedding.length === 0) {
    throw new Error(`${model} returned an empty vector.`);
  }

  progressListener?.({ status: 'ready', progress: 100, device: 'remote' });
  return l2Normalize(payload.embedding);
}

async function embedWithOpenRouterEndpoint(
  settings: AlgorithmSettings,
  item: FeedItem,
  imageBlob: Blob
): Promise<Float32Array> {
  const imageBase64 = await blobToResizedJpegBase64(imageBlob, 256);
  const text = buildPostMetadataText(item);
  const model = settings.openRouterModel.trim() || 'google/gemini-embedding-2';

  const payload = await requestJson<{ embedding: number[]; model: string; dims: number }>(
    '/api/ai/openrouter/embed',
    {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        imageBase64,
        mimeType: 'image/jpeg',
        text,
        model
      })
    }
  );

  if (!Array.isArray(payload.embedding) || payload.embedding.length === 0) {
    throw new Error(`OpenRouter (${model}) returned an empty vector.`);
  }

  progressListener?.({ status: 'ready', progress: 100, device: 'remote' });
  return l2Normalize(payload.embedding);
}

export function extractVectorFromRemotePayload(payload: unknown): number[] | null {
  if (!payload || typeof payload !== 'object') {
    return null;
  }

  const obj = payload as Record<string, unknown>;

  // Gemini REST format: { embedding: { values: [...] } }
  if (obj.embedding && typeof obj.embedding === 'object' && !Array.isArray(obj.embedding)) {
    const values = (obj.embedding as Record<string, unknown>).values;
    if (Array.isArray(values) && values.every((v) => typeof v === 'number')) {
      return values as number[];
    }
  }

  if (Array.isArray(obj.embedding) && obj.embedding.every((v) => typeof v === 'number')) {
    return obj.embedding as number[];
  }

  if (Array.isArray(obj.embeddings) && obj.embeddings.length > 0) {
    const first = obj.embeddings[0];
    if (Array.isArray(first) && first.every((v) => typeof v === 'number')) {
      return first as number[];
    }
    if (first && typeof first === 'object') {
      const values = (first as Record<string, unknown>).values;
      if (Array.isArray(values) && values.every((v) => typeof v === 'number')) {
        return values as number[];
      }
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

function resolveRemoteFormat(settings: AlgorithmSettings): Exclude<AlgorithmSettings['remoteFormat'], 'auto'> {
  if (settings.remoteFormat !== 'auto') {
    return settings.remoteFormat;
  }

  const urlLower = settings.remoteEndpointUrl.trim().toLowerCase();
  if (urlLower.includes(':embedcontent') || urlLower.includes('/v1beta/models/')) {
    return 'gemini';
  }
  if (urlLower.includes('/api/embed') || urlLower.includes('11434')) {
    return 'ollama';
  }
  if (urlLower.includes('/v1/embeddings')) {
    return 'openai';
  }
  return 'custom';
}

function buildCustomRemoteBody(
  settings: AlgorithmSettings,
  text: string,
  imageBase64?: string
): Record<string, unknown> {
  const model = settings.remoteModel.trim() || 'gemini-embedding-2';
  const resolvedFormat = resolveRemoteFormat(settings);

  if (resolvedFormat === 'gemini') {
    const parts: Array<{ inlineData: { mimeType: string; data: string } } | { text: string }> = [];
    if (imageBase64) {
      parts.push({ inlineData: { mimeType: 'image/jpeg', data: imageBase64 } });
    }
    parts.push({ text: text || 'photo' });
    return {
      model: model.startsWith('models/') ? model : `models/${model}`,
      content: { parts }
    };
  }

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

function resolveCustomRemoteTargetUrl(settings: AlgorithmSettings): string {
  const rawUrl = settings.remoteEndpointUrl.trim().replace(/\/+$/, '');
  const resolvedFormat = resolveRemoteFormat(settings);
  if (resolvedFormat === 'gemini' && !rawUrl.includes(':embedContent')) {
    const model = settings.remoteModel.trim() || 'gemini-embedding-2';
    return `${rawUrl}/v1beta/models/${encodeURIComponent(model)}:embedContent`;
  }
  return rawUrl;
}

async function embedWithCustomRemoteEndpoint(
  settings: AlgorithmSettings,
  item: FeedItem,
  imageBlob: Blob
): Promise<Float32Array> {
  const endpointUrl = resolveCustomRemoteTargetUrl(settings);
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

  if (settings.provider === 'openrouter') {
    const model = settings.openRouterModel.trim() || 'google/gemini-embedding-2';
    const payload = await requestJson<{ embedding: number[]; model: string; dims: number }>(
      '/api/ai/openrouter/embed',
      {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          text: 'Foldergram connection test photo',
          model
        })
      }
    );
    const latencyMs = Math.round(performance.now() - start);
    return {
      ok: true,
      dims: payload.dims ?? payload.embedding.length,
      latencyMs,
      message: `Connected to OpenRouter · ${payload.model} (${payload.dims ?? payload.embedding.length}-dim in ${latencyMs} ms)`
    };
  }

  if (settings.provider === 'gemini-embedding-2') {
    const model = settings.geminiModel.trim() || 'gemini-embedding-2';
    const baseUrl = settings.geminiBaseUrl.trim() || undefined;
    const payload = await requestJson<{ embedding: number[]; model: string; dims: number }>('/api/ai/embed', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        text: 'Foldergram connection test photo',
        model,
        baseUrl
      })
    });
    const latencyMs = Math.round(performance.now() - start);
    return {
      ok: true,
      dims: payload.dims ?? payload.embedding.length,
      latencyMs,
      message: `Connected to ${payload.model} (${payload.dims ?? payload.embedding.length}-dim in ${latencyMs} ms)`
    };
  }

  const endpointUrl = resolveCustomRemoteTargetUrl(settings);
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

  if (settings.provider === 'local-browser') {
    const modelId = resolveActiveLocalModelId(settings);
    const task = resolveLocalModelTask(modelId);

    if (task === 'multimodal-embedding-gemma2') {
      const imageBlob = await fetchImageBlob(item.thumbnailUrl);
      const text = buildPostMetadataText(item);
      return embedWithBrowserWorker(
        modelId,
        'multimodal-embedding-gemma2',
        settings.localExecutionProvider,
        settings.webnnPowerPreference,
        { imageBlob, text }
      );
    }

    if (task === 'feature-extraction') {
      const [semanticVec, visualVec] = await Promise.all([
        embedWithBrowserWorker(
          modelId,
          'feature-extraction',
          settings.localExecutionProvider,
          settings.webnnPowerPreference,
          { text: buildPostMetadataText(item) }
        ),
        computeFastVisualEmbedding(item)
      ]);
      return fuseWeightedVectors(semanticVec, visualVec, 0.72);
    }

    const imageBlob = await fetchImageBlob(item.thumbnailUrl);
    return embedWithBrowserWorker(
      modelId,
      'image-feature-extraction',
      settings.localExecutionProvider,
      settings.webnnPowerPreference,
      { imageBlob }
    );
  }

  const imageBlob = await fetchImageBlob(item.thumbnailUrl);

  if (settings.provider === 'openrouter') {
    return embedWithOpenRouterEndpoint(settings, item, imageBlob);
  }

  if (settings.provider === 'gemini-embedding-2') {
    return embedWithGeminiEndpoint(settings, item, imageBlob);
  }

  return embedWithCustomRemoteEndpoint(settings, item, imageBlob);
}
