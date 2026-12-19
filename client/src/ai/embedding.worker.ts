import { env, pipeline, RawImage } from '@huggingface/transformers';

env.allowLocalModels = false;
env.useBrowserCache = true;

type WorkerRequest =
  | { type: 'preload'; requestId: number; modelId: string }
  | { type: 'embed'; requestId: number; modelId: string; imageBlob: Blob };

type ExtractorFn = (input: RawImage, options?: Record<string, unknown>) => Promise<{ data: ArrayLike<number> }>;

let activeModelId: string | null = null;
let activeDevice: 'webgpu' | 'wasm' = 'wasm';
let extractorPromise: Promise<ExtractorFn> | null = null;

async function detectDevice(): Promise<'webgpu' | 'wasm'> {
  try {
    const gpu = (globalThis.navigator as Navigator & { gpu?: { requestAdapter: () => Promise<unknown> } })?.gpu;
    if (gpu) {
      const adapter = await gpu.requestAdapter();
      if (adapter) {
        return 'webgpu';
      }
    }
  } catch {
    // Fall back to WASM when WebGPU is unavailable or blocked.
  }
  return 'wasm';
}

function l2Normalize(values: ArrayLike<number>): Float32Array {
  const out = new Float32Array(values.length);
  let normSq = 0;
  for (let i = 0; i < values.length; i += 1) {
    const v = Number.isFinite(values[i]) ? values[i] : 0;
    out[i] = v;
    normSq += v * v;
  }
  const norm = Math.sqrt(normSq);
  if (norm > 1e-8) {
    for (let i = 0; i < out.length; i += 1) {
      out[i] /= norm;
    }
  }
  return out;
}

async function getExtractor(modelId: string): Promise<ExtractorFn> {
  if (extractorPromise && activeModelId === modelId) {
    return extractorPromise;
  }

  activeModelId = modelId;
  extractorPromise = (async () => {
    const preferredDevice = await detectDevice();
    const devicesToTry: Array<'webgpu' | 'wasm'> =
      preferredDevice === 'webgpu' ? ['webgpu', 'wasm'] : ['wasm'];

    let lastError: unknown = null;

    for (const device of devicesToTry) {
      try {
        activeDevice = device;
        self.postMessage({
          type: 'progress',
          modelId,
          status: 'loading',
          progress: 5,
          device
        });

        const loadPipeline = pipeline as unknown as (
          task: string,
          model: string,
          options: Record<string, unknown>
        ) => Promise<ExtractorFn>;

        const instance = await loadPipeline('image-feature-extraction', modelId, {
          device,
          dtype: device === 'webgpu' ? 'fp32' : 'q8',
          progress_callback: (info: { status?: string; progress?: number; file?: string }) => {
            if (typeof info.progress === 'number') {
              self.postMessage({
                type: 'progress',
                modelId,
                status: 'loading',
                progress: Math.round(Math.min(99, Math.max(0, info.progress))),
                file: info.file,
                device
              });
            }
          }
        });

        self.postMessage({
          type: 'progress',
          modelId,
          status: 'ready',
          progress: 100,
          device
        });

        return instance;
      } catch (error) {
        lastError = error;
      }
    }

    activeModelId = null;
    extractorPromise = null;
    throw lastError instanceof Error ? lastError : new Error('Failed to load browser embedding model.');
  })();

  return extractorPromise;
}

self.addEventListener('message', async (event: MessageEvent<WorkerRequest>) => {
  const message = event.data;

  try {
    if (message.type === 'preload') {
      await getExtractor(message.modelId);
      self.postMessage({
        type: 'preloaded',
        requestId: message.requestId,
        modelId: message.modelId,
        device: activeDevice
      });
      return;
    }

    if (message.type === 'embed') {
      const extractor = await getExtractor(message.modelId);
      const image = await RawImage.fromBlob(message.imageBlob);
      const output = await extractor(image, { pooling: 'mean', normalize: true });
      const normalized = l2Normalize(output.data);

      self.postMessage(
        {
          type: 'result',
          requestId: message.requestId,
          vector: normalized,
          device: activeDevice
        },
        { transfer: [normalized.buffer] }
      );
    }
  } catch (error) {
    const errorMessage = error instanceof Error ? error.message : 'Browser embedding inference failed.';
    self.postMessage({
      type: 'error',
      requestId: message.requestId,
      error: errorMessage
    });
  }
});
