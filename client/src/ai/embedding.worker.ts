import {
  AutoConfig,
  AutoModel,
  AutoProcessor,
  env,
  pipeline,
  RawImage
} from '@huggingface/transformers';

import type {
  BrowserExecutionCapabilities,
  BrowserExecutionProvider,
  WebNNPowerPreference
} from './types';

env.allowLocalModels = false;
env.useBrowserCache = true;

type EmbeddingTask = 'multimodal-embedding-gemma2' | 'image-feature-extraction' | 'feature-extraction';
type RuntimeDevice = 'webnn-npu' | 'webnn-gpu' | 'webnn-cpu' | 'webgpu' | 'wasm';

type WorkerRequest =
  | { type: 'capabilities'; requestId: number }
  | {
      type: 'preload';
      requestId: number;
      modelId: string;
      task: EmbeddingTask;
      executionProvider: BrowserExecutionProvider;
      powerPreference: WebNNPowerPreference;
    }
  | {
      type: 'embed';
      requestId: number;
      modelId: string;
      task: EmbeddingTask;
      executionProvider: BrowserExecutionProvider;
      powerPreference: WebNNPowerPreference;
      imageBlob?: Blob;
      text?: string;
    };

type TensorLike = {
  data: ArrayLike<number>;
  dims?: number[];
};

type EmbeddingRunner = (payload: { imageBlob?: Blob; text?: string }) => Promise<Float32Array>;

interface NavigatorWithML extends Navigator {
  ml?: {
    createContext: (options?: {
      deviceType?: 'npu' | 'gpu' | 'cpu';
      powerPreference?: WebNNPowerPreference;
    }) => Promise<unknown>;
  };
  gpu?: {
    requestAdapter: () => Promise<unknown>;
  };
}

let activeCacheKey: string | null = null;
let activeDevice: RuntimeDevice = 'wasm';
let runnerPromise: Promise<EmbeddingRunner> | null = null;
let cachedCapabilities: BrowserExecutionCapabilities | null = null;

async function probeWebNNDevice(
  ml: NonNullable<NavigatorWithML['ml']>,
  deviceType: 'npu' | 'gpu' | 'cpu',
  powerPreference: WebNNPowerPreference = 'default'
): Promise<boolean> {
  try {
    const context = await ml.createContext({ deviceType, powerPreference });
    return Boolean(context);
  } catch {
    return false;
  }
}

async function detectCapabilities(): Promise<BrowserExecutionCapabilities> {
  if (cachedCapabilities) {
    return cachedCapabilities;
  }

  const nav = globalThis.navigator as NavigatorWithML | undefined;
  let webnnNpu = false;
  let webnnGpu = false;
  let webnnCpu = false;
  let webgpu = false;

  if (nav?.ml && typeof nav.ml.createContext === 'function') {
    const [npuOk, gpuOk, cpuOk] = await Promise.all([
      probeWebNNDevice(nav.ml, 'npu'),
      probeWebNNDevice(nav.ml, 'gpu'),
      probeWebNNDevice(nav.ml, 'cpu')
    ]);
    webnnNpu = npuOk;
    webnnGpu = gpuOk;
    webnnCpu = cpuOk;
  }

  if (nav?.gpu && typeof nav.gpu.requestAdapter === 'function') {
    try {
      const adapter = await nav.gpu.requestAdapter();
      webgpu = Boolean(adapter);
    } catch {
      webgpu = false;
    }
  }

  cachedCapabilities = {
    webnn: webnnNpu || webnnGpu || webnnCpu,
    webnnNpu,
    webnnGpu,
    webnnCpu,
    webgpu,
    wasm: true
  };

  return cachedCapabilities;
}

async function resolveDeviceFallbackOrder(preferred: BrowserExecutionProvider): Promise<RuntimeDevice[]> {
  const caps = await detectCapabilities();
  const available: RuntimeDevice[] = [];

  if (caps.webnnNpu) available.push('webnn-npu');
  if (caps.webnnGpu) available.push('webnn-gpu');
  if (caps.webgpu) available.push('webgpu');
  if (caps.webnnCpu) available.push('webnn-cpu');
  available.push('wasm');

  if (preferred === 'auto') {
    return available;
  }

  const ordered: RuntimeDevice[] = [];
  if (preferred === 'wasm' || available.includes(preferred)) {
    ordered.push(preferred);
  }
  for (const device of available) {
    if (!ordered.includes(device)) {
      ordered.push(device);
    }
  }
  return ordered;
}

function buildSessionOptions(
  device: RuntimeDevice,
  powerPreference: WebNNPowerPreference
): Record<string, unknown> | undefined {
  if (!device.startsWith('webnn-')) {
    return undefined;
  }

  const deviceType = device.replace('webnn-', '') as 'npu' | 'gpu' | 'cpu';
  // Configure ONNX Runtime WebNN Execution Provider with automatic WASM fallback
  // for operators or dynamic shapes not natively supported by the device's WebNN backend.
  return {
    executionProviders: [
      {
        name: 'webnn',
        deviceType,
        powerPreference
      },
      'wasm'
    ]
  };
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

function meanPoolLastHiddenState(hidden: TensorLike, attentionMask?: TensorLike): Float32Array {
  const dims = hidden.dims ?? [];
  if (dims.length !== 3) {
    return l2Normalize(hidden.data);
  }

  const seqLen = dims[1];
  const hiddenSize = dims[2];
  const pooled = new Float32Array(hiddenSize);
  const maskData = attentionMask?.data;
  let tokenWeightSum = 0;

  for (let t = 0; t < seqLen; t += 1) {
    const maskVal = maskData ? Number(maskData[t] ?? 0) : 1;
    if (maskVal <= 0) {
      continue;
    }
    tokenWeightSum += maskVal;
    const offset = t * hiddenSize;
    for (let d = 0; d < hiddenSize; d += 1) {
      pooled[d] += Number(hidden.data[offset + d] ?? 0) * maskVal;
    }
  }

  if (tokenWeightSum > 0) {
    for (let d = 0; d < hiddenSize; d += 1) {
      pooled[d] /= tokenWeightSum;
    }
  }

  return l2Normalize(pooled);
}

function extractEmbeddingVector(
  outputs: Record<string, TensorLike | undefined>,
  attentionMask?: TensorLike
): Float32Array {
  if (outputs.sentence_embedding?.data?.length) {
    return l2Normalize(outputs.sentence_embedding.data);
  }
  if (outputs.pooler_output?.data?.length) {
    return l2Normalize(outputs.pooler_output.data);
  }
  if (outputs.image_embeds?.data?.length) {
    return l2Normalize(outputs.image_embeds.data);
  }
  if (outputs.last_hidden_state?.data?.length) {
    return meanPoolLastHiddenState(outputs.last_hidden_state, attentionMask);
  }

  const firstTensor = Object.values(outputs).find((value) => value && value.data && value.data.length > 0);
  if (firstTensor) {
    return meanPoolLastHiddenState(firstTensor, attentionMask);
  }

  throw new Error('Model output did not contain an embedding tensor.');
}

function makeProgressCallback(modelId: string, device: RuntimeDevice) {
  return (info: { status?: string; progress?: number; file?: string }) => {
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
  };
}

async function createEmbeddingGemma2Runner(
  modelId: string,
  device: RuntimeDevice,
  dtype: string | undefined,
  powerPreference: WebNNPowerPreference
): Promise<EmbeddingRunner> {
  const progress_callback = makeProgressCallback(modelId, device);

  const processor = (await AutoProcessor.from_pretrained(modelId, {
    progress_callback
  })) as unknown as (
    text: string | null,
    images?: RawImage | null
  ) => Promise<Record<string, TensorLike>>;

  // Skip loading the ~180 MB audio_encoder session when embedding gallery photos/thumbnails.
  const rawConfig = (await AutoConfig.from_pretrained(modelId)) as unknown as Record<string, unknown>;
  const visionTextConfig = Object.assign(Object.create(Object.getPrototypeOf(rawConfig)), rawConfig);
  delete visionTextConfig.audio_config;

  const modelOptions: Record<string, unknown> = {
    config: visionTextConfig,
    device,
    progress_callback
  };

  if (dtype) {
    modelOptions.dtype = dtype;
  }

  const sessionOptions = buildSessionOptions(device, powerPreference);
  if (sessionOptions) {
    modelOptions.session_options = sessionOptions;
  }

  const model = (await AutoModel.from_pretrained(modelId, modelOptions)) as unknown as (
    inputs: Record<string, TensorLike>
  ) => Promise<Record<string, TensorLike | undefined>>;

  return async ({ imageBlob, text }) => {
    const cleanText = text?.trim() || '';
    if (!imageBlob) {
      const inputs = await processor(cleanText || 'photo', null);
      const outputs = await model(inputs);
      return extractEmbeddingVector(outputs, inputs.attention_mask);
    }

    const image = await RawImage.fromBlob(imageBlob);
    const prompt = cleanText ? `<|image|> ${cleanText}` : null;
    const inputs = await processor(prompt, image);
    const outputs = await model(inputs);
    return extractEmbeddingVector(outputs, inputs.attention_mask);
  };
}

async function createPipelineRunner(
  modelId: string,
  task: 'image-feature-extraction' | 'feature-extraction',
  device: RuntimeDevice,
  dtype: string | undefined,
  powerPreference: WebNNPowerPreference
): Promise<EmbeddingRunner> {
  const loadPipeline = pipeline as unknown as (
    pipelineTask: string,
    model: string,
    options: Record<string, unknown>
  ) => Promise<(input: RawImage | string, options?: Record<string, unknown>) => Promise<TensorLike>>;

  const options: Record<string, unknown> = {
    device,
    progress_callback: makeProgressCallback(modelId, device)
  };

  if (dtype) {
    options.dtype = dtype;
  }

  const sessionOptions = buildSessionOptions(device, powerPreference);
  if (sessionOptions) {
    options.session_options = sessionOptions;
  }

  const extractor = await loadPipeline(task, modelId, options);

  return async ({ imageBlob, text }) => {
    if (task === 'feature-extraction') {
      const inputText = text?.trim() || 'photo';
      const output = await extractor(inputText, { pooling: 'mean', normalize: true });
      return l2Normalize(output.data);
    }

    if (!imageBlob) {
      throw new Error('Missing image blob for vision embedding.');
    }

    const image = await RawImage.fromBlob(imageBlob);
    const output = await extractor(image, { pooling: 'mean', normalize: true });
    return l2Normalize(output.data);
  };
}

function getDtypesToTry(modelId: string, task: EmbeddingTask, device: RuntimeDevice): Array<string | undefined> {
  const lower = modelId.toLowerCase();

  // EmbeddingGemma 2 activations do not support fp16; prefer compact q4, then q8, then fp32.
  if (task === 'multimodal-embedding-gemma2') {
    return ['q4', 'q8', 'fp32', undefined];
  }

  if (lower.includes('embeddinggemma')) {
    return ['q8', 'q4', 'fp32', undefined];
  }

  if (device === 'webgpu' || device === 'webnn-gpu' || device === 'webnn-npu') {
    return ['fp32', 'q8', undefined];
  }

  return ['q8', 'fp32', undefined];
}

async function getRunner(
  modelId: string,
  task: EmbeddingTask,
  executionProvider: BrowserExecutionProvider,
  powerPreference: WebNNPowerPreference
): Promise<EmbeddingRunner> {
  const cacheKey = `${task}:${modelId}:${executionProvider}:${powerPreference}`;
  if (runnerPromise && activeCacheKey === cacheKey) {
    return runnerPromise;
  }

  activeCacheKey = cacheKey;
  runnerPromise = (async () => {
    const devicesToTry = await resolveDeviceFallbackOrder(executionProvider);
    let lastError: unknown = null;

    for (const device of devicesToTry) {
      const dtypesToTry = getDtypesToTry(modelId, task, device);

      for (const dtype of dtypesToTry) {
        try {
          activeDevice = device;
          self.postMessage({
            type: 'progress',
            modelId,
            status: 'loading',
            progress: 5,
            device
          });

          const runner =
            task === 'multimodal-embedding-gemma2'
              ? await createEmbeddingGemma2Runner(modelId, device, dtype, powerPreference)
              : await createPipelineRunner(modelId, task, device, dtype, powerPreference);

          self.postMessage({
            type: 'progress',
            modelId,
            status: 'ready',
            progress: 100,
            device
          });

          return runner;
        } catch (error) {
          lastError = error;
        }
      }
    }

    activeCacheKey = null;
    runnerPromise = null;
    throw lastError instanceof Error ? lastError : new Error('Failed to load browser ONNX embedding model.');
  })();

  return runnerPromise;
}

self.addEventListener('message', async (event: MessageEvent<WorkerRequest>) => {
  const message = event.data;

  try {
    if (message.type === 'capabilities') {
      const capabilities = await detectCapabilities();
      self.postMessage({
        type: 'capabilities',
        requestId: message.requestId,
        capabilities
      });
      return;
    }

    if (message.type === 'preload') {
      await getRunner(message.modelId, message.task, message.executionProvider, message.powerPreference);
      self.postMessage({
        type: 'preloaded',
        requestId: message.requestId,
        modelId: message.modelId,
        device: activeDevice
      });
      return;
    }

    if (message.type === 'embed') {
      const runner = await getRunner(message.modelId, message.task, message.executionProvider, message.powerPreference);
      const normalized = await runner({
        imageBlob: message.imageBlob,
        text: message.text
      });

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
