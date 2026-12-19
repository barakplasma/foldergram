export type EmbeddingProviderKind = 'local-browser' | 'openrouter' | 'gemini-embedding-2' | 'custom-remote';

export type LocalEmbeddingModelId =
  | 'onnx-community/embeddinggemma-2-ONNX'
  | 'Xenova/siglip-base-patch16-224'
  | 'onnx-community/embeddinggemma-300m-ONNX'
  | 'Xenova/clip-vit-base-patch32'
  | 'Xenova/dinov2-small'
  | 'browser-fast-visual'
  | 'custom-onnx';

export type BrowserExecutionProvider =
  | 'auto'
  | 'webnn-npu'
  | 'webnn-gpu'
  | 'webnn-cpu'
  | 'webgpu'
  | 'wasm';

export type ResolvedBrowserDevice =
  | 'webnn-npu'
  | 'webnn-gpu'
  | 'webnn-cpu'
  | 'webgpu'
  | 'wasm'
  | 'canvas'
  | 'remote';

export type WebNNPowerPreference = 'default' | 'high-performance' | 'low-power';

export interface BrowserExecutionCapabilities {
  webnn: boolean;
  webnnNpu: boolean;
  webnnGpu: boolean;
  webnnCpu: boolean;
  webgpu: boolean;
  wasm: boolean;
}

export type RemoteEndpointFormat = 'auto' | 'gemini' | 'ollama' | 'openai' | 'custom';

export interface SignalWeights {
  like: number;
  save: number;
  dwell: number;
  videoWatch: number;
}

export interface AlgorithmSettings {
  provider: EmbeddingProviderKind;
  localModelId: LocalEmbeddingModelId;
  localModelUserSelected: boolean;
  customLocalModelId: string;
  localExecutionProvider: BrowserExecutionProvider;
  webnnPowerPreference: WebNNPowerPreference;
  geminiModel: string;
  geminiBaseUrl: string;
  openRouterModel: string;
  remoteEndpointUrl: string;
  remoteModel: string;
  remoteFormat: RemoteEndpointFormat;
  explorationRate: number;
  autoIndex: boolean;
  weights: SignalWeights;
}

export interface PostEngagement {
  postId: number;
  folderId: number;
  mediaType: 'image' | 'video';
  liked: boolean;
  saved: boolean;
  totalDwellMs: number;
  videoWatchMs: number;
  videoDurationMs: number;
  videoLoops: number;
  viewCount: number;
  quickSkipCount: number;
  openCount: number;
  carouselSwipes: number;
  lastInteractedAt: number;
  lastViewedAt: number;
}

export interface StoredEmbedding {
  key: string;
  postId: number;
  providerKey: string;
  vector: number[];
  dims: number;
  updatedAt: number;
}

export interface ModelLoadProgress {
  status: 'idle' | 'loading' | 'ready' | 'error';
  progress: number;
  file?: string;
  device?: ResolvedBrowserDevice;
  error?: string;
}

export interface LocalModelOption {
  id: LocalEmbeddingModelId;
  label: string;
  sizeLabel: string;
  runtime: 'onnx-multimodal' | 'onnx-vision' | 'onnx-text-fusion' | 'canvas';
  description: string;
}

export const GEMINI_EMBEDDING_MODELS = [
  {
    id: 'gemini-embedding-2',
    label: 'gemini-embedding-2 (Multimodal Image + Text)'
  },
  {
    id: 'gemini-embedding-2-preview',
    label: 'gemini-embedding-2-preview (Multimodal Preview)'
  },
  {
    id: 'gemini-embedding-001',
    label: 'gemini-embedding-001 (Classic Text)'
  }
] as const;

export const OPENROUTER_EMBEDDING_MODELS = [
  {
    id: 'google/gemini-embedding-2',
    label: 'google/gemini-embedding-2 (Multimodal Image + Text)'
  },
  {
    id: 'google/gemini-embedding-001',
    label: 'google/gemini-embedding-001 (Google Text)'
  },
  {
    id: 'openai/text-embedding-3-small',
    label: 'openai/text-embedding-3-small (OpenAI Fast)'
  },
  {
    id: 'openai/text-embedding-3-large',
    label: 'openai/text-embedding-3-large (OpenAI High Quality)'
  },
  {
    id: 'qwen/qwen3-embedding-8b',
    label: 'qwen/qwen3-embedding-8b (Qwen 3)'
  },
  {
    id: 'baai/bge-m3',
    label: 'baai/bge-m3 (Multilingual)'
  }
] as const;

export const LOCAL_MODEL_OPTIONS: readonly LocalModelOption[] = [
  {
    id: 'onnx-community/embeddinggemma-2-ONNX',
    label: 'Google EmbeddingGemma 2 (Multimodal Vision + Text · ONNX)',
    sizeLabel: '~270 MB (q4)',
    runtime: 'onnx-multimodal',
    description:
      'Natively embeds both photo pixels and captions/albums in one shared multimodal vector space via ONNX Runtime (WebNN / WebGPU / WASM).'
  },
  {
    id: 'Xenova/siglip-base-patch16-224',
    label: 'Google SigLIP Base (Vision · ONNX)',
    sizeLabel: '~95 MB',
    runtime: 'onnx-vision',
    description:
      'Compact Google vision encoder used with Gemma/PaliGemma. Fast on-device image embeddings via ONNX Runtime (WebNN / WebGPU / WASM).'
  },
  {
    id: 'onnx-community/embeddinggemma-300m-ONNX',
    label: 'Google EmbeddingGemma 300M (Text + Visual Fusion · ONNX)',
    sizeLabel: '~190 MB (q8)',
    runtime: 'onnx-text-fusion',
    description:
      'EmbeddingGemma 300M text encoder fused with browser visual color & texture descriptors via ONNX Runtime.'
  },
  {
    id: 'Xenova/clip-vit-base-patch32',
    label: 'CLIP ViT-B/32 (Vision · ONNX)',
    sizeLabel: '~88 MB',
    runtime: 'onnx-vision',
    description: 'Fast general-purpose visual and conceptual image embeddings in-browser via ONNX Runtime.'
  },
  {
    id: 'Xenova/dinov2-small',
    label: 'DINOv2 Small (Visual Style · ONNX)',
    sizeLabel: '~25 MB',
    runtime: 'onnx-vision',
    description: 'Compact self-supervised vision model great for photographic style, lighting, and composition.'
  },
  {
    id: 'browser-fast-visual',
    label: 'Instant Visual + Metadata (Zero Download)',
    sizeLabel: '0 MB',
    runtime: 'canvas',
    description: 'Immediate offline browser descriptor using color, texture, composition, and caption cues.'
  },
  {
    id: 'custom-onnx',
    label: 'Custom Hugging Face ONNX Model (WebNN / WebGPU / WASM)',
    sizeLabel: 'Custom',
    runtime: 'onnx-multimodal',
    description: 'Load any compatible ONNX embedding model directly in your browser using Transformers.js / ONNX Runtime.'
  }
];

export const DEFAULT_ALGORITHM_SETTINGS: AlgorithmSettings = {
  provider: 'local-browser',
  localModelId: 'onnx-community/embeddinggemma-2-ONNX',
  localModelUserSelected: false,
  customLocalModelId: 'onnx-community/embeddinggemma-2-ONNX',
  localExecutionProvider: 'auto',
  webnnPowerPreference: 'default',
  geminiModel: 'gemini-embedding-2',
  geminiBaseUrl: '',
  openRouterModel: 'google/gemini-embedding-2',
  remoteEndpointUrl: '',
  remoteModel: 'gemini-embedding-2',
  remoteFormat: 'auto',
  explorationRate: 0.15,
  autoIndex: true,
  weights: {
    like: 3.0,
    save: 4.0,
    dwell: 1.5,
    videoWatch: 2.2
  }
};

export function resolveActiveLocalModelId(
  settings: Pick<AlgorithmSettings, 'localModelId' | 'customLocalModelId'>
): string {
  if (settings.localModelId === 'custom-onnx') {
    return settings.customLocalModelId.trim() || 'onnx-community/embeddinggemma-2-ONNX';
  }
  return settings.localModelId;
}

export function getProviderKey(
  settings: Pick<
    AlgorithmSettings,
    | 'provider'
    | 'localModelId'
    | 'customLocalModelId'
    | 'geminiModel'
    | 'geminiBaseUrl'
    | 'openRouterModel'
    | 'remoteEndpointUrl'
    | 'remoteModel'
  >
): string {
  if (settings.provider === 'local-browser') {
    return `local:${resolveActiveLocalModelId(settings)}`;
  }
  if (settings.provider === 'openrouter') {
    const model = settings.openRouterModel.trim() || 'google/gemini-embedding-2';
    return `openrouter:${model}`;
  }
  if (settings.provider === 'gemini-embedding-2') {
    const model = settings.geminiModel.trim() || 'gemini-embedding-2';
    const base = settings.geminiBaseUrl.trim().replace(/\/+$/, '');
    return base ? `gemini:${model}@${base}` : `remote:${model}`;
  }
  const normalizedUrl = settings.remoteEndpointUrl.trim().replace(/\/+$/, '');
  const normalizedModel = settings.remoteModel.trim() || 'default';
  return `custom:${normalizedUrl}::${normalizedModel}`;
}
