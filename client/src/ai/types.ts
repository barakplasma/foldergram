export type EmbeddingProviderKind = 'local-browser' | 'gemini-embedding-2' | 'custom-remote';

export type LocalEmbeddingModelId =
  | 'Xenova/siglip-base-patch16-224'
  | 'Xenova/clip-vit-base-patch32'
  | 'Xenova/dinov2-small'
  | 'browser-fast-visual';

export type RemoteEndpointFormat = 'auto' | 'openai' | 'ollama' | 'custom';

export interface SignalWeights {
  like: number;
  save: number;
  dwell: number;
  videoWatch: number;
}

export interface AlgorithmSettings {
  provider: EmbeddingProviderKind;
  localModelId: LocalEmbeddingModelId;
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
  device?: 'webgpu' | 'wasm' | 'canvas' | 'remote';
  error?: string;
}

export interface LocalModelOption {
  id: LocalEmbeddingModelId;
  label: string;
  sizeLabel: string;
  description: string;
}

export const LOCAL_MODEL_OPTIONS: readonly LocalModelOption[] = [
  {
    id: 'Xenova/siglip-base-patch16-224',
    label: 'Google SigLIP Base (Vision-Language)',
    sizeLabel: '~95 MB',
    description: 'Google vision encoder used with Gemma/PaliGemma. Strong semantic image understanding via WebGPU or WASM.'
  },
  {
    id: 'Xenova/clip-vit-base-patch32',
    label: 'CLIP ViT-B/32',
    sizeLabel: '~88 MB',
    description: 'Fast general-purpose visual and conceptual image embeddings in-browser.'
  },
  {
    id: 'Xenova/dinov2-small',
    label: 'DINOv2 Small (Visual Style)',
    sizeLabel: '~25 MB',
    description: 'Compact self-supervised vision model great for photographic style, lighting, and composition.'
  },
  {
    id: 'browser-fast-visual',
    label: 'Instant Visual + Metadata (Zero Download)',
    sizeLabel: '0 MB',
    description: 'Immediate offline browser descriptor using color, texture, composition, and caption cues.'
  }
];

export const DEFAULT_ALGORITHM_SETTINGS: AlgorithmSettings = {
  provider: 'local-browser',
  localModelId: 'Xenova/siglip-base-patch16-224',
  remoteEndpointUrl: '',
  remoteModel: 'embeddinggemma',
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

export function getProviderKey(settings: Pick<AlgorithmSettings, 'provider' | 'localModelId' | 'remoteEndpointUrl' | 'remoteModel'>): string {
  if (settings.provider === 'local-browser') {
    return `local:${settings.localModelId}`;
  }
  if (settings.provider === 'gemini-embedding-2') {
    return 'remote:gemini-embedding-2';
  }
  const normalizedUrl = settings.remoteEndpointUrl.trim().replace(/\/+$/, '');
  const normalizedModel = settings.remoteModel.trim() || 'default';
  return `custom:${normalizedUrl}::${normalizedModel}`;
}
