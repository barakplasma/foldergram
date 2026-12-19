import {
  readSyncDeviceResourceSnapshot,
  recommendDefaultFromResources
} from './device-resources';
import {
  DEFAULT_ALGORITHM_SETTINGS,
  type AlgorithmSettings,
  type PostEngagement,
  type StoredEmbedding
} from './types';

const DB_NAME = 'foldergram-ai-v1';
const DB_VERSION = 1;
const EMBEDDINGS_STORE = 'embeddings';
const ENGAGEMENTS_STORE = 'engagements';
const SETTINGS_STORAGE_KEY = 'foldergram-ai-settings-v1';
const CRASH_GUARD_STORAGE_KEY = 'foldergram-ai-model-inflight-v1';
const CRASH_GUARD_TTL_MS = 24 * 60 * 60 * 1000;

// In-memory fallback when IndexedDB is unavailable (e.g., jsdom tests or strict private browsing).
const memoryEmbeddings = new Map<string, StoredEmbedding>();
const memoryEngagements = new Map<number, PostEngagement>();

let dbPromise: Promise<IDBDatabase | null> | null = null;

function openAiDatabase(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === 'undefined') {
    return Promise.resolve(null);
  }

  if (dbPromise) {
    return dbPromise;
  }

  dbPromise = new Promise((resolve) => {
    try {
      const request = indexedDB.open(DB_NAME, DB_VERSION);

      request.onupgradeneeded = () => {
        const db = request.result;
        if (!db.objectStoreNames.contains(EMBEDDINGS_STORE)) {
          const store = db.createObjectStore(EMBEDDINGS_STORE, { keyPath: 'key' });
          store.createIndex('by_provider', 'providerKey', { unique: false });
          store.createIndex('by_post', 'postId', { unique: false });
        }
        if (!db.objectStoreNames.contains(ENGAGEMENTS_STORE)) {
          db.createObjectStore(ENGAGEMENTS_STORE, { keyPath: 'postId' });
        }
      };

      request.onsuccess = () => resolve(request.result);
      request.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });

  return dbPromise;
}

export function loadAlgorithmSettings(): AlgorithmSettings {
  const recommended = recommendDefaultFromResources(readSyncDeviceResourceSnapshot());
  const defaultLocalModelId = recommended.modelId;
  if (typeof window === 'undefined') {
    return {
      ...DEFAULT_ALGORITHM_SETTINGS,
      localModelId: defaultLocalModelId,
      localModelUserSelected: false,
      localExecutionProvider: recommended.executionProvider,
      weights: { ...DEFAULT_ALGORITHM_SETTINGS.weights }
    };
  }

  try {
    const raw = window.localStorage.getItem(SETTINGS_STORAGE_KEY);
    if (!raw) {
      return {
        ...DEFAULT_ALGORITHM_SETTINGS,
        localModelId: defaultLocalModelId,
        localModelUserSelected: false,
        localExecutionProvider: recommended.executionProvider,
        weights: { ...DEFAULT_ALGORITHM_SETTINGS.weights }
      };
    }

    const parsed = JSON.parse(raw) as Partial<AlgorithmSettings>;
    const provider =
      parsed.provider === 'local-browser' ||
      parsed.provider === 'openrouter' ||
      parsed.provider === 'gemini-embedding-2' ||
      parsed.provider === 'custom-remote'
        ? parsed.provider
        : DEFAULT_ALGORITHM_SETTINGS.provider;

    const localModelId =
      parsed.localModelId === 'onnx-community/embeddinggemma-2-ONNX' ||
      parsed.localModelId === 'onnx-community/embeddinggemma-300m-ONNX' ||
      parsed.localModelId === 'Xenova/siglip-base-patch16-224' ||
      parsed.localModelId === 'Xenova/clip-vit-base-patch32' ||
      parsed.localModelId === 'Xenova/dinov2-small' ||
      parsed.localModelId === 'browser-fast-visual' ||
      parsed.localModelId === 'custom-onnx'
        ? parsed.localModelId
        : defaultLocalModelId;

    const localExecutionProvider =
      parsed.localExecutionProvider === 'auto' ||
      parsed.localExecutionProvider === 'webnn-npu' ||
      parsed.localExecutionProvider === 'webnn-gpu' ||
      parsed.localExecutionProvider === 'webnn-cpu' ||
      parsed.localExecutionProvider === 'webgpu' ||
      parsed.localExecutionProvider === 'wasm'
        ? parsed.localExecutionProvider
        : DEFAULT_ALGORITHM_SETTINGS.localExecutionProvider;

    const webnnPowerPreference =
      parsed.webnnPowerPreference === 'default' ||
      parsed.webnnPowerPreference === 'high-performance' ||
      parsed.webnnPowerPreference === 'low-power'
        ? parsed.webnnPowerPreference
        : DEFAULT_ALGORITHM_SETTINGS.webnnPowerPreference;

    const remoteFormat =
      parsed.remoteFormat === 'auto' ||
      parsed.remoteFormat === 'gemini' ||
      parsed.remoteFormat === 'openai' ||
      parsed.remoteFormat === 'ollama' ||
      parsed.remoteFormat === 'custom'
        ? parsed.remoteFormat
        : DEFAULT_ALGORITHM_SETTINGS.remoteFormat;

    const explorationRate =
      typeof parsed.explorationRate === 'number' && Number.isFinite(parsed.explorationRate)
        ? Math.min(0.45, Math.max(0, parsed.explorationRate))
        : DEFAULT_ALGORITHM_SETTINGS.explorationRate;

    const rawWeights = parsed.weights ?? ({} as Partial<AlgorithmSettings['weights']>);
    const clampWeight = (value: unknown, fallback: number) =>
      typeof value === 'number' && Number.isFinite(value) ? Math.min(6, Math.max(0, value)) : fallback;

    return {
      provider,
      localModelId,
      localModelUserSelected:
        typeof parsed.localModelUserSelected === 'boolean'
          ? parsed.localModelUserSelected
          : Boolean(parsed.localModelId),
      customLocalModelId:
        typeof parsed.customLocalModelId === 'string'
          ? parsed.customLocalModelId
          : DEFAULT_ALGORITHM_SETTINGS.customLocalModelId,
      localExecutionProvider,
      webnnPowerPreference,
      geminiModel:
        typeof parsed.geminiModel === 'string' && parsed.geminiModel.trim()
          ? parsed.geminiModel.trim()
          : DEFAULT_ALGORITHM_SETTINGS.geminiModel,
      geminiBaseUrl: typeof parsed.geminiBaseUrl === 'string' ? parsed.geminiBaseUrl : '',
      openRouterModel:
        typeof parsed.openRouterModel === 'string' && parsed.openRouterModel.trim()
          ? parsed.openRouterModel.trim()
          : DEFAULT_ALGORITHM_SETTINGS.openRouterModel,
      remoteEndpointUrl: typeof parsed.remoteEndpointUrl === 'string' ? parsed.remoteEndpointUrl : '',
      remoteModel: typeof parsed.remoteModel === 'string' ? parsed.remoteModel : DEFAULT_ALGORITHM_SETTINGS.remoteModel,
      remoteFormat,
      explorationRate,
      autoIndex: typeof parsed.autoIndex === 'boolean' ? parsed.autoIndex : DEFAULT_ALGORITHM_SETTINGS.autoIndex,
      weights: {
        like: clampWeight(rawWeights.like, DEFAULT_ALGORITHM_SETTINGS.weights.like),
        save: clampWeight(rawWeights.save, DEFAULT_ALGORITHM_SETTINGS.weights.save),
        dwell: clampWeight(rawWeights.dwell, DEFAULT_ALGORITHM_SETTINGS.weights.dwell),
        videoWatch: clampWeight(rawWeights.videoWatch, DEFAULT_ALGORITHM_SETTINGS.weights.videoWatch)
      }
    };
  } catch {
    return { ...DEFAULT_ALGORITHM_SETTINGS, weights: { ...DEFAULT_ALGORITHM_SETTINGS.weights } };
  }
}

export function saveAlgorithmSettings(settings: AlgorithmSettings): void {
  if (typeof window === 'undefined') {
    return;
  }

  try {
    window.localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(settings));
  } catch {
    // Ignore storage quota errors in restricted browsing modes.
  }
}

export function markModelLoadStarted(modelId: string): void {
  if (typeof window === 'undefined') {
    return;
  }
  try {
    window.localStorage.setItem(
      CRASH_GUARD_STORAGE_KEY,
      JSON.stringify({ modelId, startedAt: Date.now() })
    );
  } catch {
    // Ignore storage errors.
  }
}

export function clearModelLoadGuard(): void {
  if (typeof window === 'undefined') {
    return;
  }
  try {
    window.localStorage.removeItem(CRASH_GUARD_STORAGE_KEY);
  } catch {
    // Ignore storage errors.
  }
}

export function consumeCrashedModelId(): string | null {
  if (typeof window === 'undefined') {
    return null;
  }
  try {
    const raw = window.localStorage.getItem(CRASH_GUARD_STORAGE_KEY);
    if (!raw) {
      return null;
    }
    window.localStorage.removeItem(CRASH_GUARD_STORAGE_KEY);
    const parsed = JSON.parse(raw) as { modelId?: unknown; startedAt?: unknown };
    if (
      typeof parsed.modelId === 'string' &&
      parsed.modelId.trim().length > 0 &&
      typeof parsed.startedAt === 'number' &&
      Date.now() - parsed.startedAt < CRASH_GUARD_TTL_MS
    ) {
      return parsed.modelId;
    }
    return null;
  } catch {
    return null;
  }
}

export async function loadEmbeddingsForProvider(providerKey: string): Promise<Map<number, Float32Array>> {
  const result = new Map<number, Float32Array>();
  const db = await openAiDatabase();

  if (!db) {
    for (const entry of memoryEmbeddings.values()) {
      if (entry.providerKey === providerKey) {
        result.set(entry.postId, Float32Array.from(entry.vector));
      }
    }
    return result;
  }

  return new Promise((resolve) => {
    try {
      const tx = db.transaction(EMBEDDINGS_STORE, 'readonly');
      const index = tx.objectStore(EMBEDDINGS_STORE).index('by_provider');
      const request = index.getAll(IDBKeyRange.only(providerKey));

      request.onsuccess = () => {
        const rows = (request.result ?? []) as StoredEmbedding[];
        for (const row of rows) {
          if (typeof row.postId === 'number' && Array.isArray(row.vector) && row.vector.length > 0) {
            result.set(row.postId, Float32Array.from(row.vector));
          }
        }
        resolve(result);
      };
      request.onerror = () => resolve(result);
    } catch {
      resolve(result);
    }
  });
}

export async function saveEmbedding(providerKey: string, postId: number, vector: Float32Array): Promise<void> {
  const record: StoredEmbedding = {
    key: `${providerKey}:${postId}`,
    postId,
    providerKey,
    vector: Array.from(vector),
    dims: vector.length,
    updatedAt: Date.now()
  };

  memoryEmbeddings.set(record.key, record);
  const db = await openAiDatabase();
  if (!db) {
    return;
  }

  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction(EMBEDDINGS_STORE, 'readwrite');
      tx.objectStore(EMBEDDINGS_STORE).put(record);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    } catch {
      resolve();
    }
  });
}

export async function clearEmbeddingsForProvider(providerKey?: string): Promise<void> {
  if (providerKey) {
    for (const [key, entry] of memoryEmbeddings.entries()) {
      if (entry.providerKey === providerKey) {
        memoryEmbeddings.delete(key);
      }
    }
  } else {
    memoryEmbeddings.clear();
  }

  const db = await openAiDatabase();
  if (!db) {
    return;
  }

  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction(EMBEDDINGS_STORE, 'readwrite');
      const store = tx.objectStore(EMBEDDINGS_STORE);

      if (!providerKey) {
        store.clear();
      } else {
        const index = store.index('by_provider');
        const cursorReq = index.openCursor(IDBKeyRange.only(providerKey));
        cursorReq.onsuccess = () => {
          const cursor = cursorReq.result;
          if (cursor) {
            cursor.delete();
            cursor.continue();
          }
        };
      }

      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    } catch {
      resolve();
    }
  });
}

export async function loadAllEngagements(): Promise<Map<number, PostEngagement>> {
  const result = new Map<number, PostEngagement>();
  const db = await openAiDatabase();

  if (!db) {
    for (const [postId, engagement] of memoryEngagements.entries()) {
      result.set(postId, { ...engagement });
    }
    return result;
  }

  return new Promise((resolve) => {
    try {
      const tx = db.transaction(ENGAGEMENTS_STORE, 'readonly');
      const request = tx.objectStore(ENGAGEMENTS_STORE).getAll();
      request.onsuccess = () => {
        const rows = (request.result ?? []) as PostEngagement[];
        for (const row of rows) {
          if (typeof row.postId === 'number') {
            result.set(row.postId, row);
          }
        }
        resolve(result);
      };
      request.onerror = () => resolve(result);
    } catch {
      resolve(result);
    }
  });
}

export async function saveEngagement(engagement: PostEngagement): Promise<void> {
  const copy = { ...engagement };
  memoryEngagements.set(copy.postId, copy);

  const db = await openAiDatabase();
  if (!db) {
    return;
  }

  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction(ENGAGEMENTS_STORE, 'readwrite');
      tx.objectStore(ENGAGEMENTS_STORE).put(copy);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    } catch {
      resolve();
    }
  });
}

export async function clearAllEngagements(): Promise<void> {
  memoryEngagements.clear();

  const db = await openAiDatabase();
  if (!db) {
    return;
  }

  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction(ENGAGEMENTS_STORE, 'readwrite');
      tx.objectStore(ENGAGEMENTS_STORE).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    } catch {
      resolve();
    }
  });
}
