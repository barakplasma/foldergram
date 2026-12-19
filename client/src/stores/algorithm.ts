import { defineStore } from 'pinia';
import { computed, ref } from 'vue';

import { fetchFeed } from '../api/gallery';
import { requestJson } from '../api/http';
import {
  probeDeviceResources,
  readSyncDeviceResourceSnapshot,
  recommendDefaultFromResources,
  type DeviceModelRecommendation
} from '../ai/device-resources';
import {
  computePostEmbedding,
  detectBrowserExecutionCapabilities,
  preloadLocalModel,
  setModelProgressListener,
  testRemoteEmbeddingEndpoint
} from '../ai/embedding-client';
import {
  buildTasteProfile,
  rankCandidates,
  type RankedPost,
  type TasteProfile
} from '../ai/recommendation-engine';
import {
  clearAllEngagements,
  clearEmbeddingsForProvider,
  clearModelLoadGuard,
  consumeCrashedModelId,
  loadAlgorithmSettings,
  loadAllEngagements,
  loadEmbeddingsForProvider,
  markModelLoadStarted,
  saveAlgorithmSettings,
  saveEmbedding,
  saveEngagement
} from '../ai/storage';
import {
  DEFAULT_ALGORITHM_SETTINGS,
  getProviderKey,
  LOCAL_MODEL_OPTIONS,
  resolveActiveLocalModelId,
  type AlgorithmSettings,
  type BrowserExecutionCapabilities,
  type ModelLoadProgress,
  type PostEngagement
} from '../ai/types';
import type { FeedItem } from '../types/api';

const MAX_DWELL_FLUSH_MS = 45_000;
const QUICK_SKIP_THRESHOLD_MS = 850;
const MIN_RECORDABLE_DWELL_MS = 250;

export const useAlgorithmStore = defineStore('algorithm', () => {
  const settings = ref<AlgorithmSettings>(loadAlgorithmSettings());
  const initialized = ref(false);
  const modelProgress = ref<ModelLoadProgress>({ status: 'idle', progress: 0 });
  const browserCapabilities = ref<BrowserExecutionCapabilities | null>(null);
  const deviceRecommendation = ref<DeviceModelRecommendation>(
    recommendDefaultFromResources(readSyncDeviceResourceSnapshot())
  );
  const geminiConfigured = ref<boolean | null>(null);
  const geminiModel = ref<string>('gemini-embedding-2');
  const openRouterStatus = ref<{
    connected: boolean;
    label: string | null;
    isFreeTier: boolean | null;
    limitRemaining: number | null;
    callbackUrl: string;
  }>({
    connected: false,
    label: null,
    isFreeTier: null,
    limitRemaining: null,
    callbackUrl: ''
  });

  const indexing = ref(false);
  const indexingTotal = ref(0);
  const indexingProcessed = ref(0);
  const lastError = ref<string | null>(null);

  // Kept outside deep Vue proxies for fast Float32Array vector math; bumped via version refs.
  const embeddings = new Map<number, Float32Array>();
  const engagements = new Map<number, PostEngagement>();
  const sessionSeenIds = new Set<number>();

  const embeddingsVersion = ref(0);
  const engagementsVersion = ref(0);
  const rankingSeed = ref(1);

  let initPromise: Promise<void> | null = null;
  let queueCancelToken = 0;
  let activeQueueItems = new Map<number, FeedItem>();
  let queueRunning = false;

  setModelProgressListener((progress) => {
    modelProgress.value = progress;
    if (progress.status === 'error' && progress.error) {
      lastError.value = progress.error;
    }
  });

  const providerKey = computed(() => getProviderKey(settings.value));

  const embeddedCount = computed(() => {
    void embeddingsVersion.value;
    return embeddings.size;
  });

  const activeEngineLabel = computed(() => {
    if (settings.value.provider === 'openrouter') {
      const model = settings.value.openRouterModel.trim() || 'google/gemini-embedding-2';
      return `OpenRouter · ${model.split('/').at(-1) || model}`;
    }
    if (settings.value.provider === 'gemini-embedding-2') {
      const model = settings.value.geminiModel.trim() || 'gemini-embedding-2';
      return settings.value.geminiBaseUrl.trim() ? `${model} (Self-hosted)` : model;
    }
    if (settings.value.provider === 'custom-remote') {
      return settings.value.remoteModel.trim() || 'Remote AI';
    }
    if (settings.value.localModelId === 'onnx-community/embeddinggemma-2-ONNX') {
      return 'Local · EmbeddingGemma 2 ONNX';
    }
    if (settings.value.localModelId === 'onnx-community/embeddinggemma-300m-ONNX') {
      return 'Local · EmbeddingGemma 300M ONNX';
    }
    if (settings.value.localModelId === 'custom-onnx') {
      const customName = settings.value.customLocalModelId.trim().split('/').at(-1);
      return customName ? `Local · ${customName}` : 'Local · Custom ONNX';
    }
    const model = LOCAL_MODEL_OPTIONS.find((option) => option.id === settings.value.localModelId);
    if (!model) {
      return 'Local AI';
    }
    if (model.id === 'Xenova/siglip-base-patch16-224') return 'Local · SigLIP ONNX';
    if (model.id === 'Xenova/clip-vit-base-patch32') return 'Local · CLIP ONNX';
    if (model.id === 'Xenova/dinov2-small') return 'Local · DINOv2 ONNX';
    return 'Local · Instant Visual';
  });

  const tasteProfile = computed<TasteProfile>(() => {
    void embeddingsVersion.value;
    void engagementsVersion.value;
    return buildTasteProfile(engagements, embeddings, settings.value.weights);
  });

  async function refreshBrowserCapabilities() {
    const caps = await detectBrowserExecutionCapabilities();
    browserCapabilities.value = caps;
    deviceRecommendation.value = await probeDeviceResources(caps);
  }

  async function refreshGeminiStatus() {
    try {
      const status = await requestJson<{ geminiConfigured: boolean; geminiModel: string }>('/api/ai/status');
      geminiConfigured.value = Boolean(status.geminiConfigured);
      if (status.geminiModel) {
        geminiModel.value = status.geminiModel;
      }
    } catch {
      geminiConfigured.value = false;
    }
  }

  async function refreshOpenRouterStatus() {
    try {
      const status = await requestJson<{
        connected: boolean;
        label: string | null;
        isFreeTier: boolean | null;
        limitRemaining: number | null;
        callbackUrl: string;
      }>('/api/openrouter/auth/status');
      openRouterStatus.value = {
        connected: Boolean(status.connected),
        label: status.label ?? null,
        isFreeTier: typeof status.isFreeTier === 'boolean' ? status.isFreeTier : null,
        limitRemaining: typeof status.limitRemaining === 'number' ? status.limitRemaining : null,
        callbackUrl: status.callbackUrl ?? ''
      };
    } catch {
      openRouterStatus.value = {
        connected: false,
        label: null,
        isFreeTier: null,
        limitRemaining: null,
        callbackUrl: ''
      };
    }
  }

  async function disconnectOpenRouter() {
    await requestJson<{ ok: boolean }>('/api/openrouter/auth/logout', {
      method: 'POST'
    });
    openRouterStatus.value = {
      ...openRouterStatus.value,
      connected: false,
      label: null,
      isFreeTier: null,
      limitRemaining: null
    };
  }

  async function initialize(force = false): Promise<void> {
    if (initialized.value && !force) {
      return;
    }

    if (initPromise && !force) {
      return initPromise;
    }

    initPromise = (async () => {
      // Crash-loop protection: if a previous tab crashed mid-model load (e.g., mobile OOM),
      // automatically step down to a lightweight safe model so the device never crash-loops.
      let recoveredFromCrash = false;
      const crashedModelId = consumeCrashedModelId();
      if (crashedModelId && settings.value.provider === 'local-browser') {
        const activeId = resolveActiveLocalModelId(settings.value);
        if (activeId === crashedModelId) {
          const fallbackModel =
            crashedModelId === 'Xenova/dinov2-small' ? 'browser-fast-visual' : 'Xenova/dinov2-small';
          settings.value = {
            ...settings.value,
            localModelId: fallbackModel,
            localModelUserSelected: true
          };
          saveAlgorithmSettings(settings.value);
          lastError.value = `Browser ran out of memory loading ${crashedModelId}. Switched automatically to ${fallbackModel === 'browser-fast-visual' ? 'Instant Visual (0 MB)' : 'DINOv2 Small (~25 MB)'}.`;
          recoveredFromCrash = true;
        }
      }

      // Probe real browser capabilities & storage quota so auto-selected defaults match actual device resources.
      const caps = await detectBrowserExecutionCapabilities();
      browserCapabilities.value = caps;
      const recommendation = await probeDeviceResources(caps);
      deviceRecommendation.value = recommendation;

      if (
        !recoveredFromCrash &&
        !settings.value.localModelUserSelected &&
        settings.value.provider === 'local-browser' &&
        (settings.value.localModelId !== recommendation.modelId ||
          settings.value.localExecutionProvider !== recommendation.executionProvider)
      ) {
        settings.value = {
          ...settings.value,
          localModelId: recommendation.modelId,
          localExecutionProvider: recommendation.executionProvider
        };
      }

      const [loadedEmbeddings, loadedEngagements] = await Promise.all([
        loadEmbeddingsForProvider(providerKey.value),
        loadAllEngagements()
      ]);

      embeddings.clear();
      for (const [postId, vector] of loadedEmbeddings.entries()) {
        embeddings.set(postId, vector);
      }
      embeddingsVersion.value += 1;

      if (engagements.size === 0 || force) {
        for (const [postId, record] of loadedEngagements.entries()) {
          if (!engagements.has(postId) || force) {
            engagements.set(postId, record);
          }
        }
        engagementsVersion.value += 1;
      }

      initialized.value = true;
      void refreshGeminiStatus();
      void refreshOpenRouterStatus();
    })();

    try {
      await initPromise;
    } finally {
      initPromise = null;
    }
  }

  function getOrCreateEngagement(item: Pick<FeedItem, 'id' | 'folderId' | 'mediaType'>): PostEngagement {
    const existing = engagements.get(item.id);
    if (existing) {
      if (existing.folderId !== item.folderId) {
        existing.folderId = item.folderId;
      }
      if (existing.mediaType !== item.mediaType) {
        existing.mediaType = item.mediaType;
      }
      return existing;
    }

    const created: PostEngagement = {
      postId: item.id,
      folderId: item.folderId,
      mediaType: item.mediaType,
      liked: false,
      saved: false,
      totalDwellMs: 0,
      videoWatchMs: 0,
      videoDurationMs: 0,
      videoLoops: 0,
      viewCount: 0,
      quickSkipCount: 0,
      openCount: 0,
      carouselSwipes: 0,
      lastInteractedAt: 0,
      lastViewedAt: 0
    };
    engagements.set(item.id, created);
    return created;
  }

  function persistEngagement(record: PostEngagement) {
    engagementsVersion.value += 1;
    void saveEngagement(record);
  }

  function recordLike(item: FeedItem, liked: boolean) {
    const record = getOrCreateEngagement(item);
    record.liked = liked;
    if (liked) {
      record.lastInteractedAt = Date.now();
    }
    persistEngagement(record);

    if (liked && settings.value.autoIndex && !embeddings.has(item.id)) {
      void ensureEmbeddingsForItems([item], { priorityIds: [item.id] });
    }
  }

  function syncLikedItems(items: readonly FeedItem[]) {
    let changed = false;
    const now = Date.now();

    for (const item of items) {
      const existing = engagements.get(item.id);
      if (!existing) {
        const created = getOrCreateEngagement(item);
        created.liked = true;
        created.lastInteractedAt = now;
        void saveEngagement(created);
        changed = true;
      } else if (!existing.liked) {
        existing.liked = true;
        existing.lastInteractedAt = existing.lastInteractedAt || now;
        void saveEngagement(existing);
        changed = true;
      }
    }

    if (changed) {
      engagementsVersion.value += 1;
    }
  }

  function recordSave(item: FeedItem, saved: boolean) {
    const record = getOrCreateEngagement(item);
    record.saved = saved;
    if (saved) {
      record.lastInteractedAt = Date.now();
    }
    persistEngagement(record);

    if (saved && settings.value.autoIndex && !embeddings.has(item.id)) {
      void ensureEmbeddingsForItems([item], { priorityIds: [item.id] });
    }
  }

  function recordDwell(item: Pick<FeedItem, 'id' | 'folderId' | 'mediaType'>, dwellMs: number) {
    if (!Number.isFinite(dwellMs) || dwellMs < MIN_RECORDABLE_DWELL_MS) {
      return;
    }

    const clamped = Math.min(MAX_DWELL_FLUSH_MS, Math.round(dwellMs));
    const record = getOrCreateEngagement(item);
    const now = Date.now();
    record.viewCount += 1;
    record.totalDwellMs += clamped;
    record.lastViewedAt = now;

    if (clamped < QUICK_SKIP_THRESHOLD_MS && !record.liked && !record.saved) {
      record.quickSkipCount += 1;
    } else if (clamped >= 1500) {
      record.lastInteractedAt = now;
    }

    persistEngagement(record);
  }

  function recordVideoWatch(
    item: Pick<FeedItem, 'id' | 'folderId' | 'mediaType' | 'durationMs'>,
    watchMs: number,
    durationMs?: number | null,
    loops = 0
  ) {
    if (!Number.isFinite(watchMs) || watchMs < 400) {
      return;
    }

    const clamped = Math.min(MAX_DWELL_FLUSH_MS * 2, Math.round(watchMs));
    const record = getOrCreateEngagement(item);
    const now = Date.now();
    record.viewCount += 1;
    record.totalDwellMs += clamped;
    record.videoWatchMs += clamped;
    if (durationMs && durationMs > 0) {
      record.videoDurationMs = durationMs;
    } else if (item.durationMs && item.durationMs > 0) {
      record.videoDurationMs = item.durationMs;
    }
    if (loops > 0) {
      record.videoLoops += loops;
    }
    record.lastViewedAt = now;

    if (clamped < QUICK_SKIP_THRESHOLD_MS && !record.liked && !record.saved) {
      record.quickSkipCount += 1;
    } else if (clamped >= 1500 || loops > 0) {
      record.lastInteractedAt = now;
    }

    persistEngagement(record);
  }

  function recordPostOpen(item: Pick<FeedItem, 'id' | 'folderId' | 'mediaType'>) {
    const record = getOrCreateEngagement(item);
    record.openCount += 1;
    record.lastInteractedAt = Date.now();
    persistEngagement(record);
  }

  function recordCarouselSwipe(item: Pick<FeedItem, 'id' | 'folderId' | 'mediaType'>) {
    const record = getOrCreateEngagement(item);
    record.carouselSwipes += 1;
    record.lastInteractedAt = Date.now();
    persistEngagement(record);
  }

  function markSessionSeen(postIds: Iterable<number>) {
    for (const id of postIds) {
      sessionSeenIds.add(id);
    }
  }

  function clearSessionSeen() {
    sessionSeenIds.clear();
  }

  function bumpRankingSeed(): number {
    rankingSeed.value = (rankingSeed.value + 1) % 2_147_483_647 || 1;
    return rankingSeed.value;
  }

  function rankItems(candidates: readonly FeedItem[], seedOverride?: number): RankedPost[] {
    const profile = buildTasteProfile(engagements, embeddings, settings.value.weights);
    return rankCandidates(candidates, profile, embeddings, engagements, {
      weights: settings.value.weights,
      explorationRate: settings.value.explorationRate,
      seed: seedOverride ?? rankingSeed.value,
      sessionSeenIds
    });
  }

  async function processEmbeddingQueue(token: number) {
    if (queueRunning) {
      return;
    }

    queueRunning = true;
    indexing.value = true;
    lastError.value = null;

    try {
      const currentKey = providerKey.value;
      const currentSettingsSnapshot = { ...settings.value, weights: { ...settings.value.weights } };
      const isLocalOnnx =
        currentSettingsSnapshot.provider === 'local-browser' &&
        currentSettingsSnapshot.localModelId !== 'browser-fast-visual';
      const activeLocalModelId = isLocalOnnx ? resolveActiveLocalModelId(currentSettingsSnapshot) : null;
      let modelVerifiedInSession = false;

      while (activeQueueItems.size > 0 && token === queueCancelToken) {
        const nextEntry = activeQueueItems.entries().next().value as [number, FeedItem] | undefined;
        if (!nextEntry) {
          break;
        }
        const [postId, item] = nextEntry;
        activeQueueItems.delete(postId);

        if (embeddings.has(postId)) {
          indexingProcessed.value += 1;
          continue;
        }

        try {
          if (activeLocalModelId && !modelVerifiedInSession) {
            markModelLoadStarted(activeLocalModelId);
          }

          const vector = await computePostEmbedding(item, currentSettingsSnapshot);

          if (activeLocalModelId && !modelVerifiedInSession) {
            clearModelLoadGuard();
            modelVerifiedInSession = true;
          }

          if (token !== queueCancelToken || providerKey.value !== currentKey) {
            break;
          }

          embeddings.set(postId, vector);
          embeddingsVersion.value += 1;
          await saveEmbedding(currentKey, postId, vector);
          indexingProcessed.value += 1;
        } catch (error) {
          if (activeLocalModelId) {
            clearModelLoadGuard();
          }
          const message = error instanceof Error ? error.message : 'Failed to compute image embedding.';
          lastError.value = message;

          // Stop early on fatal provider/worker errors (worker crash, OOM, missing key, unreachable endpoint).
          if (
            currentSettingsSnapshot.provider !== 'local-browser' ||
            message.includes('Web Workers are not supported') ||
            message.includes('worker crashed') ||
            message.includes('Failed to load browser ONNX') ||
            /out of memory|oom|allocation failed/i.test(message)
          ) {
            activeQueueItems.clear();
            break;
          }

          indexingProcessed.value += 1;
        }
      }
    } finally {
      clearModelLoadGuard();
      queueRunning = false;
      if (token === queueCancelToken) {
        indexing.value = false;
      }
    }
  }

  async function ensureEmbeddingsForItems(
    items: readonly FeedItem[],
    options: { priorityIds?: Iterable<number>; force?: boolean } = {}
  ): Promise<void> {
    await initialize();

    if (!options.force && !settings.value.autoIndex) {
      return;
    }

    if (settings.value.provider === 'custom-remote' && !settings.value.remoteEndpointUrl.trim()) {
      return;
    }

    if (
      settings.value.provider === 'gemini-embedding-2' &&
      geminiConfigured.value === false &&
      !settings.value.geminiBaseUrl.trim()
    ) {
      return;
    }

    const prioritySet = new Set<number>(options.priorityIds ?? []);
    // Always prioritize posts the user has already liked, saved, or dwelled on so the taste vector forms immediately.
    for (const engagement of engagements.values()) {
      if (engagement.liked || engagement.saved || engagement.totalDwellMs >= 1500) {
        prioritySet.add(engagement.postId);
      }
    }

    const missingPriority: FeedItem[] = [];
    const missingRest: FeedItem[] = [];

    for (const item of items) {
      if (embeddings.has(item.id) || activeQueueItems.has(item.id)) {
        continue;
      }
      if (prioritySet.has(item.id)) {
        missingPriority.push(item);
      } else {
        missingRest.push(item);
      }
    }

    const toQueue = [...missingPriority, ...missingRest];
    if (toQueue.length === 0) {
      return;
    }

    if (!queueRunning) {
      indexingProcessed.value = 0;
      indexingTotal.value = toQueue.length;
    } else {
      indexingTotal.value += toQueue.length;
    }

    // Re-order activeQueueItems so priority items run first.
    const nextQueue = new Map<number, FeedItem>();
    for (const item of missingPriority) {
      nextQueue.set(item.id, item);
    }
    for (const [id, item] of activeQueueItems.entries()) {
      if (!nextQueue.has(id)) {
        nextQueue.set(id, item);
      }
    }
    for (const item of missingRest) {
      if (!nextQueue.has(item.id)) {
        nextQueue.set(item.id, item);
      }
    }
    activeQueueItems = nextQueue;

    await processEmbeddingQueue(queueCancelToken);
  }

  function pauseIndexing() {
    queueCancelToken += 1;
    activeQueueItems.clear();
    indexing.value = false;
  }

  async function indexFullLibrary(maxPages = 8): Promise<void> {
    await initialize();
    lastError.value = null;

    const collected: FeedItem[] = [];
    const seen = new Set<number>();

    for (let page = 1; page <= maxPages; page += 1) {
      const payload = await fetchFeed(page, 60, 'recent');
      for (const item of payload.items) {
        if (!seen.has(item.id)) {
          seen.add(item.id);
          collected.push(item);
        }
      }
      if (!payload.hasMore || payload.items.length === 0) {
        break;
      }
    }

    await ensureEmbeddingsForItems(collected, { force: true });
  }

  async function preloadCurrentModel(): Promise<void> {
    if (settings.value.provider !== 'local-browser') {
      return;
    }
    lastError.value = null;
    const activeModelId =
      settings.value.localModelId !== 'browser-fast-visual'
        ? resolveActiveLocalModelId(settings.value)
        : null;
    try {
      if (activeModelId) {
        markModelLoadStarted(activeModelId);
      }
      await preloadLocalModel(settings.value);
      clearModelLoadGuard();
    } catch (error) {
      clearModelLoadGuard();
      lastError.value = error instanceof Error ? error.message : 'Failed to download local AI model.';
      throw error;
    }
  }

  async function testEndpoint() {
    lastError.value = null;
    try {
      return await testRemoteEmbeddingEndpoint(settings.value);
    } catch (error) {
      lastError.value = error instanceof Error ? error.message : 'Endpoint test failed.';
      throw error;
    }
  }

  async function updateSettings(partial: Partial<AlgorithmSettings>) {
    const previousKey = providerKey.value;
    const nextSettings: AlgorithmSettings = {
      ...settings.value,
      ...partial,
      weights: {
        ...settings.value.weights,
        ...(partial.weights ?? {})
      }
    };

    settings.value = nextSettings;
    saveAlgorithmSettings(nextSettings);
    lastError.value = null;

    const nextKey = getProviderKey(nextSettings);
    if (nextKey !== previousKey) {
      pauseIndexing();
      modelProgress.value = { status: 'idle', progress: 0 };
      const cached = await loadEmbeddingsForProvider(nextKey);
      embeddings.clear();
      for (const [postId, vector] of cached.entries()) {
        embeddings.set(postId, vector);
      }
      embeddingsVersion.value += 1;
    }
  }

  async function clearEmbeddingCache(allProviders = false) {
    pauseIndexing();
    await clearEmbeddingsForProvider(allProviders ? undefined : providerKey.value);
    embeddings.clear();
    embeddingsVersion.value += 1;
    indexingProcessed.value = 0;
    indexingTotal.value = 0;
  }

  async function resetTasteProfile() {
    await clearAllEngagements();
    engagements.clear();
    sessionSeenIds.clear();
    engagementsVersion.value += 1;
  }

  async function applyRecommendedLocalModel() {
    const rec = deviceRecommendation.value;
    await updateSettings({
      provider: 'local-browser',
      localModelId: rec.modelId,
      localModelUserSelected: false,
      localExecutionProvider: rec.executionProvider
    });
  }

  function resetWeightsToDefaults() {
    void updateSettings({
      explorationRate: DEFAULT_ALGORITHM_SETTINGS.explorationRate,
      weights: { ...DEFAULT_ALGORITHM_SETTINGS.weights }
    });
  }

  return {
    settings,
    initialized,
    modelProgress,
    browserCapabilities,
    deviceRecommendation,
    geminiConfigured,
    geminiModel,
    openRouterStatus,
    indexing,
    indexingTotal,
    indexingProcessed,
    lastError,
    embeddingsVersion,
    engagementsVersion,
    rankingSeed,
    providerKey,
    embeddedCount,
    activeEngineLabel,
    tasteProfile,
    initialize,
    refreshBrowserCapabilities,
    refreshGeminiStatus,
    refreshOpenRouterStatus,
    disconnectOpenRouter,
    recordLike,
    syncLikedItems,
    recordSave,
    recordDwell,
    recordVideoWatch,
    recordPostOpen,
    recordCarouselSwipe,
    markSessionSeen,
    clearSessionSeen,
    bumpRankingSeed,
    rankItems,
    ensureEmbeddingsForItems,
    pauseIndexing,
    indexFullLibrary,
    preloadCurrentModel,
    testEndpoint,
    updateSettings,
    applyRecommendedLocalModel,
    clearEmbeddingCache,
    resetTasteProfile,
    resetWeightsToDefaults
  };
});
