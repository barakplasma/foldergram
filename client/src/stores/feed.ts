import { defineStore } from 'pinia';

import { fetchFeed } from '../api/gallery';
import { i18n } from '../locales';
import type { FeedItem, FeedMode } from '../types/api';
import { updateCaptionInItems } from '../utils/caption';
import { useAlgorithmStore } from './algorithm';
import { useLikesStore } from './likes';

interface FeedState {
  mode: FeedMode;
  loadedMode: FeedMode | null;
  items: FeedItem[];
  page: number;
  limit: number;
  hasMore: boolean;
  loading: boolean;
  error: string | null;
  initialized: boolean;
  randomSeed: number | null;
  reloadRequested: boolean;
  generation: number;
  algorithmQueue: FeedItem[];
  algorithmOffset: number;
}

const ALGORITHM_CANDIDATE_PAGE_SIZE = 60;
const ALGORITHM_MAX_CANDIDATE_PAGES = 4;

function createRandomSeed(): number {
  const cryptoObject = globalThis.crypto;
  if (cryptoObject?.getRandomValues) {
    return cryptoObject.getRandomValues(new Uint32Array(1))[0] ?? Math.floor(Math.random() * 2_147_483_647);
  }

  return Math.floor(Math.random() * 2_147_483_647);
}

export const useFeedStore = defineStore('feed', {
  state: (): FeedState => ({
    mode: 'random',
    loadedMode: null,
    items: [],
    page: 1,
    limit: 18,
    hasMore: true,
    loading: false,
    error: null,
    initialized: false,
    randomSeed: null,
    reloadRequested: false,
    generation: 0,
    algorithmQueue: [],
    algorithmOffset: 0
  }),
  actions: {
    initializeMode(mode: FeedMode = 'random') {
      this.mode = mode;

      if (mode !== 'random' && mode !== 'algorithm') {
        this.randomSeed = null;
      }
    },

    ensureRandomSeed() {
      if (this.randomSeed !== null) {
        return this.randomSeed;
      }

      this.randomSeed = createRandomSeed();
      return this.randomSeed;
    },

    async setMode(mode: FeedMode) {
      if (this.mode === mode && this.initialized && mode !== 'random' && mode !== 'algorithm') {
        return;
      }

      this.mode = mode;
      this.randomSeed = mode === 'random' || mode === 'algorithm' ? createRandomSeed() : null;
      if (mode === 'algorithm') {
        const algorithmStore = useAlgorithmStore();
        algorithmStore.bumpRankingSeed();
      }
      await this.loadInitial(true);
    },

    async refreshAlgorithmRanking() {
      if (this.mode !== 'algorithm') {
        await this.setMode('algorithm');
        return;
      }

      const algorithmStore = useAlgorithmStore();
      algorithmStore.bumpRankingSeed();

      if (this.algorithmQueue.length > 0) {
        const ranked = algorithmStore.rankItems(this.algorithmQueue, this.randomSeed ?? undefined).map((entry) => entry.item);
        this.algorithmQueue = ranked;
        this.items = ranked.slice(0, this.limit);
        this.algorithmOffset = this.items.length;
        this.hasMore = this.algorithmOffset < this.algorithmQueue.length;
        algorithmStore.markSessionSeen(this.items.map((item) => item.id));
        return;
      }

      await this.loadInitial(true);
    },

    removeImage(id: number) {
      this.items = this.items.filter((item) => item.id !== id);
      this.algorithmQueue = this.algorithmQueue.filter((item) => item.id !== id);
    },

    removeFolderItems(folderSlug: string) {
      this.items = this.items.filter((item) => item.folderSlug !== folderSlug);
      this.algorithmQueue = this.algorithmQueue.filter((item) => item.folderSlug !== folderSlug);
    },

    updateImageCaption(id: number, caption: string | null) {
      this.items = updateCaptionInItems(this.items, id, caption);
      this.algorithmQueue = updateCaptionInItems(this.algorithmQueue, id, caption);
    },

    resetForRebuild() {
      this.generation++;
      this.loadedMode = null;
      this.items = [];
      this.algorithmQueue = [];
      this.algorithmOffset = 0;
      this.page = 1;
      this.hasMore = true;
      this.loading = false;
      this.error = null;
      this.initialized = false;
      this.reloadRequested = false;
    },

    async loadInitial(force = false) {
      const queueRequiresSeed = this.mode === 'random';
      const queueMatchesMode = this.loadedMode === this.mode && (!queueRequiresSeed || this.randomSeed !== null);

      if (this.loading) {
        if (force || !queueMatchesMode) {
          this.reloadRequested = true;
        }
        return;
      }

      if (this.initialized && !force && queueMatchesMode) {
        return;
      }

      this.items = [];
      this.algorithmQueue = [];
      this.algorithmOffset = 0;
      this.loadedMode = null;
      this.page = 1;
      this.hasMore = true;
      this.initialized = false;
      this.reloadRequested = false;
      await this.loadMore();
    },

    async loadMore() {
      if (this.loading || !this.hasMore) {
        return;
      }

      if (this.mode === 'algorithm' && this.algorithmQueue.length > 0) {
        const nextSlice = this.algorithmQueue.slice(this.algorithmOffset, this.algorithmOffset + this.limit);
        if (nextSlice.length > 0) {
          this.items.push(...nextSlice);
          this.algorithmOffset += nextSlice.length;
          this.hasMore = this.algorithmOffset < this.algorithmQueue.length;
          useAlgorithmStore().markSessionSeen(nextSlice.map((item) => item.id));
          return;
        }
        this.hasMore = false;
        return;
      }

      this.loading = true;
      this.error = null;
      const requestMode = this.mode;
      const requestPage = this.page;
      const requestSeed = requestMode === 'random' || requestMode === 'algorithm' ? this.ensureRandomSeed() : undefined;
      const generation = this.generation;

      try {
        if (requestMode === 'algorithm') {
          const algorithmStore = useAlgorithmStore();
          const likesStore = useLikesStore();
          await algorithmStore.initialize();
          if (likesStore.items.length > 0) {
            algorithmStore.syncLikedItems(likesStore.items);
          }

          const candidateMap = new Map<number, FeedItem>();
          for (let candidatePage = 1; candidatePage <= ALGORITHM_MAX_CANDIDATE_PAGES; candidatePage += 1) {
            const payload = await fetchFeed(candidatePage, ALGORITHM_CANDIDATE_PAGE_SIZE, 'algorithm', requestSeed);
            if (generation !== this.generation || this.mode !== requestMode) {
              return;
            }
            for (const item of payload.items) {
              if (!candidateMap.has(item.id)) {
                candidateMap.set(item.id, item);
              }
            }
            if (!payload.hasMore || payload.items.length === 0) {
              break;
            }
          }

          // Include liked items in the candidate/embedding pool so taste vectors always cover liked posts.
          const embeddingTargets: FeedItem[] = [...candidateMap.values()];
          for (const liked of likesStore.items) {
            if (!candidateMap.has(liked.id)) {
              embeddingTargets.push(liked);
            }
          }

          const ranked = algorithmStore.rankItems([...candidateMap.values()], requestSeed).map((entry) => entry.item);
          this.algorithmQueue = ranked;
          this.items = ranked.slice(0, this.limit);
          this.algorithmOffset = this.items.length;
          this.loadedMode = 'algorithm';
          this.page = 2;
          this.hasMore = this.algorithmOffset < this.algorithmQueue.length;
          this.initialized = true;
          algorithmStore.markSessionSeen(this.items.map((item) => item.id));

          // Kick off background embedding in the browser worker (or configured remote endpoint).
          void algorithmStore.ensureEmbeddingsForItems(embeddingTargets, {
            priorityIds: likesStore.likedIds
          });
          return;
        }

        const payload = await fetchFeed(requestPage, this.limit, requestMode, requestSeed);
        if (generation !== this.generation) return;

        const modeChanged = this.mode !== requestMode;
        const seedChanged = requestMode === 'random' && this.randomSeed !== requestSeed;
        const pageChanged = this.page !== requestPage;

        if (modeChanged || seedChanged || pageChanged) {
          return;
        }

        this.items.push(...payload.items);
        this.loadedMode = payload.mode ?? requestMode;
        this.page += 1;
        this.hasMore = payload.hasMore;
        this.initialized = true;
      } catch (error) {
        if (generation !== this.generation) return;
        this.error = error instanceof Error ? error.message : i18n.global.t('errors.loadFeed');
      } finally {
        if (generation === this.generation) {
          this.loading = false;

          if (this.reloadRequested) {
            this.reloadRequested = false;
            await this.loadInitial(true);
          }
        }
      }
    }
  }
});
