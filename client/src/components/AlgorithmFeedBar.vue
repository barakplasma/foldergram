<template>
  <section
    class="home-layout__feed-width mx-auto w-full max-w-[29.375rem] rounded-[0.9rem] border border-border bg-surface px-4 py-3 grid gap-2.5"
    data-test="algorithm-feed-bar"
  >
    <div class="flex items-center justify-between gap-2 flex-wrap">
      <div class="flex items-center gap-2 min-w-0">
        <span class="i-fluent-sparkle-20-filled h-4 w-4 shrink-0 text-accent-strong" aria-hidden="true" />
        <strong class="text-[0.82rem] font-semibold text-text truncate">
          {{ algorithmStore.activeEngineLabel }}
        </strong>
        <span class="text-[0.74rem] text-muted whitespace-nowrap">
          · {{ t('algorithm.bar.embeddedCount', { count: algorithmStore.embeddedCount }) }}
        </span>
      </div>

      <div class="flex items-center gap-1.5 shrink-0">
        <button
          class="inline-flex items-center gap-1 min-h-7 px-2.5 rounded-[0.55rem] border border-border bg-surface-alt text-[0.74rem] font-semibold text-text cursor-pointer transition-colors duration-150 hover:border-text/25"
          type="button"
          @click="feedStore.refreshAlgorithmRanking()"
        >
          <span class="i-fluent-arrow-clockwise-16-regular h-3.5 w-3.5" aria-hidden="true" />
          {{ t('algorithm.bar.refresh') }}
        </button>

        <button
          v-if="algorithmStore.indexing"
          class="inline-flex items-center gap-1 min-h-7 px-2.5 rounded-[0.55rem] border border-border bg-surface-alt text-[0.74rem] font-semibold text-text cursor-pointer transition-colors duration-150 hover:border-text/25"
          type="button"
          @click="algorithmStore.pauseIndexing()"
        >
          {{ t('algorithm.bar.pause') }}
        </button>
        <button
          v-else-if="hasUnembeddedPosts"
          class="inline-flex items-center gap-1 min-h-7 px-2.5 rounded-[0.55rem] border border-border bg-surface-alt text-[0.74rem] font-semibold text-text cursor-pointer transition-colors duration-150 hover:border-text/25"
          type="button"
          @click="algorithmStore.indexFullLibrary()"
        >
          {{ t('algorithm.bar.indexLibrary') }}
        </button>

        <RouterLink
          class="inline-flex items-center justify-center h-7 w-7 rounded-[0.55rem] border border-border bg-transparent text-muted no-underline transition-colors duration-150 hover:bg-surface-alt hover:text-text"
          :to="{ name: 'settings', query: { category: 'general' }, hash: '#algorithm' }"
          :aria-label="t('algorithm.bar.openSettings')"
          :title="t('algorithm.bar.openSettings')"
        >
          <span class="i-fluent-settings-16-regular h-3.5 w-3.5" aria-hidden="true" />
        </RouterLink>
      </div>
    </div>

    <div v-if="showProgress" class="grid gap-1">
      <div class="flex items-center justify-between gap-2 text-[0.73rem] text-muted">
        <span class="truncate">{{ progressLabel }}</span>
        <span class="font-semibold text-text tabular-nums">{{ progressPercent }}%</span>
      </div>
      <div class="h-1.5 w-full overflow-hidden rounded-full bg-surface-alt">
        <div
          class="h-full rounded-full bg-accent transition-[width] duration-200"
          :style="{ width: `${progressPercent}%` }"
        />
      </div>
    </div>

    <p class="m-0 text-[0.76rem] leading-[1.4] text-muted">
      <template v-if="signalCounts.totalSignals === 0">
        {{ t('algorithm.bar.coldStartHint') }}
      </template>
      <template v-else>
        {{
          t('algorithm.bar.signalSummary', {
            likes: signalCounts.likes,
            saves: signalCounts.saves,
            dwelled: signalCounts.dwelled
          })
        }}
      </template>
    </p>

    <p
      v-if="algorithmStore.lastError"
      class="m-0 rounded-[0.6rem] border border-[rgba(214,48,49,0.22)] bg-[rgba(214,48,49,0.08)] px-3 py-2 text-[0.75rem] text-[#c0392b]"
      role="alert"
    >
      {{ algorithmStore.lastError }}
    </p>
  </section>
</template>

<script setup lang="ts">
import { computed, onMounted } from 'vue';
import { useI18n } from 'vue-i18n';
import { RouterLink } from 'vue-router';

import { useAlgorithmStore } from '../stores/algorithm';
import { useAppStore } from '../stores/app';
import { useFeedStore } from '../stores/feed';

const { t } = useI18n();
const algorithmStore = useAlgorithmStore();
const appStore = useAppStore();
const feedStore = useFeedStore();

const signalCounts = computed(() => algorithmStore.tasteProfile.signalCounts);

const totalLibraryPosts = computed(() => appStore.stats?.indexedImages ?? 0);
const hasUnembeddedPosts = computed(
  () => totalLibraryPosts.value === 0 || algorithmStore.embeddedCount < totalLibraryPosts.value
);

const isLoadingModel = computed(() => algorithmStore.modelProgress.status === 'loading');
const showProgress = computed(() => isLoadingModel.value || (algorithmStore.indexing && algorithmStore.indexingTotal > 0));

const progressPercent = computed(() => {
  if (isLoadingModel.value) {
    return Math.min(100, Math.max(2, Math.round(algorithmStore.modelProgress.progress)));
  }
  if (algorithmStore.indexingTotal <= 0) {
    return 0;
  }
  return Math.min(100, Math.round((algorithmStore.indexingProcessed / algorithmStore.indexingTotal) * 100));
});

const progressLabel = computed(() => {
  if (isLoadingModel.value) {
    return t('algorithm.bar.loadingModel');
  }
  return t('algorithm.bar.indexingProgress', {
    done: algorithmStore.indexingProcessed,
    total: algorithmStore.indexingTotal
  });
});

onMounted(() => {
  void algorithmStore.initialize();
});
</script>
