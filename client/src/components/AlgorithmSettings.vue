<template>
  <section id="embeddings" class="card grid gap-5 p-8 max-sm:p-5">
    <div class="flex items-start justify-between gap-4 max-sm:flex-col">
      <div class="grid gap-1">
        <span class="eyebrow">{{ t('algorithm.settings.eyebrow') }}</span>
        <h2 class="m-0 text-[1.18rem]">{{ t('algorithm.settings.title') }}</h2>
        <p class="m-0 text-muted text-[0.9rem] leading-[1.5]">
          {{ t('algorithm.settings.description') }}
        </p>
      </div>
      <span
        class="inline-flex items-center justify-center min-h-8 px-[0.75rem] py-[0.35rem] rounded-full text-[0.76rem] font-bold whitespace-nowrap text-accent-strong bg-[color-mix(in_srgb,var(--accent-soft)_78%,transparent_22%)]"
      >
        {{ algorithmStore.activeEngineLabel }}
      </span>
    </div>

    <!-- Embedding Provider Selector -->
    <div class="grid gap-3">
      <h3 class="m-0 text-[0.92rem] font-semibold text-text">
        {{ t('algorithm.settings.provider.title') }}
      </h3>

      <div class="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
        <button
          v-for="option in providerOptions"
          :key="option.id"
          type="button"
          class="grid gap-1.5 rounded-[0.9rem] border p-4 text-left cursor-pointer transition-colors duration-150"
          :class="
            algorithmStore.settings.provider === option.id
              ? 'border-accent bg-[color-mix(in_srgb,var(--surface-alt)_80%,var(--accent)_20%)]'
              : 'border-border bg-surface hover:bg-surface-alt'
          "
          @click="selectProvider(option.id)"
        >
          <span class="text-[0.88rem] font-bold text-text">{{ option.label }}</span>
          <span class="text-[0.78rem] leading-[1.45] text-muted">{{ option.description }}</span>
        </button>
      </div>
    </div>

    <!-- Local Browser AI Options (ONNX Runtime / WebGPU / WASM) -->
    <div
      v-if="algorithmStore.settings.provider === 'local-browser'"
      class="grid gap-3.5 rounded-[0.9rem] border border-border bg-surface-alt/55 p-4"
    >
      <div class="grid gap-1.5">
        <label class="text-[0.84rem] font-semibold text-text" for="algorithm-local-model">
          {{ t('algorithm.settings.local.modelLabel') }}
        </label>
        <select
          id="algorithm-local-model"
          class="min-h-10 rounded-[0.7rem] border border-border bg-surface px-3 text-[0.88rem] text-text"
          :value="algorithmStore.settings.localModelId"
          @change="onLocalModelChange"
        >
          <option v-for="model in LOCAL_MODEL_OPTIONS" :key="model.id" :value="model.id">
            {{ model.label }} ({{ model.sizeLabel }})
          </option>
        </select>
        <p v-if="selectedLocalModel" class="m-0 text-[0.8rem] text-muted leading-[1.45]">
          {{ selectedLocalModel.description }}
        </p>
        <div
          v-if="recommendedLocalModel"
          class="flex flex-wrap items-center justify-between gap-2 rounded-[0.65rem] bg-surface px-3 py-2 text-[0.78rem] text-muted"
        >
          <span>
            {{
              t('algorithm.settings.local.recommendedForDevice', {
                model: recommendedLocalModel.label,
                resources: deviceResourceSummary || detectedHardwareSummary || 'WASM'
              })
            }}
          </span>
          <button
            v-if="algorithmStore.settings.localModelId !== recommendedLocalModel.id"
            type="button"
            class="border-0 bg-transparent p-0 text-[0.78rem] font-semibold text-accent-strong cursor-pointer hover:underline"
            @click="handleUseRecommendedModel"
          >
            {{ t('algorithm.settings.local.useRecommended') }}
          </button>
        </div>
      </div>

      <div v-if="algorithmStore.settings.localModelId === 'custom-onnx'" class="grid gap-1.5">
        <label class="text-[0.84rem] font-semibold text-text" for="algorithm-custom-local-model">
          {{ t('algorithm.settings.local.customModelLabel') }}
        </label>
        <input
          id="algorithm-custom-local-model"
          v-model="customLocalModelDraft"
          type="text"
          class="min-h-10 rounded-[0.7rem] border border-border bg-surface px-3 text-[0.86rem] text-text"
          placeholder="onnx-community/embeddinggemma-2-ONNX"
          @change="commitCustomLocalModel"
        />
      </div>

      <div
        v-if="algorithmStore.settings.localModelId !== 'browser-fast-visual'"
        class="grid gap-3 sm:grid-cols-2"
      >
        <div class="grid gap-1.5">
          <label class="text-[0.84rem] font-semibold text-text" for="algorithm-execution-provider">
            {{ t('algorithm.settings.local.executionProviderLabel') }}
          </label>
          <select
            id="algorithm-execution-provider"
            class="min-h-10 rounded-[0.7rem] border border-border bg-surface px-3 text-[0.86rem] text-text"
            :value="algorithmStore.settings.localExecutionProvider"
            @change="onExecutionProviderChange"
          >
            <option value="auto">{{ t('algorithm.settings.local.executionProviders.auto') }}</option>
            <option value="webnn-npu">{{ t('algorithm.settings.local.executionProviders.webnnNpu') }}</option>
            <option value="webnn-gpu">{{ t('algorithm.settings.local.executionProviders.webnnGpu') }}</option>
            <option value="webnn-cpu">{{ t('algorithm.settings.local.executionProviders.webnnCpu') }}</option>
            <option value="webgpu">{{ t('algorithm.settings.local.executionProviders.webgpu') }}</option>
            <option value="wasm">{{ t('algorithm.settings.local.executionProviders.wasm') }}</option>
          </select>
        </div>

        <div v-if="showWebNNPowerPreference" class="grid gap-1.5">
          <label class="text-[0.84rem] font-semibold text-text" for="algorithm-webnn-power">
            {{ t('algorithm.settings.local.powerPreferenceLabel') }}
          </label>
          <select
            id="algorithm-webnn-power"
            class="min-h-10 rounded-[0.7rem] border border-border bg-surface px-3 text-[0.86rem] text-text"
            :value="algorithmStore.settings.webnnPowerPreference"
            @change="onWebNNPowerPreferenceChange"
          >
            <option value="default">{{ t('algorithm.settings.local.powerPreferences.default') }}</option>
            <option value="high-performance">{{ t('algorithm.settings.local.powerPreferences.highPerformance') }}</option>
            <option value="low-power">{{ t('algorithm.settings.local.powerPreferences.lowPower') }}</option>
          </select>
        </div>
      </div>

      <p
        v-if="detectedHardwareSummary && algorithmStore.settings.localModelId !== 'browser-fast-visual'"
        class="m-0 text-[0.78rem] text-muted"
      >
        {{ t('algorithm.settings.local.detectedHardware', { backends: detectedHardwareSummary }) }}
      </p>

      <div class="flex flex-wrap items-center gap-3">
        <button
          type="button"
          class="btn-ghost min-h-9 px-3.5 text-[0.83rem]"
          :disabled="preloadingModel || algorithmStore.settings.localModelId === 'browser-fast-visual'"
          @click="handlePreloadModel"
        >
          {{ preloadingModel ? t('algorithm.settings.local.loadingModel') : t('algorithm.settings.local.preloadModel') }}
        </button>

        <span v-if="algorithmStore.modelProgress.status === 'ready'" class="text-[0.8rem] font-medium text-accent-strong">
          {{ t('algorithm.settings.local.modelReady', { device: (algorithmStore.modelProgress.device ?? 'wasm').toUpperCase() }) }}
        </span>
      </div>

      <div v-if="algorithmStore.modelProgress.status === 'loading'" class="grid gap-1">
        <div class="flex justify-between text-[0.76rem] text-muted">
          <span>{{ algorithmStore.modelProgress.file || t('algorithm.bar.loadingModel') }}</span>
          <span class="font-semibold text-text">{{ Math.round(algorithmStore.modelProgress.progress) }}%</span>
        </div>
        <div class="h-1.5 w-full overflow-hidden rounded-full bg-surface">
          <div
            class="h-full rounded-full bg-accent transition-[width] duration-200"
            :style="{ width: `${Math.min(100, Math.max(2, Math.round(algorithmStore.modelProgress.progress)))}%` }"
          />
        </div>
      </div>
    </div>

    <!-- OpenRouter OAuth PKCE Account & Embeddings -->
    <div
      v-else-if="algorithmStore.settings.provider === 'openrouter'"
      class="grid gap-3.5 rounded-[0.9rem] border border-border bg-surface-alt/55 p-4"
    >
      <div class="flex flex-wrap items-center justify-between gap-2">
        <div class="grid gap-0.5">
          <strong class="text-[0.88rem] text-text">{{ t('algorithm.settings.openrouter.title') }}</strong>
          <span v-if="algorithmStore.openRouterStatus.connected && algorithmStore.openRouterStatus.label" class="text-[0.76rem] text-muted">
            {{ t('algorithm.settings.openrouter.keyLabel', { label: algorithmStore.openRouterStatus.label }) }}
          </span>
        </div>
        <span
          class="text-[0.76rem] font-semibold"
          :class="algorithmStore.openRouterStatus.connected ? 'text-accent-strong' : 'text-muted'"
        >
          {{
            algorithmStore.openRouterStatus.connected
              ? t('algorithm.settings.openrouter.connected')
              : t('algorithm.settings.openrouter.disconnected')
          }}
        </span>
      </div>

      <p class="m-0 text-[0.8rem] leading-[1.5] text-muted">
        {{ t('algorithm.settings.openrouter.helper') }}
      </p>

      <div class="flex flex-wrap items-center gap-2.5">
        <button
          v-if="!algorithmStore.openRouterStatus.connected"
          type="button"
          class="btn-primary min-h-9 px-4 text-[0.84rem]"
          :disabled="connectingOpenRouter"
          @click="handleConnectOpenRouter"
        >
          {{
            connectingOpenRouter
              ? t('algorithm.settings.openrouter.connecting')
              : t('algorithm.settings.openrouter.signInButton')
          }}
        </button>
        <template v-else>
          <button
            type="button"
            class="btn-ghost min-h-9 px-3.5 text-[0.83rem]"
            :disabled="connectingOpenRouter"
            @click="handleConnectOpenRouter"
          >
            {{ t('algorithm.settings.openrouter.reconnectButton') }}
          </button>
          <button
            type="button"
            class="btn-ghost min-h-9 px-3.5 text-[0.83rem] text-[#c0392b]"
            :disabled="disconnectingOpenRouter"
            @click="handleDisconnectOpenRouter"
          >
            {{ t('algorithm.settings.openrouter.disconnectButton') }}
          </button>
        </template>
      </div>

      <p
        v-if="openRouterAuthError"
        class="m-0 rounded-[0.65rem] border border-[rgba(214,48,49,0.22)] bg-[rgba(214,48,49,0.08)] px-3 py-2 text-[0.8rem] text-[#c0392b]"
        role="alert"
      >
        {{ openRouterAuthError }}
      </p>

      <div class="grid gap-1.5">
        <label class="text-[0.84rem] font-semibold text-text" for="algorithm-openrouter-model">
          {{ t('algorithm.settings.openrouter.modelLabel') }}
        </label>
        <input
          id="algorithm-openrouter-model"
          v-model="openRouterModelDraft"
          list="algorithm-openrouter-model-presets"
          type="text"
          class="min-h-10 rounded-[0.7rem] border border-border bg-surface px-3 text-[0.86rem] text-text"
          placeholder="google/gemini-embedding-2"
          @change="commitOpenRouterModel"
        />
        <datalist id="algorithm-openrouter-model-presets">
          <option v-for="preset in OPENROUTER_EMBEDDING_MODELS" :key="preset.id" :value="preset.id">
            {{ preset.label }}
          </option>
        </datalist>
      </div>

      <div class="flex flex-wrap items-center gap-3">
        <button
          type="button"
          class="btn-ghost min-h-9 px-3.5 text-[0.83rem]"
          :disabled="testingEndpoint || !algorithmStore.openRouterStatus.connected"
          @click="handleTestEndpoint"
        >
          {{ testingEndpoint ? t('algorithm.settings.remote.testing') : t('algorithm.settings.remote.testButton') }}
        </button>
        <span
          v-if="endpointTestResult"
          class="text-[0.8rem]"
          :class="endpointTestResult.ok ? 'text-accent-strong' : 'text-[#c0392b]'"
        >
          {{ endpointTestResult.message }}
        </span>
      </div>
    </div>

    <!-- Gemini Embedding 2 (Hosted or Self-Hosted Base URL) -->
    <div
      v-else-if="algorithmStore.settings.provider === 'gemini-embedding-2'"
      class="grid gap-3.5 rounded-[0.9rem] border border-border bg-surface-alt/55 p-4"
    >
      <div class="flex flex-wrap items-center justify-between gap-2">
        <strong class="text-[0.88rem] text-text">{{ geminiModelDraft || 'gemini-embedding-2' }}</strong>
        <span
          class="text-[0.76rem] font-semibold"
          :class="geminiBaseUrlDraft.trim() || algorithmStore.geminiConfigured ? 'text-accent-strong' : 'text-muted'"
        >
          {{
            geminiBaseUrlDraft.trim()
              ? t('algorithm.settings.gemini.selfHostedReady')
              : algorithmStore.geminiConfigured
                ? t('algorithm.settings.gemini.configured')
                : t('algorithm.settings.gemini.notConfigured')
          }}
        </span>
      </div>

      <div class="grid gap-3 sm:grid-cols-2">
        <div class="grid gap-1.5">
          <label class="text-[0.84rem] font-semibold text-text" for="algorithm-gemini-model">
            {{ t('algorithm.settings.gemini.modelLabel') }}
          </label>
          <input
            id="algorithm-gemini-model"
            v-model="geminiModelDraft"
            list="algorithm-gemini-model-presets"
            type="text"
            class="min-h-10 rounded-[0.7rem] border border-border bg-surface px-3 text-[0.86rem] text-text"
            placeholder="gemini-embedding-2"
            @change="commitGeminiFields"
          />
          <datalist id="algorithm-gemini-model-presets">
            <option v-for="preset in GEMINI_EMBEDDING_MODELS" :key="preset.id" :value="preset.id">
              {{ preset.label }}
            </option>
          </datalist>
        </div>

        <div class="grid gap-1.5">
          <label class="text-[0.84rem] font-semibold text-text" for="algorithm-gemini-base-url">
            {{ t('algorithm.settings.gemini.baseUrlLabel') }}
          </label>
          <input
            id="algorithm-gemini-base-url"
            v-model="geminiBaseUrlDraft"
            type="url"
            class="min-h-10 rounded-[0.7rem] border border-border bg-surface px-3 text-[0.86rem] text-text"
            placeholder="https://my-embedding-host.local"
            @change="commitGeminiFields"
          />
        </div>
      </div>

      <p class="m-0 text-[0.8rem] leading-[1.5] text-muted">
        {{ t('algorithm.settings.gemini.helper') }}
      </p>

      <div class="flex flex-wrap items-center gap-3">
        <button
          type="button"
          class="btn-ghost min-h-9 px-3.5 text-[0.83rem]"
          :disabled="testingEndpoint || (!geminiBaseUrlDraft.trim() && algorithmStore.geminiConfigured === false)"
          @click="handleTestEndpoint"
        >
          {{ testingEndpoint ? t('algorithm.settings.remote.testing') : t('algorithm.settings.remote.testButton') }}
        </button>
        <span
          v-if="endpointTestResult"
          class="text-[0.8rem]"
          :class="endpointTestResult.ok ? 'text-accent-strong' : 'text-[#c0392b]'"
        >
          {{ endpointTestResult.message }}
        </span>
      </div>
    </div>

    <!-- Custom Remote Embedding Endpoint -->
    <div
      v-else
      class="grid gap-3.5 rounded-[0.9rem] border border-border bg-surface-alt/55 p-4"
    >
      <div class="grid gap-1.5">
        <label class="text-[0.84rem] font-semibold text-text" for="algorithm-remote-url">
          {{ t('algorithm.settings.remote.urlLabel') }}
        </label>
        <input
          id="algorithm-remote-url"
          v-model="remoteEndpointUrlDraft"
          type="url"
          class="min-h-10 rounded-[0.7rem] border border-border bg-surface px-3 text-[0.86rem] text-text"
          placeholder="http://localhost:11434/api/embed"
          @change="commitRemoteFields"
        />
      </div>

      <div class="grid gap-3 sm:grid-cols-2">
        <div class="grid gap-1.5">
          <label class="text-[0.84rem] font-semibold text-text" for="algorithm-remote-model">
            {{ t('algorithm.settings.remote.modelLabel') }}
          </label>
          <input
            id="algorithm-remote-model"
            v-model="remoteModelDraft"
            type="text"
            class="min-h-10 rounded-[0.7rem] border border-border bg-surface px-3 text-[0.86rem] text-text"
            placeholder="gemini-embedding-2"
            @change="commitRemoteFields"
          />
        </div>

        <div class="grid gap-1.5">
          <label class="text-[0.84rem] font-semibold text-text" for="algorithm-remote-format">
            {{ t('algorithm.settings.remote.formatLabel') }}
          </label>
          <select
            id="algorithm-remote-format"
            class="min-h-10 rounded-[0.7rem] border border-border bg-surface px-3 text-[0.86rem] text-text"
            :value="algorithmStore.settings.remoteFormat"
            @change="onRemoteFormatChange"
          >
            <option value="auto">{{ t('algorithm.settings.remote.formats.auto') }}</option>
            <option value="gemini">{{ t('algorithm.settings.remote.formats.gemini') }}</option>
            <option value="ollama">{{ t('algorithm.settings.remote.formats.ollama') }}</option>
            <option value="openai">{{ t('algorithm.settings.remote.formats.openai') }}</option>
            <option value="custom">{{ t('algorithm.settings.remote.formats.custom') }}</option>
          </select>
        </div>
      </div>

      <p class="m-0 text-[0.79rem] leading-[1.45] text-muted">
        {{ t('algorithm.settings.remote.helper') }}
      </p>

      <div class="flex flex-wrap items-center gap-3">
        <button
          type="button"
          class="btn-ghost min-h-9 px-3.5 text-[0.83rem]"
          :disabled="testingEndpoint || !remoteEndpointUrlDraft.trim()"
          @click="handleTestEndpoint"
        >
          {{ testingEndpoint ? t('algorithm.settings.remote.testing') : t('algorithm.settings.remote.testButton') }}
        </button>
        <span
          v-if="endpointTestResult"
          class="text-[0.8rem]"
          :class="endpointTestResult.ok ? 'text-accent-strong' : 'text-[#c0392b]'"
        >
          {{ endpointTestResult.message }}
        </span>
      </div>
    </div>

    <!-- Ranking Signals & Exploration -->
    <div class="grid gap-4 border-t border-border pt-4">
      <div class="flex items-center justify-between gap-3 flex-wrap">
        <h3 class="m-0 text-[0.92rem] font-semibold text-text">
          {{ t('algorithm.settings.tuning.title') }}
        </h3>
        <button
          type="button"
          class="border-0 bg-transparent p-0 text-[0.8rem] font-semibold text-accent-strong cursor-pointer hover:underline"
          @click="algorithmStore.resetWeightsToDefaults()"
        >
          {{ t('algorithm.settings.tuning.resetDefaults') }}
        </button>
      </div>

      <label class="flex items-center gap-2.5 text-[0.86rem] text-text cursor-pointer">
        <input
          type="checkbox"
          class="h-4 w-4 accent-[var(--accent)]"
          :checked="algorithmStore.settings.autoIndex"
          @change="onAutoIndexToggle"
        />
        <span>{{ t('algorithm.settings.tuning.autoIndex') }}</span>
      </label>

      <div class="grid gap-3.5 sm:grid-cols-2">
        <label class="grid gap-1">
          <span class="flex justify-between text-[0.8rem] text-muted">
            <span>{{ t('algorithm.settings.tuning.exploration') }}</span>
            <strong class="text-text tabular-nums">{{ Math.round(algorithmStore.settings.explorationRate * 100) }}%</strong>
          </span>
          <input
            type="range"
            min="0"
            max="0.45"
            step="0.05"
            :value="algorithmStore.settings.explorationRate"
            @input="onExplorationInput"
          />
        </label>

        <label class="grid gap-1">
          <span class="flex justify-between text-[0.8rem] text-muted">
            <span>{{ t('algorithm.settings.tuning.likeWeight') }}</span>
            <strong class="text-text tabular-nums">{{ algorithmStore.settings.weights.like.toFixed(1) }}×</strong>
          </span>
          <input
            type="range"
            min="0"
            max="6"
            step="0.5"
            :value="algorithmStore.settings.weights.like"
            @input="onWeightInput('like', $event)"
          />
        </label>

        <label class="grid gap-1">
          <span class="flex justify-between text-[0.8rem] text-muted">
            <span>{{ t('algorithm.settings.tuning.saveWeight') }}</span>
            <strong class="text-text tabular-nums">{{ algorithmStore.settings.weights.save.toFixed(1) }}×</strong>
          </span>
          <input
            type="range"
            min="0"
            max="6"
            step="0.5"
            :value="algorithmStore.settings.weights.save"
            @input="onWeightInput('save', $event)"
          />
        </label>

        <label class="grid gap-1">
          <span class="flex justify-between text-[0.8rem] text-muted">
            <span>{{ t('algorithm.settings.tuning.dwellWeight') }}</span>
            <strong class="text-text tabular-nums">{{ algorithmStore.settings.weights.dwell.toFixed(1) }}×</strong>
          </span>
          <input
            type="range"
            min="0"
            max="6"
            step="0.5"
            :value="algorithmStore.settings.weights.dwell"
            @input="onWeightInput('dwell', $event)"
          />
        </label>

        <label class="grid gap-1">
          <span class="flex justify-between text-[0.8rem] text-muted">
            <span>{{ t('algorithm.settings.tuning.videoWeight') }}</span>
            <strong class="text-text tabular-nums">{{ algorithmStore.settings.weights.videoWatch.toFixed(1) }}×</strong>
          </span>
          <input
            type="range"
            min="0"
            max="6"
            step="0.5"
            :value="algorithmStore.settings.weights.videoWatch"
            @input="onWeightInput('videoWatch', $event)"
          />
        </label>
      </div>
    </div>

    <!-- Index & Taste Profile Management -->
    <div class="grid gap-3.5 border-t border-border pt-4">
      <div class="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
        <div class="rounded-[0.75rem] bg-surface-alt px-3.5 py-2.5">
          <div class="text-[0.72rem] uppercase tracking-[0.04em] text-muted">{{ t('algorithm.settings.stats.embedded') }}</div>
          <div class="text-[1.05rem] font-bold text-text tabular-nums">{{ algorithmStore.embeddedCount }}</div>
        </div>
        <div class="rounded-[0.75rem] bg-surface-alt px-3.5 py-2.5">
          <div class="text-[0.72rem] uppercase tracking-[0.04em] text-muted">{{ t('algorithm.settings.stats.likes') }}</div>
          <div class="text-[1.05rem] font-bold text-text tabular-nums">{{ signalCounts.likes }}</div>
        </div>
        <div class="rounded-[0.75rem] bg-surface-alt px-3.5 py-2.5">
          <div class="text-[0.72rem] uppercase tracking-[0.04em] text-muted">{{ t('algorithm.settings.stats.saves') }}</div>
          <div class="text-[1.05rem] font-bold text-text tabular-nums">{{ signalCounts.saves }}</div>
        </div>
        <div class="rounded-[0.75rem] bg-surface-alt px-3.5 py-2.5">
          <div class="text-[0.72rem] uppercase tracking-[0.04em] text-muted">{{ t('algorithm.settings.stats.dwelled') }}</div>
          <div class="text-[1.05rem] font-bold text-text tabular-nums">{{ signalCounts.dwelled }}</div>
        </div>
      </div>

      <div v-if="algorithmStore.indexing && algorithmStore.indexingTotal > 0" class="grid gap-1">
        <div class="flex justify-between text-[0.78rem] text-muted">
          <span>{{ t('algorithm.bar.indexingProgress', { done: algorithmStore.indexingProcessed, total: algorithmStore.indexingTotal }) }}</span>
          <span class="font-semibold text-text tabular-nums">
            {{ Math.min(100, Math.round((algorithmStore.indexingProcessed / algorithmStore.indexingTotal) * 100)) }}%
          </span>
        </div>
        <div class="h-1.5 w-full overflow-hidden rounded-full bg-surface-alt">
          <div
            class="h-full rounded-full bg-accent transition-[width] duration-200"
            :style="{ width: `${Math.min(100, Math.round((algorithmStore.indexingProcessed / algorithmStore.indexingTotal) * 100))}%` }"
          />
        </div>
      </div>

      <div class="flex flex-wrap items-center gap-2.5">
        <button
          v-if="algorithmStore.indexing"
          type="button"
          class="btn-ghost min-h-9 px-4 text-[0.84rem]"
          @click="algorithmStore.pauseIndexing()"
        >
          {{ t('algorithm.bar.pause') }}
        </button>
        <button
          v-else
          type="button"
          class="btn-primary min-h-9 px-4 text-[0.84rem]"
          @click="algorithmStore.indexFullLibrary()"
        >
          {{ t('algorithm.settings.actions.embedLibrary') }}
        </button>

        <button
          type="button"
          class="btn-ghost min-h-9 px-3.5 text-[0.83rem]"
          :disabled="algorithmStore.embeddedCount === 0"
          @click="handleClearCache"
        >
          {{ t('algorithm.settings.actions.clearEmbeddings') }}
        </button>

        <button
          type="button"
          class="btn-ghost min-h-9 px-3.5 text-[0.83rem] text-[#c0392b]"
          :disabled="signalCounts.totalSignals === 0"
          @click="handleResetTaste"
        >
          {{ t('algorithm.settings.actions.resetTaste') }}
        </button>
      </div>

      <p v-if="actionMessage" class="m-0 text-[0.82rem] text-accent-strong" role="status">
        {{ actionMessage }}
      </p>
      <p
        v-if="algorithmStore.lastError"
        class="m-0 rounded-[0.7rem] border border-[rgba(214,48,49,0.22)] bg-[rgba(214,48,49,0.08)] px-3.5 py-2.5 text-[0.82rem] text-[#c0392b]"
        role="alert"
      >
        {{ algorithmStore.lastError }}
      </p>
    </div>
  </section>
</template>

<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, watch } from 'vue';
import { useI18n } from 'vue-i18n';

import { formatDeviceResourceSummary } from '../ai/device-resources';
import {
  GEMINI_EMBEDDING_MODELS,
  LOCAL_MODEL_OPTIONS,
  OPENROUTER_EMBEDDING_MODELS,
  type BrowserExecutionProvider,
  type EmbeddingProviderKind,
  type LocalEmbeddingModelId,
  type RemoteEndpointFormat,
  type SignalWeights,
  type WebNNPowerPreference
} from '../ai/types';
import { useAlgorithmStore } from '../stores/algorithm';

const { t } = useI18n();
const algorithmStore = useAlgorithmStore();

const customLocalModelDraft = ref(algorithmStore.settings.customLocalModelId);
const openRouterModelDraft = ref(algorithmStore.settings.openRouterModel);
const geminiModelDraft = ref(algorithmStore.settings.geminiModel);
const geminiBaseUrlDraft = ref(algorithmStore.settings.geminiBaseUrl);
const remoteEndpointUrlDraft = ref(algorithmStore.settings.remoteEndpointUrl);
const remoteModelDraft = ref(algorithmStore.settings.remoteModel);
const preloadingModel = ref(false);
const testingEndpoint = ref(false);
const connectingOpenRouter = ref(false);
const disconnectingOpenRouter = ref(false);
const openRouterAuthError = ref<string | null>(null);
const endpointTestResult = ref<{ ok: boolean; message: string } | null>(null);
const actionMessage = ref<string | null>(null);

let openRouterPopup: Window | null = null;
let openRouterPollTimer: number | null = null;

function stopOpenRouterPolling() {
  if (openRouterPollTimer !== null) {
    window.clearInterval(openRouterPollTimer);
    openRouterPollTimer = null;
  }
}

watch(
  () => algorithmStore.settings.customLocalModelId,
  (val) => {
    customLocalModelDraft.value = val;
  }
);

watch(
  () => algorithmStore.settings.openRouterModel,
  (val) => {
    openRouterModelDraft.value = val;
  }
);

watch(
  () => algorithmStore.settings.geminiModel,
  (val) => {
    geminiModelDraft.value = val;
  }
);

watch(
  () => algorithmStore.settings.geminiBaseUrl,
  (val) => {
    geminiBaseUrlDraft.value = val;
  }
);

watch(
  () => algorithmStore.settings.remoteEndpointUrl,
  (val) => {
    remoteEndpointUrlDraft.value = val;
  }
);

watch(
  () => algorithmStore.settings.remoteModel,
  (val) => {
    remoteModelDraft.value = val;
  }
);

const providerOptions = computed<Array<{ id: EmbeddingProviderKind; label: string; description: string }>>(() => [
  {
    id: 'local-browser',
    label: t('algorithm.settings.provider.options.local.label'),
    description: t('algorithm.settings.provider.options.local.description')
  },
  {
    id: 'openrouter',
    label: t('algorithm.settings.provider.options.openrouter.label'),
    description: t('algorithm.settings.provider.options.openrouter.description')
  },
  {
    id: 'gemini-embedding-2',
    label: t('algorithm.settings.provider.options.gemini.label'),
    description: t('algorithm.settings.provider.options.gemini.description')
  },
  {
    id: 'custom-remote',
    label: t('algorithm.settings.provider.options.remote.label'),
    description: t('algorithm.settings.provider.options.remote.description')
  }
]);

const selectedLocalModel = computed(() =>
  LOCAL_MODEL_OPTIONS.find((option) => option.id === algorithmStore.settings.localModelId)
);

const recommendedLocalModel = computed(() =>
  LOCAL_MODEL_OPTIONS.find((option) => option.id === algorithmStore.deviceRecommendation.modelId)
);

const deviceResourceSummary = computed(() =>
  formatDeviceResourceSummary(algorithmStore.deviceRecommendation.snapshot)
);

const showWebNNPowerPreference = computed(() => {
  const ep = algorithmStore.settings.localExecutionProvider;
  return ep === 'auto' || ep.startsWith('webnn');
});

const detectedHardwareSummary = computed(() => {
  const caps = algorithmStore.browserCapabilities;
  if (!caps) {
    return '';
  }
  const available: string[] = [];
  if (caps.webnnNpu) available.push('WebNN NPU');
  if (caps.webnnGpu) available.push('WebNN GPU');
  if (caps.webnnCpu) available.push('WebNN CPU');
  if (caps.webgpu) available.push('WebGPU');
  if (caps.wasm) available.push('WASM');
  return available.join(' · ');
});

const signalCounts = computed(() => algorithmStore.tasteProfile.signalCounts);

function selectProvider(provider: EmbeddingProviderKind) {
  endpointTestResult.value = null;
  actionMessage.value = null;
  void algorithmStore.updateSettings({ provider });
}

function onLocalModelChange(event: Event) {
  const value = (event.target as HTMLSelectElement).value as LocalEmbeddingModelId;
  actionMessage.value = null;
  void algorithmStore.updateSettings({ localModelId: value, localModelUserSelected: true });
}

function handleUseRecommendedModel() {
  actionMessage.value = null;
  void algorithmStore.applyRecommendedLocalModel();
}

function onExecutionProviderChange(event: Event) {
  const value = (event.target as HTMLSelectElement).value as BrowserExecutionProvider;
  actionMessage.value = null;
  void algorithmStore.updateSettings({ localExecutionProvider: value });
}

function onWebNNPowerPreferenceChange(event: Event) {
  const value = (event.target as HTMLSelectElement).value as WebNNPowerPreference;
  actionMessage.value = null;
  void algorithmStore.updateSettings({ webnnPowerPreference: value });
}

function commitCustomLocalModel() {
  actionMessage.value = null;
  void algorithmStore.updateSettings({
    customLocalModelId: customLocalModelDraft.value.trim() || 'onnx-community/embeddinggemma-2-ONNX'
  });
}

function commitOpenRouterModel() {
  endpointTestResult.value = null;
  void algorithmStore.updateSettings({
    openRouterModel: openRouterModelDraft.value.trim() || 'google/gemini-embedding-2'
  });
}

function commitGeminiFields() {
  endpointTestResult.value = null;
  void algorithmStore.updateSettings({
    geminiModel: geminiModelDraft.value.trim() || 'gemini-embedding-2',
    geminiBaseUrl: geminiBaseUrlDraft.value.trim()
  });
}

function onRemoteFormatChange(event: Event) {
  const value = (event.target as HTMLSelectElement).value as RemoteEndpointFormat;
  void algorithmStore.updateSettings({ remoteFormat: value });
}

function commitRemoteFields() {
  endpointTestResult.value = null;
  void algorithmStore.updateSettings({
    remoteEndpointUrl: remoteEndpointUrlDraft.value.trim(),
    remoteModel: remoteModelDraft.value.trim() || 'gemini-embedding-2'
  });
}

function onAutoIndexToggle(event: Event) {
  const checked = (event.target as HTMLInputElement).checked;
  void algorithmStore.updateSettings({ autoIndex: checked });
}

function onExplorationInput(event: Event) {
  const value = Number((event.target as HTMLInputElement).value);
  void algorithmStore.updateSettings({ explorationRate: value });
}

function onWeightInput(key: keyof SignalWeights, event: Event) {
  const value = Number((event.target as HTMLInputElement).value);
  void algorithmStore.updateSettings({
    weights: {
      ...algorithmStore.settings.weights,
      [key]: value
    }
  });
}

async function handleConnectOpenRouter() {
  openRouterAuthError.value = null;
  endpointTestResult.value = null;
  actionMessage.value = null;
  connectingOpenRouter.value = true;
  try {
    const response = await fetch('/api/openrouter/auth/url', { credentials: 'include' });
    if (!response.ok) {
      throw new Error(t('algorithm.settings.openrouter.authUrlFailed'));
    }
    const { url } = (await response.json()) as { url?: string };
    if (!url) {
      throw new Error(t('algorithm.settings.openrouter.authUrlFailed'));
    }

    // Open OpenRouter's authorization URL directly in the popup (never a container route).
    const popup = window.open(url, 'openrouter_oauth_popup', 'width=600,height=720');
    if (!popup) {
      connectingOpenRouter.value = false;
      openRouterAuthError.value = t('algorithm.settings.openrouter.popupBlocked');
      return;
    }

    openRouterPopup = popup;
    stopOpenRouterPolling();
    openRouterPollTimer = window.setInterval(() => {
      if (!popup.closed) {
        return;
      }
      stopOpenRouterPolling();
      openRouterPopup = null;
      connectingOpenRouter.value = false;
      void algorithmStore.refreshOpenRouterStatus();
    }, 500);
  } catch (error) {
    connectingOpenRouter.value = false;
    openRouterAuthError.value =
      error instanceof Error ? error.message : t('algorithm.settings.openrouter.authFailed');
  }
}

async function handleDisconnectOpenRouter() {
  disconnectingOpenRouter.value = true;
  openRouterAuthError.value = null;
  endpointTestResult.value = null;
  try {
    await algorithmStore.disconnectOpenRouter();
    actionMessage.value = t('algorithm.settings.openrouter.disconnectedDone');
  } catch (error) {
    openRouterAuthError.value =
      error instanceof Error ? error.message : t('algorithm.settings.openrouter.disconnectFailed');
  } finally {
    disconnectingOpenRouter.value = false;
  }
}

function handleOpenRouterOAuthMessage(event: MessageEvent) {
  if (event.origin !== window.location.origin) {
    return;
  }
  if (!openRouterPopup || event.source !== openRouterPopup) {
    return;
  }
  const data = event.data as { type?: string; provider?: string; error?: string } | null;
  if (!data || data.provider !== 'openrouter') {
    return;
  }

  if (data.type === 'OAUTH_AUTH_SUCCESS') {
    stopOpenRouterPolling();
    openRouterPopup = null;
    connectingOpenRouter.value = false;
    openRouterAuthError.value = null;
    actionMessage.value = t('algorithm.settings.openrouter.connectedDone');
    void algorithmStore.refreshOpenRouterStatus();
  } else if (data.type === 'OAUTH_AUTH_ERROR') {
    stopOpenRouterPolling();
    openRouterPopup = null;
    connectingOpenRouter.value = false;
    openRouterAuthError.value = data.error || t('algorithm.settings.openrouter.authFailed');
  }
}

async function handlePreloadModel() {
  if (algorithmStore.settings.localModelId === 'custom-onnx') {
    commitCustomLocalModel();
  }
  preloadingModel.value = true;
  actionMessage.value = null;
  try {
    await algorithmStore.preloadCurrentModel();
    actionMessage.value = t('algorithm.settings.local.preloadDone');
  } catch {
    // Error is surfaced through algorithmStore.lastError.
  } finally {
    preloadingModel.value = false;
  }
}

async function handleTestEndpoint() {
  if (algorithmStore.settings.provider === 'openrouter') {
    commitOpenRouterModel();
  } else if (algorithmStore.settings.provider === 'gemini-embedding-2') {
    commitGeminiFields();
  } else {
    commitRemoteFields();
  }
  testingEndpoint.value = true;
  endpointTestResult.value = null;
  try {
    const result = await algorithmStore.testEndpoint();
    endpointTestResult.value = { ok: true, message: result.message };
  } catch (error) {
    endpointTestResult.value = {
      ok: false,
      message: error instanceof Error ? error.message : t('algorithm.settings.remote.testFailed')
    };
  } finally {
    testingEndpoint.value = false;
  }
}

async function handleClearCache() {
  await algorithmStore.clearEmbeddingCache();
  actionMessage.value = t('algorithm.settings.actions.clearEmbeddingsDone');
}

async function handleResetTaste() {
  await algorithmStore.resetTasteProfile();
  actionMessage.value = t('algorithm.settings.actions.resetTasteDone');
}

onMounted(() => {
  window.addEventListener('message', handleOpenRouterOAuthMessage);
  void algorithmStore.initialize();
});

onUnmounted(() => {
  window.removeEventListener('message', handleOpenRouterOAuthMessage);
  stopOpenRouterPolling();
});
</script>
