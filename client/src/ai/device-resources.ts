import type {
  BrowserExecutionCapabilities,
  BrowserExecutionProvider,
  LocalEmbeddingModelId
} from './types';

export type DeviceResourceTier = 'low' | 'medium' | 'balanced' | 'high';

export interface DeviceResourceSnapshot {
  isMobile: boolean;
  deviceMemoryGb: number | null;
  cpuCores: number | null;
  availableStorageMb: number | null;
  saveData: boolean;
  effectiveNetworkType: string | null;
  hasWebGPU: boolean;
  hasWebNN: boolean;
}

export interface DeviceModelRecommendation {
  tier: DeviceResourceTier;
  modelId: LocalEmbeddingModelId;
  executionProvider: BrowserExecutionProvider;
  snapshot: DeviceResourceSnapshot;
}

interface NavigatorWithResources extends Navigator {
  deviceMemory?: number;
  connection?: {
    saveData?: boolean;
    effectiveType?: string;
  };
  gpu?: {
    requestAdapter?: () => Promise<unknown>;
  };
  ml?: {
    createContext?: (options?: Record<string, unknown>) => Promise<unknown>;
  };
}

export function readSyncDeviceResourceSnapshot(): DeviceResourceSnapshot {
  if (typeof navigator === 'undefined') {
    return {
      isMobile: false,
      deviceMemoryGb: null,
      cpuCores: null,
      availableStorageMb: null,
      saveData: false,
      effectiveNetworkType: null,
      hasWebGPU: false,
      hasWebNN: false
    };
  }

  const nav = navigator as NavigatorWithResources;
  const ua = nav.userAgent ?? '';
  const isMobile = /Android|iPhone|iPad|iPod|Mobile/i.test(ua);
  const deviceMemoryGb =
    typeof nav.deviceMemory === 'number' && Number.isFinite(nav.deviceMemory) && nav.deviceMemory > 0
      ? nav.deviceMemory
      : null;
  const cpuCores =
    typeof nav.hardwareConcurrency === 'number' && Number.isFinite(nav.hardwareConcurrency) && nav.hardwareConcurrency > 0
      ? nav.hardwareConcurrency
      : null;
  const saveData = Boolean(nav.connection?.saveData);
  const effectiveNetworkType =
    typeof nav.connection?.effectiveType === 'string' ? nav.connection.effectiveType.toLowerCase() : null;
  const hasWebGPU = Boolean(nav.gpu);
  const hasWebNN = Boolean(nav.ml);

  return {
    isMobile,
    deviceMemoryGb,
    cpuCores,
    availableStorageMb: null,
    saveData,
    effectiveNetworkType,
    hasWebGPU,
    hasWebNN
  };
}

export function recommendDefaultFromResources(snapshot: DeviceResourceSnapshot): DeviceModelRecommendation {
  const {
    isMobile,
    deviceMemoryGb,
    cpuCores,
    availableStorageMb,
    saveData,
    effectiveNetworkType,
    hasWebGPU,
    hasWebNN
  } = snapshot;

  const hasHardwareAccel = hasWebGPU || hasWebNN;
  const isSlowNetwork = effectiveNetworkType === 'slow-2g' || effectiveNetworkType === '2g';
  const isModerateNetwork = effectiveNetworkType === '3g';

  // Tier 1 (Low): Save-Data, 2G, <= 2 GB RAM, <= 2 cores, or < 250 MB free browser storage.
  // Avoid downloading ONNX weights altogether and use the 0 MB instant visual + metadata descriptor.
  if (
    saveData ||
    isSlowNetwork ||
    (deviceMemoryGb !== null && deviceMemoryGb <= 2) ||
    (cpuCores !== null && cpuCores <= 2) ||
    (availableStorageMb !== null && availableStorageMb < 250)
  ) {
    return {
      tier: 'low',
      modelId: 'browser-fast-visual',
      executionProvider: 'wasm',
      snapshot
    };
  }

  // Tier 2 (Medium): Standard mobile devices, 3G connections, <= 4 GB RAM, or < 1 GB storage.
  // Use compact DINOv2 Small (~25 MB) which fits comfortably in tight mobile/tab memory caps.
  if (isModerateNetwork || (availableStorageMb !== null && availableStorageMb < 1024)) {
    return {
      tier: 'medium',
      modelId: 'Xenova/dinov2-small',
      executionProvider: 'auto',
      snapshot
    };
  }

  if (isMobile) {
    // Flagship mobile devices (e.g., 8+ GB RAM, >= 6 cores, WebGPU/WebNN, >= 1 GB free storage)
    // can comfortably run Google SigLIP Base (~95 MB) while staying well under mobile per-tab OOM limits.
    const isFlagshipMobile =
      deviceMemoryGb !== null &&
      deviceMemoryGb >= 8 &&
      (cpuCores === null || cpuCores >= 6) &&
      hasHardwareAccel;

    if (isFlagshipMobile) {
      return {
        tier: 'balanced',
        modelId: 'Xenova/siglip-base-patch16-224',
        executionProvider: 'auto',
        snapshot
      };
    }

    return {
      tier: 'medium',
      modelId: 'Xenova/dinov2-small',
      executionProvider: 'auto',
      snapshot
    };
  }

  // Non-mobile (Desktop / Laptop) tiers:
  if (deviceMemoryGb !== null && deviceMemoryGb <= 4) {
    return {
      tier: 'medium',
      modelId: 'Xenova/dinov2-small',
      executionProvider: 'auto',
      snapshot
    };
  }

  // High-resource desktop: >= 8 GB RAM (or unreported on desktop Safari/Firefox with accel),
  // >= 6 cores, hardware acceleration (WebGPU or WebNN), and >= 1.5 GB storage.
  const hasHighDesktopRam = deviceMemoryGb === null || deviceMemoryGb >= 8;
  const hasHighDesktopCores = cpuCores === null || cpuCores >= 6;
  const hasHighDesktopStorage = availableStorageMb === null || availableStorageMb >= 1536;

  if (hasHighDesktopRam && hasHighDesktopCores && hasHardwareAccel && hasHighDesktopStorage) {
    return {
      tier: 'high',
      modelId: 'onnx-community/embeddinggemma-2-ONNX',
      executionProvider: 'auto',
      snapshot
    };
  }

  // Balanced desktop (e.g., CPU-only / 4-core laptop / 1-1.5 GB storage): SigLIP Base (~95 MB).
  return {
    tier: 'balanced',
    modelId: 'Xenova/siglip-base-patch16-224',
    executionProvider: 'auto',
    snapshot
  };
}

export async function probeDeviceResources(
  capabilities?: BrowserExecutionCapabilities | null
): Promise<DeviceModelRecommendation> {
  const base = readSyncDeviceResourceSnapshot();
  let availableStorageMb: number | null = null;

  try {
    if (typeof navigator !== 'undefined' && navigator.storage?.estimate) {
      const estimate = await navigator.storage.estimate();
      if (typeof estimate.quota === 'number' && typeof estimate.usage === 'number') {
        availableStorageMb = Math.max(0, Math.round((estimate.quota - estimate.usage) / (1024 * 1024)));
      }
    }
  } catch {
    availableStorageMb = null;
  }

  const snapshot: DeviceResourceSnapshot = {
    ...base,
    availableStorageMb,
    hasWebGPU: capabilities ? capabilities.webgpu : base.hasWebGPU,
    hasWebNN: capabilities ? capabilities.webnn : base.hasWebNN
  };

  return recommendDefaultFromResources(snapshot);
}

export function formatDeviceResourceSummary(snapshot: DeviceResourceSnapshot): string {
  const parts: string[] = [];
  if (snapshot.deviceMemoryGb !== null) {
    parts.push(`${snapshot.deviceMemoryGb} GB RAM`);
  }
  if (snapshot.cpuCores !== null) {
    parts.push(`${snapshot.cpuCores} cores`);
  }
  if (snapshot.hasWebNN) {
    parts.push('WebNN');
  }
  if (snapshot.hasWebGPU) {
    parts.push('WebGPU');
  }
  if (snapshot.availableStorageMb !== null) {
    parts.push(
      snapshot.availableStorageMb >= 1024
        ? `${(snapshot.availableStorageMb / 1024).toFixed(1)} GB free`
        : `${snapshot.availableStorageMb} MB free`
    );
  }
  if (snapshot.saveData) {
    parts.push('Data Saver');
  }
  return parts.join(' · ');
}
