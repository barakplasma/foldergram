import { describe, expect, it } from 'vitest';

import {
  formatDeviceResourceSummary,
  recommendDefaultFromResources,
  type DeviceResourceSnapshot
} from './device-resources';

function makeSnapshot(overrides: Partial<DeviceResourceSnapshot> = {}): DeviceResourceSnapshot {
  return {
    isMobile: false,
    deviceMemoryGb: 8,
    cpuCores: 8,
    availableStorageMb: 8192,
    saveData: false,
    effectiveNetworkType: '4g',
    hasWebGPU: true,
    hasWebNN: false,
    ...overrides
  };
}

describe('device resource default recommendation', () => {
  it('selects zero-download instant visual model on Save-Data, 2G, low RAM, or low storage', () => {
    expect(recommendDefaultFromResources(makeSnapshot({ saveData: true })).modelId).toBe('browser-fast-visual');
    expect(recommendDefaultFromResources(makeSnapshot({ effectiveNetworkType: '2g' })).modelId).toBe('browser-fast-visual');
    expect(recommendDefaultFromResources(makeSnapshot({ deviceMemoryGb: 2 })).modelId).toBe('browser-fast-visual');
    expect(recommendDefaultFromResources(makeSnapshot({ cpuCores: 2 })).modelId).toBe('browser-fast-visual');
    expect(recommendDefaultFromResources(makeSnapshot({ availableStorageMb: 120 })).modelId).toBe('browser-fast-visual');
  });

  it('selects DINOv2 Small (~25 MB) on mid-range phones or 4 GB laptops', () => {
    const midRangePhone = recommendDefaultFromResources(
      makeSnapshot({ isMobile: true, deviceMemoryGb: 4, cpuCores: 8, hasWebGPU: true })
    );
    expect(midRangePhone.tier).toBe('medium');
    expect(midRangePhone.modelId).toBe('Xenova/dinov2-small');

    const fourGbLaptop = recommendDefaultFromResources(
      makeSnapshot({ isMobile: false, deviceMemoryGb: 4, cpuCores: 4, hasWebGPU: true })
    );
    expect(fourGbLaptop.tier).toBe('medium');
    expect(fourGbLaptop.modelId).toBe('Xenova/dinov2-small');
  });

  it('selects Google SigLIP Base (~95 MB) on flagship 8+ GB phones with GPU/WebNN or CPU-only desktops', () => {
    const flagshipPhone = recommendDefaultFromResources(
      makeSnapshot({ isMobile: true, deviceMemoryGb: 8, cpuCores: 8, hasWebGPU: true, availableStorageMb: 4096 })
    );
    expect(flagshipPhone.tier).toBe('balanced');
    expect(flagshipPhone.modelId).toBe('Xenova/siglip-base-patch16-224');

    const cpuOnlyDesktop = recommendDefaultFromResources(
      makeSnapshot({ isMobile: false, deviceMemoryGb: 8, cpuCores: 8, hasWebGPU: false, hasWebNN: false })
    );
    expect(cpuOnlyDesktop.tier).toBe('balanced');
    expect(cpuOnlyDesktop.modelId).toBe('Xenova/siglip-base-patch16-224');
  });

  it('selects EmbeddingGemma 2 ONNX (~270 MB multimodal) on high-resource desktops with WebGPU or WebNN', () => {
    const highDesktopWebGpu = recommendDefaultFromResources(
      makeSnapshot({ isMobile: false, deviceMemoryGb: 8, cpuCores: 8, hasWebGPU: true, availableStorageMb: 4096 })
    );
    expect(highDesktopWebGpu.tier).toBe('high');
    expect(highDesktopWebGpu.modelId).toBe('onnx-community/embeddinggemma-2-ONNX');

    const highDesktopWebNn = recommendDefaultFromResources(
      makeSnapshot({ isMobile: false, deviceMemoryGb: 8, cpuCores: 8, hasWebGPU: false, hasWebNN: true, availableStorageMb: 2048 })
    );
    expect(highDesktopWebNn.tier).toBe('high');
    expect(highDesktopWebNn.modelId).toBe('onnx-community/embeddinggemma-2-ONNX');
  });

  it('formats a readable hardware resource summary', () => {
    const summary = formatDeviceResourceSummary(
      makeSnapshot({ deviceMemoryGb: 8, cpuCores: 8, hasWebGPU: true, hasWebNN: true, availableStorageMb: 2048 })
    );
    expect(summary).toContain('8 GB RAM');
    expect(summary).toContain('8 cores');
    expect(summary).toContain('WebNN');
    expect(summary).toContain('WebGPU');
    expect(summary).toContain('2.0 GB free');
  });
});
