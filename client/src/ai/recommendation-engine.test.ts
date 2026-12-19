import { describe, expect, it } from 'vitest';

import type { FeedItem } from '../types/api';
import {
  buildTasteProfile,
  computeEngagementScore,
  cosineSimilarity,
  rankCandidates
} from './recommendation-engine';
import type { PostEngagement } from './types';
import { l2Normalize } from './visual-descriptor';

function makeItem(id: number, folderId: number, mediaType: 'image' | 'video' = 'image'): FeedItem {
  return {
    id,
    folderId,
    folderSlug: `album-${folderId}`,
    folderName: `Album ${folderId}`,
    folderPath: `Album ${folderId}`,
    folderBreadcrumb: null,
    filename: `photo-${id}.jpg`,
    width: 1200,
    height: 900,
    mediaType,
    durationMs: mediaType === 'video' ? 10_000 : null,
    thumbnailUrl: `/thumbnails/${id}.webp`,
    previewUrl: `/previews/${id}.webp`,
    sortTimestamp: 1_750_000_000_000 - id * 10_000,
    takenAt: 1_750_000_000_000 - id * 10_000
  };
}

function makeEngagement(overrides: Partial<PostEngagement> & { postId: number; folderId: number }): PostEngagement {
  return {
    mediaType: 'image',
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
    lastInteractedAt: Date.now(),
    lastViewedAt: Date.now(),
    ...overrides
  };
}

describe('recommendation engine', () => {
  it('scores saves higher than likes, dwell positively, and repeated quick-skips negatively', () => {
    const now = Date.now();
    const saveScore = computeEngagementScore(makeEngagement({ postId: 1, folderId: 1, saved: true, lastInteractedAt: now }), undefined, now);
    const likeScore = computeEngagementScore(makeEngagement({ postId: 2, folderId: 1, liked: true, lastInteractedAt: now }), undefined, now);
    const dwellScore = computeEngagementScore(
      makeEngagement({ postId: 3, folderId: 1, totalDwellMs: 8500, viewCount: 1, lastInteractedAt: now }),
      undefined,
      now
    );
    const skipScore = computeEngagementScore(
      makeEngagement({ postId: 4, folderId: 1, totalDwellMs: 700, viewCount: 2, quickSkipCount: 2, lastViewedAt: now }),
      undefined,
      now
    );

    expect(saveScore).toBeGreaterThan(likeScore);
    expect(dwellScore).toBeGreaterThan(0);
    expect(skipScore).toBeLessThan(0);
  });

  it('ranks visually similar unseen posts above unrelated posts based on likes, saves, and dwell embeddings', () => {
    const now = Date.now();
    const wildlifeVec = l2Normalize([1, 0, 0, 0]);
    const wildlifeClose = l2Normalize([0.96, 0.25, 0, 0]);
    const foodVec = l2Normalize([0, 1, 0, 0]);
    const techVec = l2Normalize([0, 0, 1, 0]);

    const likedWildlife = makeItem(1, 1);
    const unseenWildlife = makeItem(2, 2);
    const unseenFood = makeItem(3, 3);
    const unseenTech = makeItem(4, 4);

    const embeddings = new Map<number, Float32Array>([
      [1, wildlifeVec],
      [2, wildlifeClose],
      [3, foodVec],
      [4, techVec]
    ]);

    const engagements = new Map<number, PostEngagement>([
      [1, makeEngagement({ postId: 1, folderId: 1, liked: true, saved: true, totalDwellMs: 9000, viewCount: 1, lastInteractedAt: now })]
    ]);

    const profile = buildTasteProfile(engagements, embeddings, undefined, now);
    expect(profile.centroid).not.toBeNull();
    expect(cosineSimilarity(profile.centroid!, wildlifeVec)).toBeCloseTo(1, 4);

    const ranked = rankCandidates([unseenFood, unseenTech, unseenWildlife, likedWildlife], profile, embeddings, engagements, {
      explorationRate: 0,
      seed: 42,
      now
    });

    expect(ranked[0].item.id).toBe(unseenWildlife.id);
  });

  it('diversifies consecutive items from the same folder', () => {
    const now = Date.now();
    const vecA = l2Normalize([1, 0.1, 0, 0]);
    const vecB = l2Normalize([0.95, 0.3, 0, 0]);
    const vecC = l2Normalize([0.92, 0.38, 0, 0]);

    const items = [makeItem(10, 1), makeItem(11, 1), makeItem(12, 2)];
    const embeddings = new Map<number, Float32Array>([
      [10, vecA],
      [11, vecB],
      [12, vecC]
    ]);
    const engagements = new Map<number, PostEngagement>([
      [99, makeEngagement({ postId: 99, folderId: 9, liked: true, lastInteractedAt: now })]
    ]);
    embeddings.set(99, vecA);

    const profile = buildTasteProfile(engagements, embeddings, undefined, now);
    const ranked = rankCandidates(items, profile, embeddings, engagements, {
      explorationRate: 0,
      seed: 1,
      now
    });

    // Folder 1 item 10 ranks first, then folder 2 item 12 should separate folder 1 item 11.
    expect(ranked[0].item.folderId).toBe(1);
    expect(ranked[1].item.folderId).toBe(2);
    expect(ranked[2].item.folderId).toBe(1);
  });

  it('routes onnx-community/embeddinggemma-2-ONNX to the native multimodal runner with auto WebNN/WebGPU/WASM EP', async () => {
    const { resolveLocalModelTask } = await import('./embedding-client');
    const { DEFAULT_ALGORITHM_SETTINGS } = await import('./types');

    expect(DEFAULT_ALGORITHM_SETTINGS.localModelId).toBe('onnx-community/embeddinggemma-2-ONNX');
    expect(DEFAULT_ALGORITHM_SETTINGS.localExecutionProvider).toBe('auto');
    expect(DEFAULT_ALGORITHM_SETTINGS.webnnPowerPreference).toBe('default');
    expect(resolveLocalModelTask('onnx-community/embeddinggemma-2-ONNX')).toBe('multimodal-embedding-gemma2');
    expect(resolveLocalModelTask('Xenova/siglip-base-patch16-224')).toBe('image-feature-extraction');
    expect(resolveLocalModelTask('onnx-community/embeddinggemma-300m-ONNX')).toBe('feature-extraction');
  });
});
