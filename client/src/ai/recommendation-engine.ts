import type { FeedItem } from '../types/api';
import { DEFAULT_ALGORITHM_SETTINGS, type PostEngagement, type SignalWeights } from './types';
import { l2Normalize } from './visual-descriptor';

export interface TasteAnchor {
  postId: number;
  weight: number;
  vector: Float32Array;
}

export interface TasteProfile {
  centroid: Float32Array | null;
  negativeCentroid: Float32Array | null;
  anchors: TasteAnchor[];
  folderAffinities: Map<number, number>;
  mediaTypeAffinity: { image: number; video: number };
  totalPositiveWeight: number;
  signalCounts: {
    likes: number;
    saves: number;
    dwelled: number;
    videoWatches: number;
    totalSignals: number;
    embeddedSignals: number;
  };
}

export interface RankCandidatesOptions {
  weights?: SignalWeights;
  explorationRate?: number;
  seed?: number;
  sessionSeenIds?: ReadonlySet<number>;
  now?: number;
}

export interface RankedPost {
  item: FeedItem;
  score: number;
  hasEmbedding: boolean;
}

const HALF_LIFE_MS = 21 * 24 * 60 * 60 * 1000;
const MIN_MEANINGFUL_DWELL_MS = 1200;
const QUICK_SKIP_MAX_DWELL_MS = 900;
const MAX_ANCHORS = 24;

export function cosineSimilarity(a: Float32Array, b: Float32Array): number {
  if (a.length !== b.length || a.length === 0) {
    return 0;
  }

  let dot = 0;
  for (let i = 0; i < a.length; i += 1) {
    dot += a[i] * b[i];
  }

  return Number.isFinite(dot) ? Math.max(-1, Math.min(1, dot)) : 0;
}

function seededUnitHash(postId: number, seed: number): number {
  let x = (Math.imul(postId ^ seed, 0x9e3779b1) ^ (seed >>> 13)) >>> 0;
  x = Math.imul(x ^ (x >>> 16), 0x85ebca6b) >>> 0;
  x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35) >>> 0;
  return ((x ^ (x >>> 16)) >>> 0) / 0xffffffff;
}

export function computeEngagementScore(
  engagement: PostEngagement,
  weights: SignalWeights = DEFAULT_ALGORITHM_SETTINGS.weights,
  now = Date.now()
): number {
  const ageMs = Math.max(0, now - (engagement.lastInteractedAt || engagement.lastViewedAt || now));
  const decay = Math.pow(0.5, ageMs / HALF_LIFE_MS);

  let positive = 0;

  if (engagement.liked) {
    positive += weights.like;
  }

  if (engagement.saved) {
    positive += weights.save;
  }

  if (engagement.totalDwellMs >= MIN_MEANINGFUL_DWELL_MS) {
    const dwellSeconds = engagement.totalDwellMs / 1000;
    const dwellSignal = Math.min(2.6, Math.log1p(dwellSeconds / 2.2));
    positive += dwellSignal * weights.dwell;
  }

  if (engagement.mediaType === 'video' && engagement.videoWatchMs >= 1500) {
    const duration = Math.max(3000, engagement.videoDurationMs || 10000);
    const completionRatio = Math.min(1.5, engagement.videoWatchMs / duration);
    const loopBonus = Math.min(1.5, engagement.videoLoops * 0.55);
    positive += Math.min(2.0, completionRatio + loopBonus) * weights.videoWatch;
  }

  if (engagement.openCount > 0 || engagement.carouselSwipes > 0) {
    positive += Math.min(1.8, engagement.openCount * 0.65 + engagement.carouselSwipes * 0.25);
  }

  if (positive > 0) {
    // Keep explicit likes/saves resilient to time decay while still favoring recent interests.
    const effectiveDecay = engagement.liked || engagement.saved ? 0.55 + 0.45 * decay : 0.25 + 0.75 * decay;
    return positive * effectiveDecay;
  }

  // Implicit negative signal for repeated rapid scroll-pasts without engagement.
  const avgDwell = engagement.viewCount > 0 ? engagement.totalDwellMs / engagement.viewCount : 0;
  if (engagement.quickSkipCount >= 2 && avgDwell < QUICK_SKIP_MAX_DWELL_MS) {
    return -0.35 * Math.min(3, engagement.quickSkipCount) * (0.4 + 0.6 * decay);
  }

  return 0;
}

export function buildTasteProfile(
  engagements: ReadonlyMap<number, PostEngagement>,
  embeddingsByPostId: ReadonlyMap<number, Float32Array>,
  weights: SignalWeights = DEFAULT_ALGORITHM_SETTINGS.weights,
  now = Date.now()
): TasteProfile {
  const folderRaw = new Map<number, number>();
  let imageWeight = 0;
  let videoWeight = 0;
  let totalPositiveWeight = 0;

  let likes = 0;
  let saves = 0;
  let dwelled = 0;
  let videoWatches = 0;
  let totalSignals = 0;
  let embeddedSignals = 0;

  let vectorDims = 0;
  const positiveVectors: Array<{ postId: number; weight: number; vector: Float32Array }> = [];
  const negativeVectors: Array<{ weight: number; vector: Float32Array }> = [];

  for (const engagement of engagements.values()) {
    if (engagement.liked) likes += 1;
    if (engagement.saved) saves += 1;
    if (engagement.totalDwellMs >= MIN_MEANINGFUL_DWELL_MS) dwelled += 1;
    if (engagement.mediaType === 'video' && engagement.videoWatchMs >= 1500) videoWatches += 1;

    const score = computeEngagementScore(engagement, weights, now);
    if (score === 0) {
      continue;
    }

    totalSignals += 1;
    const prevFolder = folderRaw.get(engagement.folderId) ?? 0;
    folderRaw.set(engagement.folderId, prevFolder + score);

    if (score > 0) {
      totalPositiveWeight += score;
      if (engagement.mediaType === 'video') {
        videoWeight += score;
      } else {
        imageWeight += score;
      }
    }

    const vector = embeddingsByPostId.get(engagement.postId);
    if (vector && vector.length > 0) {
      if (vectorDims === 0) {
        vectorDims = vector.length;
      }
      if (vector.length === vectorDims) {
        embeddedSignals += 1;
        if (score > 0) {
          positiveVectors.push({ postId: engagement.postId, weight: score, vector });
        } else {
          negativeVectors.push({ weight: Math.abs(score), vector });
        }
      }
    }
  }

  let centroid: Float32Array | null = null;
  let negativeCentroid: Float32Array | null = null;

  if (vectorDims > 0 && positiveVectors.length > 0) {
    const accum = new Float32Array(vectorDims);
    for (const entry of positiveVectors) {
      for (let i = 0; i < vectorDims; i += 1) {
        accum[i] += entry.vector[i] * entry.weight;
      }
    }
    centroid = l2Normalize(accum);
  }

  if (vectorDims > 0 && negativeVectors.length > 0) {
    const negAccum = new Float32Array(vectorDims);
    for (const entry of negativeVectors) {
      for (let i = 0; i < vectorDims; i += 1) {
        negAccum[i] += entry.vector[i] * entry.weight;
      }
    }
    negativeCentroid = l2Normalize(negAccum);
  }

  // Keep the top-K strongest individual exemplars so multi-interest users get multi-topic feeds.
  positiveVectors.sort((a, b) => b.weight - a.weight);
  const anchors: TasteAnchor[] = positiveVectors.slice(0, MAX_ANCHORS);

  // Normalize folder affinities to [-1, 1] using tanh saturation.
  const folderAffinities = new Map<number, number>();
  for (const [folderId, raw] of folderRaw.entries()) {
    folderAffinities.set(folderId, Math.tanh(raw / 6));
  }

  const totalMediaWeight = imageWeight + videoWeight;
  const mediaTypeAffinity =
    totalMediaWeight > 0
      ? {
          image: imageWeight / totalMediaWeight - 0.5,
          video: videoWeight / totalMediaWeight - 0.5
        }
      : { image: 0, video: 0 };

  return {
    centroid,
    negativeCentroid,
    anchors,
    folderAffinities,
    mediaTypeAffinity,
    totalPositiveWeight,
    signalCounts: {
      likes,
      saves,
      dwelled,
      videoWatches,
      totalSignals,
      embeddedSignals
    }
  };
}

function computeMultiInterestSimilarity(vector: Float32Array, profile: TasteProfile): number {
  if (!profile.centroid || vector.length !== profile.centroid.length) {
    return 0;
  }

  const centroidSim = cosineSimilarity(vector, profile.centroid);

  let topKSim = centroidSim;
  if (profile.anchors.length > 0) {
    const sims: Array<{ sim: number; weight: number }> = [];
    for (const anchor of profile.anchors) {
      sims.push({
        sim: cosineSimilarity(vector, anchor.vector),
        weight: anchor.weight
      });
    }
    sims.sort((a, b) => b.sim - a.sim);
    const top = sims.slice(0, 3);
    let weightedSum = 0;
    let weightTotal = 0;
    for (const entry of top) {
      weightedSum += entry.sim * entry.weight;
      weightTotal += entry.weight;
    }
    if (weightTotal > 0) {
      topKSim = weightedSum / weightTotal;
    }
  }

  let score = 0.42 * centroidSim + 0.58 * topKSim;

  if (profile.negativeCentroid && profile.negativeCentroid.length === vector.length) {
    const negSim = Math.max(0, cosineSimilarity(vector, profile.negativeCentroid));
    score -= 0.18 * negSim;
  }

  return score;
}

/**
 * Scores and diversity-reranks candidate posts in an Instagram-style "For You" order:
 * 1. Multi-interest embedding affinity (centroid + top-3 anchor similarity)
 * 2. Folder & media-type preference
 * 3. Discovery boost for unseen items + fatigue penalty for recently shown items
 * 4. Configurable exploration jitter so the feed stays fresh
 * 5. MMR-style diversity pass avoiding consecutive same-folder or near-duplicate posts
 */
export function rankCandidates(
  candidates: readonly FeedItem[],
  profile: TasteProfile,
  embeddingsByPostId: ReadonlyMap<number, Float32Array>,
  engagements: ReadonlyMap<number, PostEngagement>,
  options: RankCandidatesOptions = {}
): RankedPost[] {
  if (candidates.length === 0) {
    return [];
  }

  const explorationRate = Math.min(0.45, Math.max(0, options.explorationRate ?? DEFAULT_ALGORITHM_SETTINGS.explorationRate));
  const seed = options.seed ?? 1;
  const sessionSeenIds = options.sessionSeenIds ?? new Set<number>();
  const now = options.now ?? Date.now();
  const hasTasteVector = Boolean(profile.centroid);

  const scoredPool = candidates.map((item) => {
    const vector = embeddingsByPostId.get(item.id) ?? null;
    const engagement = engagements.get(item.id);
    const noise = seededUnitHash(item.id, seed) * 2 - 1; // [-1, 1]

    const embeddingScore =
      hasTasteVector && vector ? computeMultiInterestSimilarity(vector, profile) : 0;
    const folderScore = profile.folderAffinities.get(item.folderId) ?? 0;
    const mediaScore = item.mediaType === 'video' ? profile.mediaTypeAffinity.video : profile.mediaTypeAffinity.image;

    // Slight recency signal (gentle decay over 1 year) so newer captures get a light lift.
    const itemAgeDays = Math.max(0, (now - (item.takenAt ?? item.sortTimestamp)) / (1000 * 60 * 60 * 24));
    const recencySignal = Math.exp(-itemAgeDays / 365) * 0.12;

    // Novelty & fatigue: prioritize items the user hasn't already liked/saved or just scrolled past.
    let noveltyAdjustment = 0.08;
    if (engagement) {
      if (engagement.liked || engagement.saved) {
        // Already interacted: still allow occasional resurfacing, but rank fresh discoveries higher.
        noveltyAdjustment = -0.16;
      } else if (engagement.quickSkipCount >= 2 && engagement.totalDwellMs < QUICK_SKIP_MAX_DWELL_MS * engagement.viewCount) {
        noveltyAdjustment = -0.28;
      } else if (engagement.viewCount > 0) {
        noveltyAdjustment = -0.06 * Math.min(3, engagement.viewCount);
      }
    }

    if (sessionSeenIds.has(item.id)) {
      noveltyAdjustment -= 0.22;
    }

    let baseScore: number;
    if (hasTasteVector && vector) {
      baseScore =
        0.68 * embeddingScore +
        0.14 * folderScore +
        0.06 * mediaScore +
        recencySignal +
        noveltyAdjustment;
    } else if (profile.totalPositiveWeight > 0) {
      // Warm start while embeddings are still indexing: rely on folder/media affinity + novelty.
      baseScore =
        0.48 * folderScore +
        0.16 * mediaScore +
        recencySignal +
        noveltyAdjustment;
    } else {
      // Cold start (zero signals yet): balanced discovery across folders with gentle recency.
      baseScore = recencySignal + noveltyAdjustment;
    }

    const finalScore = baseScore + noise * (explorationRate * 0.9 + (profile.totalPositiveWeight === 0 ? 0.35 : 0));

    return {
      item,
      vector,
      score: finalScore,
      hasEmbedding: Boolean(vector)
    };
  });

  // Sort initially by score descending before diversity re-ranking.
  scoredPool.sort((a, b) => b.score - a.score || b.item.sortTimestamp - a.item.sortTimestamp);

  // Greedy MMR diversity re-ranking over a sliding window (keeps O(N * W) fast even for 500+ items).
  const remaining = [...scoredPool];
  const ranked: RankedPost[] = [];
  const recentFolders: number[] = [];
  const recentVectors: Float32Array[] = [];
  const WINDOW = 28;

  while (remaining.length > 0) {
    const inspectCount = Math.min(WINDOW, remaining.length);
    let bestIndex = 0;
    let bestAdjusted = Number.NEGATIVE_INFINITY;

    for (let i = 0; i < inspectCount; i += 1) {
      const candidate = remaining[i];
      let penalty = 0;

      // Penalize consecutive or very close posts from the same folder.
      const lastFolderIdx = recentFolders.lastIndexOf(candidate.item.folderId);
      if (lastFolderIdx >= 0) {
        const distance = recentFolders.length - lastFolderIdx;
        if (distance === 1) penalty += 0.34;
        else if (distance === 2) penalty += 0.18;
        else if (distance <= 4) penalty += 0.08;
      }

      // Penalize visually near-duplicate adjacent embeddings.
      if (candidate.vector && recentVectors.length > 0) {
        let maxRecentSim = 0;
        for (const prevVec of recentVectors) {
          const sim = cosineSimilarity(candidate.vector, prevVec);
          if (sim > maxRecentSim) {
            maxRecentSim = sim;
          }
        }
        if (maxRecentSim > 0.88) {
          penalty += (maxRecentSim - 0.88) * 2.2;
        }
      }

      const adjusted = candidate.score - penalty;
      if (adjusted > bestAdjusted) {
        bestAdjusted = adjusted;
        bestIndex = i;
      }
    }

    const [picked] = remaining.splice(bestIndex, 1);
    ranked.push({
      item: picked.item,
      score: picked.score,
      hasEmbedding: picked.hasEmbedding
    });

    recentFolders.push(picked.item.folderId);
    if (recentFolders.length > 5) {
      recentFolders.shift();
    }

    if (picked.vector) {
      recentVectors.push(picked.vector);
      if (recentVectors.length > 4) {
        recentVectors.shift();
      }
    }
  }

  return ranked;
}
