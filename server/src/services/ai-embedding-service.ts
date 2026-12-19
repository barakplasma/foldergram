import { GoogleGenAI } from '@google/genai';

export const GEMINI_EMBEDDING_MODEL = 'gemini-embedding-2';

export interface GeminiEmbedRequest {
  imageBase64?: string;
  mimeType?: 'image/jpeg' | 'image/png' | 'image/webp';
  text?: string;
  model?: string;
  baseUrl?: string;
}

export interface GeminiEmbedResult {
  embedding: number[];
  model: string;
  dims: number;
}

const clientCache = new Map<string, GoogleGenAI>();

function resolveGeminiApiKey(): string {
  return process.env.GEMINI_API_KEY?.trim() || '';
}

function normalizeOptionalBaseUrl(raw?: string): string | undefined {
  const trimmed = raw?.trim();
  if (!trimmed) {
    return undefined;
  }

  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    const error = new Error('Invalid custom Gemini base URL.');
    (error as Error & { status?: number }).status = 400;
    throw error;
  }

  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    const error = new Error('Custom Gemini base URL must use http:// or https://.');
    (error as Error & { status?: number }).status = 400;
    throw error;
  }

  return trimmed.replace(/\/+$/, '');
}

function getGeminiClient(baseUrl?: string): GoogleGenAI | null {
  const apiKey = resolveGeminiApiKey();
  if (!apiKey) {
    return null;
  }

  const cacheKey = `${apiKey}::${baseUrl ?? ''}`;
  const cached = clientCache.get(cacheKey);
  if (cached) {
    return cached;
  }

  const client = new GoogleGenAI({
    apiKey,
    httpOptions: {
      ...(baseUrl ? { baseUrl } : {}),
      headers: {
        'User-Agent': 'aistudio-build'
      }
    }
  });
  clientCache.set(cacheKey, client);
  return client;
}

function extractRestEmbeddingVector(payload: unknown): number[] | null {
  if (!payload || typeof payload !== 'object') {
    return null;
  }

  const obj = payload as Record<string, unknown>;

  if (obj.embedding && typeof obj.embedding === 'object' && !Array.isArray(obj.embedding)) {
    const values = (obj.embedding as Record<string, unknown>).values;
    if (Array.isArray(values) && values.every((v) => typeof v === 'number')) {
      return values as number[];
    }
  }

  if (Array.isArray(obj.embedding) && obj.embedding.every((v) => typeof v === 'number')) {
    return obj.embedding as number[];
  }

  if (Array.isArray(obj.embeddings) && obj.embeddings.length > 0) {
    const first = obj.embeddings[0];
    if (Array.isArray(first) && first.every((v) => typeof v === 'number')) {
      return first as number[];
    }
    if (first && typeof first === 'object') {
      const values = (first as Record<string, unknown>).values;
      if (Array.isArray(values) && values.every((v) => typeof v === 'number')) {
        return values as number[];
      }
    }
  }

  if (Array.isArray(obj.data) && obj.data.length > 0) {
    const first = obj.data[0] as Record<string, unknown> | undefined;
    if (first && Array.isArray(first.embedding) && first.embedding.every((v) => typeof v === 'number')) {
      return first.embedding as number[];
    }
  }

  return null;
}

async function embedViaSelfHostedGeminiRest(
  baseUrl: string,
  model: string,
  parts: Array<{ inlineData: { mimeType: string; data: string } } | { text: string }>
): Promise<GeminiEmbedResult> {
  const endpoint = baseUrl.includes(':embedContent')
    ? baseUrl
    : `${baseUrl}/v1beta/models/${encodeURIComponent(model)}:embedContent`;

  const response = await fetch(endpoint, {
    method: 'POST',
    headers: {
      'content-type': 'application/json',
      'User-Agent': 'aistudio-build'
    },
    body: JSON.stringify({
      model: model.startsWith('models/') ? model : `models/${model}`,
      content: { parts }
    })
  });

  if (!response.ok) {
    const detail = await response.text().catch(() => '');
    const error = new Error(
      `Self-hosted Gemini embedding endpoint returned HTTP ${response.status}${detail ? `: ${detail.slice(0, 140)}` : ''}`
    );
    (error as Error & { status?: number }).status = response.status >= 400 && response.status < 600 ? response.status : 502;
    throw error;
  }

  const payload = (await response.json()) as unknown;
  const values = extractRestEmbeddingVector(payload);
  if (!values || values.length === 0) {
    const error = new Error('Self-hosted Gemini endpoint returned an empty embedding vector.');
    (error as Error & { status?: number }).status = 502;
    throw error;
  }

  return {
    embedding: values,
    model,
    dims: values.length
  };
}

export function getGeminiEmbeddingStatus(): { geminiConfigured: boolean; geminiModel: string } {
  return {
    geminiConfigured: Boolean(resolveGeminiApiKey()),
    geminiModel: GEMINI_EMBEDDING_MODEL
  };
}

export async function embedWithGemini(input: GeminiEmbedRequest): Promise<GeminiEmbedResult> {
  const model = input.model?.trim() || GEMINI_EMBEDDING_MODEL;
  const baseUrl = normalizeOptionalBaseUrl(input.baseUrl);

  const parts: Array<{ inlineData: { mimeType: string; data: string } } | { text: string }> = [];

  if (input.imageBase64) {
    parts.push({
      inlineData: {
        mimeType: input.mimeType ?? 'image/jpeg',
        data: input.imageBase64
      }
    });
  }

  const trimmedText = input.text?.trim();
  if (trimmedText) {
    parts.push({ text: trimmedText });
  }

  if (parts.length === 0) {
    const error = new Error('Provide either imageBase64 or text to compute an embedding.');
    (error as Error & { status?: number }).status = 400;
    throw error;
  }

  const client = getGeminiClient(baseUrl);
  if (!client) {
    if (baseUrl) {
      return embedViaSelfHostedGeminiRest(baseUrl, model, parts);
    }

    const error = new Error(
      'GEMINI_API_KEY is not configured on the server. Set a self-hosted Base URL or switch to In-Browser Local AI.'
    );
    (error as Error & { status?: number }).status = 503;
    throw error;
  }

  const response = await client.models.embedContent({
    model,
    contents: [{ role: 'user', parts }]
  });

  const values = response.embeddings?.[0]?.values;
  if (!Array.isArray(values) || values.length === 0) {
    const error = new Error(`${model} returned an empty embedding vector.`);
    (error as Error & { status?: number }).status = 502;
    throw error;
  }

  return {
    embedding: values,
    model,
    dims: values.length
  };
}
