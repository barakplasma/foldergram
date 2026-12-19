import { GoogleGenAI } from '@google/genai';

export const GEMINI_EMBEDDING_MODEL = 'gemini-embedding-2';

export interface GeminiEmbedRequest {
  imageBase64?: string;
  mimeType?: 'image/jpeg' | 'image/png' | 'image/webp';
  text?: string;
}

export interface GeminiEmbedResult {
  embedding: number[];
  model: string;
  dims: number;
}

let cachedApiKey: string | null = null;
let cachedClient: GoogleGenAI | null = null;

function resolveGeminiApiKey(): string {
  return process.env.GEMINI_API_KEY?.trim() || '';
}

function getGeminiClient(): GoogleGenAI | null {
  const apiKey = resolveGeminiApiKey();
  if (!apiKey) {
    return null;
  }

  if (cachedClient && cachedApiKey === apiKey) {
    return cachedClient;
  }

  cachedApiKey = apiKey;
  cachedClient = new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build'
      }
    }
  });
  return cachedClient;
}

export function getGeminiEmbeddingStatus(): { geminiConfigured: boolean; geminiModel: string } {
  return {
    geminiConfigured: Boolean(resolveGeminiApiKey()),
    geminiModel: GEMINI_EMBEDDING_MODEL
  };
}

export async function embedWithGemini(input: GeminiEmbedRequest): Promise<GeminiEmbedResult> {
  const client = getGeminiClient();
  if (!client) {
    const error = new Error('GEMINI_API_KEY is not configured on the server.');
    (error as Error & { status?: number }).status = 503;
    throw error;
  }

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

  const response = await client.models.embedContent({
    model: GEMINI_EMBEDDING_MODEL,
    contents: [{ role: 'user', parts }]
  });

  const values = response.embeddings?.[0]?.values;
  if (!Array.isArray(values) || values.length === 0) {
    const error = new Error('Gemini Embedding 2 returned an empty embedding vector.');
    (error as Error & { status?: number }).status = 502;
    throw error;
  }

  return {
    embedding: values,
    model: GEMINI_EMBEDDING_MODEL,
    dims: values.length
  };
}
