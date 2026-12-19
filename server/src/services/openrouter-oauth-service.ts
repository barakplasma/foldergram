import crypto from 'node:crypto';

import type express from 'express';

import { isAllowedLocalOrigin } from '../middleware/csrf-protection.js';

const STATE_TTL_MS = 10 * 60 * 1000;
const MAX_PENDING_STATES = 1000;
const SESSION_TTL_MS = 7 * 24 * 60 * 60 * 1000;
const MAX_SESSIONS = 5000;

export const OPENROUTER_STATE_COOKIE_NAME = 'openrouter_oauth_state_nonce';
export const OPENROUTER_SESSION_COOKIE_NAME = 'openrouter_session';
export const OPENROUTER_DEFAULT_EMBEDDING_MODEL = 'google/gemini-embedding-2';

const OPENROUTER_AUTHORIZE_URL = 'https://openrouter.ai/auth';
const OPENROUTER_AUTH_KEYS_URL = 'https://openrouter.ai/api/v1/auth/keys';
const OPENROUTER_AUTH_KEY_INFO_URL = 'https://openrouter.ai/api/v1/auth/key';
const OPENROUTER_EMBEDDINGS_URL = 'https://openrouter.ai/api/v1/embeddings';

interface PendingOpenRouterState {
  nonceHash: string;
  codeVerifier: string;
  expiresAt: number;
}

export interface OpenRouterSessionEntry {
  apiKey: string;
  label: string | null;
  isFreeTier: boolean | null;
  limitRemaining: number | null;
  connectedAt: number;
  expiresAt: number;
}

export interface OpenRouterAuthStatus {
  connected: boolean;
  label: string | null;
  isFreeTier: boolean | null;
  limitRemaining: number | null;
  callbackUrl: string;
}

export interface OpenRouterEmbedRequest {
  imageBase64?: string;
  mimeType?: 'image/jpeg' | 'image/png' | 'image/webp';
  text?: string;
  model?: string;
}

export interface OpenRouterEmbedResult {
  embedding: number[];
  model: string;
  dims: number;
}

const globalStore = globalThis as typeof globalThis & {
  __openRouterOAuthPendingStates?: Map<string, PendingOpenRouterState>;
  __openRouterOAuthSessions?: Map<string, OpenRouterSessionEntry>;
};

const pendingStates = (globalStore.__openRouterOAuthPendingStates ??= new Map());
const sessions = (globalStore.__openRouterOAuthSessions ??= new Map());

export function getAppUrl(): string {
  const raw = process.env['APP_URL']?.trim();
  if (raw) {
    return raw.replace(/\/+$/, '');
  }
  const port = process.env['SERVER_PORT']?.trim() || process.env['PORT']?.trim() || '3000';
  return `http://localhost:${port}`;
}

export function getOpenRouterCallbackUrl(): string {
  return `${getAppUrl()}/auth/callback`;
}

export function isAllowedOpenRouterOrigin(
  originHeader: string | undefined,
  requestHost?: string,
  forwardedProto?: string
): boolean {
  if (!originHeader) {
    return false;
  }

  const configuredAppUrl = process.env['APP_URL']?.trim();
  if (configuredAppUrl) {
    try {
      if (originHeader === new URL(configuredAppUrl).origin) {
        return true;
      }
    } catch {
      // Fall through to local origin check.
    }
  }

  return isAllowedLocalOrigin(originHeader, requestHost, forwardedProto);
}

export function parseCookieHeader(cookieHeader: string | undefined): Record<string, string> {
  if (!cookieHeader) {
    return {};
  }

  const parsed: Record<string, string> = {};
  for (const segment of cookieHeader.split(';')) {
    const eqIndex = segment.indexOf('=');
    if (eqIndex <= 0) {
      continue;
    }
    const name = segment.slice(0, eqIndex).trim();
    const rawValue = segment.slice(eqIndex + 1).trim();
    if (!name) {
      continue;
    }
    try {
      parsed[name] = decodeURIComponent(rawValue);
    } catch {
      parsed[name] = rawValue;
    }
  }
  return parsed;
}

export function getCookieValue(request: Pick<express.Request, 'headers'>, name: string): string | undefined {
  return parseCookieHeader(request.headers.cookie)[name];
}

function sha256Hex(value: string): string {
  return crypto.createHash('sha256').update(value, 'utf8').digest('hex');
}

function sha256Base64Url(value: string): string {
  return crypto.createHash('sha256').update(value, 'utf8').digest('base64url');
}

export function getOpenRouterStateCookieOptions() {
  return {
    httpOnly: true,
    secure: true,
    sameSite: 'none' as const,
    path: '/auth/callback'
  };
}

export function getOpenRouterSessionCookieOptions() {
  return {
    httpOnly: true,
    secure: true,
    sameSite: 'none' as const,
    path: '/'
  };
}

export function createOpenRouterOAuthUrl(): { url: string; nonce: string } {
  const now = Date.now();
  for (const [key, entry] of pendingStates.entries()) {
    if (entry.expiresAt <= now) {
      pendingStates.delete(key);
    }
  }
  while (pendingStates.size >= MAX_PENDING_STATES) {
    const oldestKey = pendingStates.keys().next().value;
    if (!oldestKey) {
      break;
    }
    pendingStates.delete(oldestKey);
  }

  const state = crypto.randomBytes(32).toString('hex');
  const nonce = crypto.randomBytes(32).toString('hex');
  const codeVerifier = crypto.randomBytes(32).toString('base64url');
  const codeChallenge = sha256Base64Url(codeVerifier);

  pendingStates.set(state, {
    nonceHash: sha256Hex(nonce),
    codeVerifier,
    expiresAt: now + STATE_TTL_MS
  });

  const callbackUrl = new URL(getOpenRouterCallbackUrl());
  callbackUrl.searchParams.set('state', state);

  const authUrl = new URL(OPENROUTER_AUTHORIZE_URL);
  authUrl.searchParams.set('callback_url', callbackUrl.toString());
  authUrl.searchParams.set('code_challenge', codeChallenge);
  authUrl.searchParams.set('code_challenge_method', 'S256');

  return {
    url: authUrl.toString(),
    nonce
  };
}

export function consumeOpenRouterOAuthState(
  incomingState: string | undefined,
  cookieNonce: string | undefined
): { codeVerifier: string } | null {
  if (!incomingState || !cookieNonce) {
    return null;
  }

  const entry = pendingStates.get(incomingState);
  if (!entry) {
    return null;
  }
  pendingStates.delete(incomingState);

  if (entry.expiresAt <= Date.now()) {
    return null;
  }

  const expectedBuf = Buffer.from(entry.nonceHash, 'utf8');
  const actualBuf = Buffer.from(sha256Hex(cookieNonce), 'utf8');
  if (expectedBuf.length !== actualBuf.length || !crypto.timingSafeEqual(expectedBuf, actualBuf)) {
    return null;
  }

  return { codeVerifier: entry.codeVerifier };
}

export function saveOpenRouterSession(
  sessionId: string,
  session: Omit<OpenRouterSessionEntry, 'connectedAt' | 'expiresAt'>
): void {
  const now = Date.now();
  for (const [key, entry] of sessions.entries()) {
    if (entry.expiresAt <= now) {
      sessions.delete(key);
    }
  }
  while (sessions.size >= MAX_SESSIONS) {
    const oldestKey = sessions.keys().next().value;
    if (!oldestKey) {
      break;
    }
    sessions.delete(oldestKey);
  }

  sessions.set(sessionId, {
    ...session,
    connectedAt: now,
    expiresAt: now + SESSION_TTL_MS
  });
}

export function getOpenRouterSession(sessionId: string | undefined): OpenRouterSessionEntry | null {
  if (!sessionId) {
    return null;
  }
  const entry = sessions.get(sessionId);
  if (!entry) {
    return null;
  }
  if (entry.expiresAt <= Date.now()) {
    sessions.delete(sessionId);
    return null;
  }
  return entry;
}

export function deleteOpenRouterSession(sessionId: string | undefined): void {
  if (sessionId) {
    sessions.delete(sessionId);
  }
}

export function getOpenRouterAuthStatus(sessionId: string | undefined): OpenRouterAuthStatus {
  const session = getOpenRouterSession(sessionId);
  return {
    connected: Boolean(session),
    label: session?.label ?? null,
    isFreeTier: session?.isFreeTier ?? null,
    limitRemaining: session?.limitRemaining ?? null,
    callbackUrl: getOpenRouterCallbackUrl()
  };
}

async function fetchOpenRouterKeyMetadata(apiKey: string): Promise<{
  label: string | null;
  isFreeTier: boolean | null;
  limitRemaining: number | null;
}> {
  try {
    const response = await fetch(OPENROUTER_AUTH_KEY_INFO_URL, {
      method: 'GET',
      headers: {
        Authorization: `Bearer ${apiKey}`,
        Accept: 'application/json'
      },
      signal: AbortSignal.timeout(4000)
    });
    if (!response.ok) {
      return { label: null, isFreeTier: null, limitRemaining: null };
    }
    const payload = (await response.json()) as {
      data?: {
        label?: unknown;
        is_free_tier?: unknown;
        limit_remaining?: unknown;
      };
    };
    const data = payload.data;
    return {
      label: typeof data?.label === 'string' && data.label.trim() ? data.label.trim() : null,
      isFreeTier: typeof data?.is_free_tier === 'boolean' ? data.is_free_tier : null,
      limitRemaining: typeof data?.limit_remaining === 'number' && Number.isFinite(data.limit_remaining)
        ? data.limit_remaining
        : null
    };
  } catch {
    return { label: null, isFreeTier: null, limitRemaining: null };
  }
}

export async function exchangeOpenRouterAuthCode(
  code: string,
  codeVerifier: string
): Promise<{
  apiKey: string;
  label: string | null;
  isFreeTier: boolean | null;
  limitRemaining: number | null;
}> {
  const tokenResponse = await fetch(OPENROUTER_AUTH_KEYS_URL, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json'
    },
    body: JSON.stringify({
      code,
      code_verifier: codeVerifier,
      code_challenge_method: 'S256'
    }),
    signal: AbortSignal.timeout(15_000)
  });

  const rawText = await tokenResponse.text();
  let tokenData: { key?: unknown; error?: unknown; message?: unknown } = {};
  try {
    tokenData = JSON.parse(rawText) as { key?: unknown; error?: unknown; message?: unknown };
  } catch {
    throw new Error(`OpenRouter returned an unexpected response (HTTP ${tokenResponse.status}).`);
  }

  if (!tokenResponse.ok || typeof tokenData.key !== 'string' || !tokenData.key.trim()) {
    const detail =
      typeof tokenData.error === 'string'
        ? tokenData.error
        : typeof tokenData.message === 'string'
          ? tokenData.message
          : `HTTP ${tokenResponse.status}`;
    throw new Error(`OpenRouter key exchange failed: ${detail}`);
  }

  const apiKey = tokenData.key.trim();
  const metadata = await fetchOpenRouterKeyMetadata(apiKey);
  return {
    apiKey,
    ...metadata
  };
}

export function renderOpenRouterCallbackHtml(success: boolean, errorMessage?: string): string {
  const payload = success
    ? { type: 'OAUTH_AUTH_SUCCESS', provider: 'openrouter' }
    : { type: 'OAUTH_AUTH_ERROR', provider: 'openrouter', error: errorMessage || 'OpenRouter sign-in failed' };
  const safeJson = JSON.stringify(payload).replace(/</g, '\\u003c');
  const statusText = success
    ? 'OpenRouter connected. This window will close automatically.'
    : 'OpenRouter sign-in failed. You can close this window and try again.';

  return `<!doctype html>
<html>
  <head><meta charset="utf-8" /><title>OpenRouter Sign-In</title></head>
  <body style="font-family:system-ui,-apple-system,sans-serif;padding:2rem;color:#111;background:#fff;">
    <script>
      (function () {
        var msg = ${safeJson};
        if (window.opener) {
          window.opener.postMessage(msg, window.location.origin);
          window.close();
        } else {
          window.location.href = '/settings#embeddings';
        }
      })();
    </script>
    <p>${statusText}</p>
  </body>
</html>`;
}

export async function handleOpenRouterOAuthCallback(
  request: express.Request,
  response: express.Response
): Promise<void> {
  const error = typeof request.query['error'] === 'string' ? request.query['error'] : undefined;
  const code = typeof request.query['code'] === 'string' ? request.query['code'] : undefined;
  const state = typeof request.query['state'] === 'string' ? request.query['state'] : undefined;
  const stateNonce = getCookieValue(request, OPENROUTER_STATE_COOKIE_NAME);

  response.setHeader('Cache-Control', 'no-store');
  response.clearCookie(OPENROUTER_STATE_COOKIE_NAME, getOpenRouterStateCookieOptions());

  if (error || !code) {
    response
      .status(400)
      .type('html')
      .send(renderOpenRouterCallbackHtml(false, error || 'Missing OpenRouter authorization code.'));
    return;
  }

  const verifiedState = consumeOpenRouterOAuthState(state, stateNonce);
  if (!verifiedState) {
    response
      .status(400)
      .type('html')
      .send(renderOpenRouterCallbackHtml(false, 'Invalid or expired OpenRouter login session. Please try again.'));
    return;
  }

  try {
    const exchanged = await exchangeOpenRouterAuthCode(code, verifiedState.codeVerifier);
    const sessionId = crypto.randomBytes(32).toString('hex');
    saveOpenRouterSession(sessionId, exchanged);

    response.cookie(OPENROUTER_SESSION_COOKIE_NAME, sessionId, {
      ...getOpenRouterSessionCookieOptions(),
      maxAge: SESSION_TTL_MS
    });
    response.status(200).type('html').send(renderOpenRouterCallbackHtml(true));
  } catch (err) {
    console.error('OpenRouter OAuth callback error:', err);
    // Avoid 502/503/504 because the reverse proxy intercepts them with warmup.html.
    response
      .status(500)
      .type('html')
      .send(
        renderOpenRouterCallbackHtml(
          false,
          err instanceof Error ? err.message : 'OpenRouter token exchange failed.'
        )
      );
  }
}

function extractOpenRouterVector(payload: unknown): number[] | null {
  if (!payload || typeof payload !== 'object') {
    return null;
  }
  const obj = payload as Record<string, unknown>;
  if (Array.isArray(obj.data) && obj.data.length > 0) {
    const first = obj.data[0] as Record<string, unknown> | undefined;
    if (first && Array.isArray(first.embedding) && first.embedding.every((v) => typeof v === 'number')) {
      return first.embedding as number[];
    }
  }
  return null;
}

async function postOpenRouterEmbeddingPayload(
  apiKey: string,
  body: Record<string, unknown>
): Promise<{ status: number; ok: boolean; payload: unknown; rawText: string }> {
  const response = await fetch(OPENROUTER_EMBEDDINGS_URL, {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${apiKey}`,
      'Content-Type': 'application/json',
      Accept: 'application/json',
      'HTTP-Referer': getAppUrl(),
      'X-Title': 'Foldergram'
    },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(25_000)
  });

  const rawText = await response.text();
  let payload: unknown = null;
  try {
    payload = JSON.parse(rawText);
  } catch {
    payload = null;
  }
  return { status: response.status, ok: response.ok, payload, rawText };
}

export async function embedWithOpenRouter(
  sessionId: string | undefined,
  input: OpenRouterEmbedRequest
): Promise<OpenRouterEmbedResult> {
  const session = getOpenRouterSession(sessionId);
  if (!session) {
    const error = new Error('Sign in with OpenRouter in Settings -> Embeddings & AI first.');
    (error as Error & { status?: number }).status = 401;
    throw error;
  }

  const model = input.model?.trim() || OPENROUTER_DEFAULT_EMBEDDING_MODEL;
  const trimmedText = input.text?.trim() || '';
  const mimeType = input.mimeType ?? 'image/jpeg';

  if (!input.imageBase64 && !trimmedText) {
    const error = new Error('Provide either imageBase64 or text to compute an OpenRouter embedding.');
    (error as Error & { status?: number }).status = 400;
    throw error;
  }

  let response: { status: number; ok: boolean; payload: unknown; rawText: string };

  if (input.imageBase64) {
    const content: Array<
      { type: 'text'; text: string } | { type: 'image_url'; image_url: { url: string } }
    > = [];
    if (trimmedText) {
      content.push({ type: 'text', text: trimmedText });
    }
    content.push({
      type: 'image_url',
      image_url: { url: `data:${mimeType};base64,${input.imageBase64}` }
    });

    response = await postOpenRouterEmbeddingPayload(session.apiKey, {
      model,
      encoding_format: 'float',
      input: [{ content }]
    });

    // Fallback to text-only embedding if the chosen OpenRouter model does not support multimodal image_url inputs.
    if (!response.ok && (response.status === 400 || response.status === 422) && trimmedText) {
      response = await postOpenRouterEmbeddingPayload(session.apiKey, {
        model,
        encoding_format: 'float',
        input: trimmedText
      });
    }
  } else {
    response = await postOpenRouterEmbeddingPayload(session.apiKey, {
      model,
      encoding_format: 'float',
      input: trimmedText
    });
  }

  if (!response.ok) {
    let detail = response.rawText.slice(0, 180);
    if (response.payload && typeof response.payload === 'object') {
      const errObj = (response.payload as { error?: { message?: unknown } | string }).error;
      if (typeof errObj === 'string') {
        detail = errObj;
      } else if (errObj && typeof errObj.message === 'string') {
        detail = errObj.message;
      }
    }
    const error = new Error(`OpenRouter embedding error (HTTP ${response.status})${detail ? `: ${detail}` : ''}`);
    (error as Error & { status?: number }).status =
      response.status === 401 || response.status === 402 || response.status === 403 || response.status === 429
        ? response.status
        : 500;
    throw error;
  }

  const vector = extractOpenRouterVector(response.payload);
  if (!vector || vector.length === 0) {
    const error = new Error(`OpenRouter model ${model} returned an empty embedding vector.`);
    (error as Error & { status?: number }).status = 500;
    throw error;
  }

  return {
    embedding: vector,
    model,
    dims: vector.length
  };
}
