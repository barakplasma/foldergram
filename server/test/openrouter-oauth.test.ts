import { afterEach, describe, expect, it, vi } from 'vitest';

import {
  consumeOpenRouterOAuthState,
  createOpenRouterOAuthUrl,
  deleteOpenRouterSession,
  embedWithOpenRouter,
  getOpenRouterAuthStatus,
  isAllowedOpenRouterOrigin,
  parseCookieHeader,
  renderOpenRouterCallbackHtml,
  saveOpenRouterSession
} from '../src/services/openrouter-oauth-service.js';

describe('openrouter-oauth-service', () => {
  const originalAppUrl = process.env['APP_URL'];

  afterEach(() => {
    vi.restoreAllMocks();
    if (originalAppUrl === undefined) {
      delete process.env['APP_URL'];
    } else {
      process.env['APP_URL'] = originalAppUrl;
    }
  });

  it('mints a PKCE S256 OpenRouter authorize URL and validates single-use browser-bound state', () => {
    process.env['APP_URL'] = 'https://preview.example.run.app/';

    const { url, nonce } = createOpenRouterOAuthUrl();
    const parsed = new URL(url);

    expect(parsed.origin).toBe('https://openrouter.ai');
    expect(parsed.pathname).toBe('/auth');
    expect(parsed.searchParams.get('code_challenge_method')).toBe('S256');
    expect(parsed.searchParams.get('code_challenge')).toBeTruthy();

    const callbackUrl = new URL(parsed.searchParams.get('callback_url') ?? '');
    expect(callbackUrl.origin).toBe('https://preview.example.run.app');
    expect(callbackUrl.pathname).toBe('/auth/callback');
    const state = callbackUrl.searchParams.get('state') ?? undefined;
    expect(state).toBeTruthy();

    // Wrong nonce must fail and consume state.
    const { url: url2, nonce: nonce2 } = createOpenRouterOAuthUrl();
    const state2 = new URL(new URL(url2).searchParams.get('callback_url') ?? '').searchParams.get('state') ?? undefined;
    expect(consumeOpenRouterOAuthState(state2, 'wrong-nonce')).toBeNull();
    expect(consumeOpenRouterOAuthState(state2, nonce2)).toBeNull();

    // Matching nonce succeeds once, then replay fails.
    const consumed = consumeOpenRouterOAuthState(state, nonce);
    expect(consumed?.codeVerifier).toBeTruthy();
    expect(consumeOpenRouterOAuthState(state, nonce)).toBeNull();
  });

  it('tracks server-side OpenRouter sessions without exposing the API key in status', () => {
    const sid = 'session-test-123';
    saveOpenRouterSession(sid, {
      apiKey: 'sk-or-v1-secret-token',
      label: 'Foldergram Key',
      isFreeTier: false,
      limitRemaining: 5
    });

    const status = getOpenRouterAuthStatus(sid);
    expect(status.connected).toBe(true);
    expect(status.label).toBe('Foldergram Key');
    expect(JSON.stringify(status)).not.toContain('sk-or-v1-secret-token');

    deleteOpenRouterSession(sid);
    expect(getOpenRouterAuthStatus(sid).connected).toBe(false);
  });

  it('enforces exact APP_URL origin on OpenRouter mutations and parses cookies safely', () => {
    process.env['APP_URL'] = 'https://ais-dev-example.run.app';
    expect(isAllowedOpenRouterOrigin('https://ais-dev-example.run.app')).toBe(true);
    expect(isAllowedOpenRouterOrigin('https://evil.run.app')).toBe(false);
    expect(isAllowedOpenRouterOrigin(undefined)).toBe(false);

    const cookies = parseCookieHeader('a=1; openrouter_session=abc%20123; empty=');
    expect(cookies['a']).toBe('1');
    expect(cookies['openrouter_session']).toBe('abc 123');
  });

  it('renders callback HTML with exact same-origin postMessage and escaped payload', () => {
    const html = renderOpenRouterCallbackHtml(false, '</script><img src=x onerror=alert(1)>');
    expect(html).not.toContain('</script><img');
    expect(html).toContain('window.opener.postMessage(msg, window.location.origin)');
  });

  it('falls back to text-only embedding if a selected OpenRouter model rejects multimodal image input', async () => {
    const sid = 'session-embed-test';
    saveOpenRouterSession(sid, {
      apiKey: 'sk-or-v1-embed-secret',
      label: null,
      isFreeTier: null,
      limitRemaining: null
    });

    const fetchSpy = vi
      .spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ error: { message: 'Image input not supported for this model' } }), {
          status: 400
        })
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ data: [{ embedding: [0.25, 0.5, 0.75] }] }), {
          status: 200
        })
      );

    const result = await embedWithOpenRouter(sid, {
      imageBase64: 'AAAAAAAAAAAAAAAAAAAA',
      mimeType: 'image/jpeg',
      text: 'sunset mountain',
      model: 'openai/text-embedding-3-small'
    });

    expect(fetchSpy).toHaveBeenCalledTimes(2);
    expect(result).toEqual({
      embedding: [0.25, 0.5, 0.75],
      model: 'openai/text-embedding-3-small',
      dims: 3
    });

    deleteOpenRouterSession(sid);
  });
});
