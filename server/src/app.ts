import { sourcesRouter } from './immich/routes.js';
import fs from 'node:fs';
import path from 'node:path';

import express from 'express';
import { ZodError } from 'zod';

import { appConfig, repositoryRoot } from './config/env.js';
import { requireApiAuthentication, requireMediaAuthentication } from './middleware/auth-protection.js';
import { requireTrustedMutationRequest } from './middleware/csrf-protection.js';
import { blockPublicDemoMutations } from './middleware/public-demo-mode.js';
import { routeTimingMiddleware } from './middleware/route-timing.js';
import { apiRouter } from './routes/api.js';
import { authService } from './services/auth-service.js';
import { handleOpenRouterOAuthCallback } from './services/openrouter-oauth-service.js';
import { cachedThumbnailsRouter, cachedPreviewsRouter, lazyThumbnailsRouter, lazyPreviewsRouter } from './routes/lazy-derivatives.js';

export function applyApiNoStoreHeaders(response: Pick<express.Response, 'setHeader'>) {
  authService.setNoStoreHeaders(response as express.Response);
  if (authService.isEnabled()) {
    response.setHeader('Vary', 'Cookie');
  }
}

export function createApp() {
  const app = express();
  app.set('trust proxy', 1);

  app.use(express.json({ limit: '2mb' }));

  if (appConfig.derivativeMode === 'lazy') {
    app.use('/thumbnails', requireMediaAuthentication, lazyThumbnailsRouter);
    app.use('/previews', requireMediaAuthentication, lazyPreviewsRouter);
  } else {
    app.use('/thumbnails', requireMediaAuthentication, cachedThumbnailsRouter);
    app.use('/previews', requireMediaAuthentication, cachedPreviewsRouter);
  }

  app.use('/api', routeTimingMiddleware, (_request, response, next) => {
    applyApiNoStoreHeaders(response);
    next();
  });
  app.use('/api', blockPublicDemoMutations, requireTrustedMutationRequest, requireApiAuthentication, sourcesRouter, apiRouter);

  // OpenRouter OAuth PKCE popup callback (register both with and without trailing slash).
  app.get(['/auth/callback', '/auth/callback/'], (request, response) => {
    void handleOpenRouterOAuthCallback(request, response);
  });

  const clientDist = path.join(repositoryRoot, 'client', 'dist');
  if (fs.existsSync(clientDist)) {
    app.use(express.static(clientDist));
    app.get(/^(?!\/api|\/thumbnails|\/previews|\/auth\/callback).*/, (_request, response) => {
      response.sendFile(path.join(clientDist, 'index.html'));
    });
  }

  app.use((error: unknown, _request: express.Request, response: express.Response, next: express.NextFunction) => {
    if (response.headersSent) {
      next(error);
      return;
    }

    if (error instanceof Error && 'status' in error && error.status === 416) {
      response.status(416).end();
      return;
    }

    if (error instanceof ZodError) {
      const detail = error.issues
        .map((issue) => (issue.path.length > 0 ? `${issue.path.join('.')}: ${issue.message}` : issue.message))
        .join('; ');
      response.status(400).json({ message: detail || 'Invalid request parameters.' });
      return;
    }

    const message = error instanceof Error ? error.message : 'Unexpected server error';
    response.status(error instanceof Error && 'status' in error && error.status === 409 ? 409 : 400).json({ message });
  });

  return app;
}
