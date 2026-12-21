FROM node:22.23.4-bookworm-slim

# Dependencies are installed with bun (bun.lock); the app itself runs on Node.
COPY --from=oven/bun:1 /usr/local/bin/bun /usr/local/bin/bun

RUN apt-get update \
  && apt-get install -y --no-install-recommends ffmpeg \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY package.json bun.lock ./
COPY client/package.json client/package.json
COPY server/package.json server/package.json
COPY docs/package.json docs/package.json

RUN bun install --frozen-lockfile

COPY . .

ENV NODE_ENV=production \
    SERVER_PORT=4141

RUN bun run build

EXPOSE 4141

CMD ["bun", "run", "start"]
