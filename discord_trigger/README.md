# Freeride Brief Discord Trigger (Cloudflare Worker)

Lightweight, zero-runtime-dependency Cloudflare Worker that exposes `/brief` (triggering `tactical_morning.yml` and `strategic_evening.yml`) and `/outcome` (logging actual ski-day outcomes to the `history` branch for backtesting).

## Setup

### 1. Create the Discord Application
1. Go to the [Discord Developer Portal](https://discord.com/developers/applications) and create a new application.
2. Copy the **Application ID** and **Public Key** from **General Information**.
3. Go to **Bot** -> **Reset Token** and copy the **Bot Token**.
4. Go to **OAuth2** -> **URL Generator**, select the `applications.commands` scope, and open the generated URL to invite the app to your Discord server.

### 2. Create a Fine-Grained GitHub PAT
1. In GitHub **Settings** -> **Developer settings** -> **Personal access tokens** -> **Fine-grained tokens**, create a new token.
2. Set **Repository access** to **Only select repositories** and choose `<your-github-user>/<your-repo>` (e.g. `Flx-xlF/FreerideDecisionEngine-Demo`).
3. Under **Repository permissions**, grant **Actions: Read and write** (for `/brief`) and **Contents: Read and write** (for `/outcome` commits to the `history` branch).
4. Copy the generated token (`GITHUB_PAT`).

### 3. Configure Secrets and Deploy
From `discord_trigger/`:

```bash
npx wrangler secret put DISCORD_PUBLIC_KEY
npx wrangler secret put DISCORD_ALLOWED_USER_ID
npx wrangler secret put GITHUB_PAT
npm run deploy
```

> `DISCORD_ALLOWED_USER_ID` accepts a single Discord user ID or a comma-separated list of user IDs.

### 4. Wire Discord Interactions & Register `/brief`
1. Copy the deployed `*.workers.dev` URL from `npm run deploy`.
2. In the Discord Developer Portal -> **General Information**, paste it into **Interactions Endpoint URL** and save (Discord will send a signed `PING` to verify).
3. Register the `/brief` and `/outcome` slash commands (guild registration is instant; omit `DISCORD_GUILD_ID` for global registration):

```bash
DISCORD_APPLICATION_ID=... DISCORD_BOT_TOKEN=... DISCORD_GUILD_ID=... npm run register
```

### 5. Optional: Cloudflare Cron Triggers
GitHub Actions `on: schedule:` triggers are disabled in favor of manual `/brief` runs. If you ever want scheduled dispatches from Cloudflare instead:
1. Uncomment the `[triggers]` block in `wrangler.toml`:
   ```toml
   [triggers]
   crons = ["12 18 * * *", "12 9 * * *"]
   ```
2. Redeploy with `npm run deploy`.
