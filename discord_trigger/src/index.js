const WORKFLOWS = {
  tactical: "tactical_morning.yml",
  strategic: "strategic_evening.yml",
};

const VALID_RATINGS = new Set(["epic", "good", "ok", "poor", "skip"]);
const VALID_VISIBILITY = new Set(["bluebird", "variable", "whiteout"]);
const VALID_SNOW_QUALITY = new Set(["powder", "packed", "heavy", "crust"]);
const DATE_RE = /^\d{4}-\d{2}-\d{2}$/;

const EPHEMERAL_FLAG = 64;

function jsonResponse(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function ephemeralMessage(content) {
  return jsonResponse({
    type: 4,
    data: {
      content,
      flags: EPHEMERAL_FLAG,
    },
  });
}

function ephemeralEmbed(embed) {
  return jsonResponse({
    type: 4,
    data: {
      embeds: [embed],
      flags: EPHEMERAL_FLAG,
    },
  });
}

function hexToUint8Array(hex) {
  if (typeof hex !== "string" || hex.length === 0 || hex.length % 2 !== 0 || !/^[0-9a-fA-F]+$/.test(hex)) {
    return null;
  }
  const bytes = new Uint8Array(hex.length / 2);
  for (let i = 0; i < bytes.length; i++) {
    bytes[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  }
  return bytes;
}

function utf8ToBase64(text) {
  const bytes = new TextEncoder().encode(text);
  let binary = "";
  for (let i = 0; i < bytes.length; i++) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary);
}

function zurichToday() {
  return new Intl.DateTimeFormat("en-CA", {
    timeZone: "Europe/Zurich",
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
  }).format(new Date());
}

function isValidIsoDate(dateStr) {
  if (typeof dateStr !== "string" || !DATE_RE.test(dateStr)) {
    return false;
  }
  const [y, m, d] = dateStr.split("-").map(Number);
  const dt = new Date(Date.UTC(y, m - 1, d));
  return dt.getUTCFullYear() === y && dt.getUTCMonth() === m - 1 && dt.getUTCDate() === d;
}

async function verifyDiscordSignature(request, bodyText, publicKeyHex) {
  const signatureHex = request.headers.get("X-Signature-Ed25519");
  const timestamp = request.headers.get("X-Signature-Timestamp");
  if (!signatureHex || !timestamp || !publicKeyHex) {
    return false;
  }

  const signature = hexToUint8Array(signatureHex);
  const publicKeyBytes = hexToUint8Array(publicKeyHex);
  if (!signature || !publicKeyBytes) {
    return false;
  }

  try {
    const key = await crypto.subtle.importKey(
      "raw",
      publicKeyBytes,
      { name: "Ed25519" },
      false,
      ["verify"]
    );
    const message = new TextEncoder().encode(timestamp + bodyText);
    return await crypto.subtle.verify("Ed25519", key, signature, message);
  } catch {
    return false;
  }
}

function isAuthorizedUser(interaction, allowedUsersRaw) {
  const userId = interaction.member?.user?.id ?? interaction.user?.id;
  if (!userId || !allowedUsersRaw) {
    return false;
  }
  const allowedIds = allowedUsersRaw
    .split(",")
    .map((id) => id.trim())
    .filter(Boolean);
  return allowedIds.includes(String(userId));
}

function getUserId(interaction) {
  return String(interaction.member?.user?.id ?? interaction.user?.id ?? "");
}

function getOption(interaction, name, fallback = undefined) {
  const options = interaction.data?.options ?? [];
  const found = options.find((opt) => opt.name === name);
  return found?.value ?? fallback;
}

function githubHeaders(env) {
  return {
    Authorization: `Bearer ${env.GITHUB_PAT}`,
    Accept: "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
    "User-Agent": "freeride-brief-discord-trigger",
    "Content-Type": "application/json",
  };
}

async function dispatchWorkflow(env, mode, targetDate = "auto") {
  const workflowFile = WORKFLOWS[mode];
  if (!workflowFile) {
    throw new Error(`Unsupported mode: ${mode}`);
  }

  const owner = env.GITHUB_OWNER;
  const repo = env.GITHUB_REPO;
  const ref = env.GITHUB_REF || "main";
  const url = `https://api.github.com/repos/${owner}/${repo}/actions/workflows/${workflowFile}/dispatches`;

  const payload =
    mode === "tactical"
      ? { ref, inputs: { target_date: targetDate } }
      : { ref };

  return fetch(url, {
    method: "POST",
    headers: githubHeaders(env),
    body: JSON.stringify(payload),
  });
}

async function saveManualOutcome(env, record) {
  const owner = env.GITHUB_OWNER;
  const repo = env.GITHUB_REPO;
  const branch = env.GITHUB_HISTORY_BRANCH || "history";
  const [year, month] = record.outcome_date.split("-");
  const filePath = `manual_outcomes/${year}/${month}/${record.outcome_date}.json`;
  const baseUrl = `https://api.github.com/repos/${owner}/${repo}/contents/${filePath}`;
  const headers = githubHeaders(env);

  let existingSha;
  const getRes = await fetch(`${baseUrl}?ref=${encodeURIComponent(branch)}`, {
    method: "GET",
    headers,
  });
  if (getRes.status === 200) {
    const existing = await getRes.json();
    existingSha = existing.sha;
  } else if (getRes.status !== 404) {
    return { ok: false, status: getRes.status, stage: "read" };
  }

  const contentText = JSON.stringify(record, null, 2) + "\n";
  const body = {
    message: `outcome(${record.outcome_date}): ${record.rating}`,
    content: utf8ToBase64(contentText),
    branch,
  };
  if (existingSha) {
    body.sha = existingSha;
  }

  const putRes = await fetch(baseUrl, {
    method: "PUT",
    headers,
    body: JSON.stringify(body),
  });
  if (putRes.status === 200 || putRes.status === 201) {
    return { ok: true, status: putRes.status, filePath, branch, updated: Boolean(existingSha) };
  }
  return { ok: false, status: putRes.status, stage: "write", branch };
}

async function fetchBacktestScorecard(env) {
  const owner = env.GITHUB_OWNER;
  const repo = env.GITHUB_REPO;
  const branch = env.GITHUB_HISTORY_BRANCH || "history";
  const filePath = "reports/latest_backtest.md";
  const url = `https://api.github.com/repos/${owner}/${repo}/contents/${filePath}?ref=${encodeURIComponent(branch)}`;

  const res = await fetch(url, {
    method: "GET",
    headers: {
      Authorization: `Bearer ${env.GITHUB_PAT}`,
      Accept: "application/vnd.github.raw+json",
      "X-GitHub-Api-Version": "2022-11-28",
      "User-Agent": "freeride-brief-discord-trigger",
    },
  });

  if (res.status === 200) {
    return { ok: true, markdown: await res.text(), branch, filePath };
  }
  return { ok: false, status: res.status, branch, filePath };
}

function buildScorecardEmbed(markdown, branch) {
  let body = String(markdown ?? "").replace(/\r\n/g, "\n").trim();

  // Strip leading H1 report title since the embed title replaces it.
  body = body.replace(/^#\s+Freeride Brief Backtest Report\s*\n*/i, "");

  // Extract optional Generated: `...` metadata line into the embed footer.
  let generatedAt = null;
  const generatedMatch = body.match(/^Generated:\s*`?([^`\n]+)`?\s*$/m);
  if (generatedMatch) {
    generatedAt = generatedMatch[1].trim();
    body = body.replace(/^Generated:\s*`?[^`\n]+`?\s*\n?/m, "");
  }

  let description = body.trim();
  const MAX_DESC_LEN = 3950;
  const TRUNC_SUFFIX = "\n… _(truncated)_";
  if (description.length > MAX_DESC_LEN) {
    const cutoff = MAX_DESC_LEN - TRUNC_SUFFIX.length;
    const slice = description.slice(0, cutoff);
    const lastNewline = slice.lastIndexOf("\n");
    const head = lastNewline > 0 ? slice.slice(0, lastNewline) : slice;
    description = `${head}${TRUNC_SUFFIX}`;
  }

  return {
    title: "📊 Freeride Backtest Scorecard",
    color: 0x1d4ed8,
    description: description || "_Scorecard is currently empty._",
    footer: {
      text: generatedAt
        ? `${branch}:reports/latest_backtest.md · Generated ${generatedAt}`
        : `${branch}:reports/latest_backtest.md`,
    },
  };
}

export default {
  async fetch(request, env) {
    if (request.method !== "POST") {
      return new Response("Method Not Allowed", { status: 405 });
    }

    const bodyText = await request.text();
    const isValid = await verifyDiscordSignature(request, bodyText, env.DISCORD_PUBLIC_KEY);
    if (!isValid) {
      return new Response("Invalid request signature", { status: 401 });
    }

    let interaction;
    try {
      interaction = JSON.parse(bodyText);
    } catch {
      return new Response("Bad Request", { status: 400 });
    }

    if (interaction.type === 1) {
      return jsonResponse({ type: 1 });
    }

    if (interaction.type === 2 && interaction.data?.name === "brief") {
      if (!isAuthorizedUser(interaction, env.DISCORD_ALLOWED_USER_ID)) {
        return ephemeralMessage("Unauthorized.");
      }

      const mode = getOption(interaction, "mode");
      if (mode !== "tactical" && mode !== "strategic") {
        return ephemeralMessage("Invalid mode. Choose `tactical` or `strategic`.");
      }

      const targetDate = getOption(interaction, "target_date", "auto");
      const ghResponse = await dispatchWorkflow(env, mode, targetDate);

      if (ghResponse.status === 204) {
        const targetSuffix = mode === "tactical" ? ` (target: ${targetDate})` : "";
        return ephemeralMessage(
          `✅ Triggered **${mode}** brief${targetSuffix} — watch this channel in ~45s.`
        );
      }

      return ephemeralMessage(
        `❌ GitHub Actions dispatch failed (HTTP ${ghResponse.status}).`
      );
    }

    if (interaction.type === 2 && interaction.data?.name === "outcome") {
      if (!isAuthorizedUser(interaction, env.DISCORD_ALLOWED_USER_ID)) {
        return ephemeralMessage("Unauthorized.");
      }

      const rating = getOption(interaction, "rating");
      if (!VALID_RATINGS.has(rating)) {
        return ephemeralMessage("Invalid rating. Choose `epic`, `good`, `ok`, `poor`, or `skip`.");
      }

      const outcomeDate = getOption(interaction, "date", zurichToday());
      if (!isValidIsoDate(outcomeDate)) {
        return ephemeralMessage("Invalid date. Use `YYYY-MM-DD` (e.g. `2026-12-21`).");
      }

      const visibility = getOption(interaction, "visibility", null);
      if (visibility !== null && !VALID_VISIBILITY.has(visibility)) {
        return ephemeralMessage("Invalid visibility. Choose `bluebird`, `variable`, or `whiteout`.");
      }

      const snowQuality = getOption(interaction, "snow_quality", null);
      if (snowQuality !== null && !VALID_SNOW_QUALITY.has(snowQuality)) {
        return ephemeralMessage("Invalid snow quality. Choose `powder`, `packed`, `heavy`, or `crust`.");
      }

      const windHold = getOption(interaction, "wind_hold", null);
      const rawNote = getOption(interaction, "note", null);
      const note = typeof rawNote === "string" && rawNote.trim() ? rawNote.trim().slice(0, 500) : null;

      const record = {
        outcome_date: outcomeDate,
        logged_at: new Date().toISOString(),
        user_id: getUserId(interaction),
        rating,
        wind_hold: typeof windHold === "boolean" ? windHold : null,
        visibility,
        snow_quality: snowQuality,
        note,
      };

      const result = await saveManualOutcome(env, record);
      if (result.ok) {
        const action = result.updated ? "Updated" : "Logged";
        const extras = [
          record.wind_hold === true ? "wind-hold" : null,
          record.visibility,
          record.snow_quality,
        ]
          .filter(Boolean)
          .join(", ");
        const extraSuffix = extras ? ` (${extras})` : "";
        return ephemeralMessage(
          `✅ ${action} outcome for **${outcomeDate}**: **${rating}**${extraSuffix} → \`${result.branch}:${result.filePath}\`.`
        );
      }

      return ephemeralMessage(
        `❌ Failed to save outcome (${result.stage} HTTP ${result.status}). Ensure \`history\` branch exists and PAT has Contents: Read & write.`
      );
    }

    if (interaction.type === 2 && interaction.data?.name === "scorecard") {
      if (!isAuthorizedUser(interaction, env.DISCORD_ALLOWED_USER_ID)) {
        return ephemeralMessage("Unauthorized.");
      }

      const result = await fetchBacktestScorecard(env);
      if (result.ok) {
        return ephemeralEmbed(buildScorecardEmbed(result.markdown, result.branch));
      }
      if (result.status === 404) {
        return ephemeralMessage(
          `ℹ️ No scorecard found yet at \`${result.branch}:${result.filePath}\`. Run Outcome Collector first.`
        );
      }
      return ephemeralMessage(
        `❌ Failed to fetch scorecard (HTTP ${result.status}). Ensure \`${result.branch}\` branch exists and PAT has Contents: Read.`
      );
    }

    return new Response("Unhandled interaction type", { status: 400 });
  },

  async scheduled(event, env, ctx) {
    let task;
    if (event.cron === "12 18 * * *") {
      task = dispatchWorkflow(env, "tactical", "auto");
    } else if (event.cron === "12 9 * * *") {
      task = dispatchWorkflow(env, "strategic");
    }

    if (task && ctx && typeof ctx.waitUntil === "function") {
      ctx.waitUntil(task);
    }
    return task;
  },
};
