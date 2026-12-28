import test from "node:test";
import assert from "node:assert/strict";
import worker from "../src/index.js";

function toHex(buffer) {
  return Array.from(new Uint8Array(buffer))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

async function createSigningFixture() {
  const keyPair = await crypto.subtle.generateKey("Ed25519", true, ["sign", "verify"]);
  const rawPublicKey = await crypto.subtle.exportKey("raw", keyPair.publicKey);
  return {
    privateKey: keyPair.privateKey,
    publicKeyHex: toHex(rawPublicKey),
  };
}

async function makeSignedRequest(bodyObj, signingFixture, { timestamp = "1700000000", signatureOverride = null } = {}) {
  const bodyText = JSON.stringify(bodyObj);
  let signatureHex = signatureOverride;
  if (!signatureHex) {
    const message = new TextEncoder().encode(timestamp + bodyText);
    const sigBuffer = await crypto.subtle.sign("Ed25519", signingFixture.privateKey, message);
    signatureHex = toHex(sigBuffer);
  }

  return new Request("https://freeride-brief-trigger.example.workers.dev/", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Signature-Ed25519": signatureHex,
      "X-Signature-Timestamp": timestamp,
    },
    body: bodyText,
  });
}

function makeEnv(publicKeyHex, overrides = {}) {
  return {
    DISCORD_PUBLIC_KEY: publicKeyHex,
    DISCORD_ALLOWED_USER_ID: "111222333,444555666",
    GITHUB_PAT: "ghp_super_secret_token_value",
    GITHUB_OWNER: "Flx-xlF",
    GITHUB_REPO: "engelberg-freeride-brief",
    GITHUB_REF: "main",
    ...overrides,
  };
}

test("1. Missing or invalid Ed25519 signature returns 401", async () => {
  const fixture = await createSigningFixture();
  const env = makeEnv(fixture.publicKeyHex);

  const unsignedReq = new Request("https://freeride-brief-trigger.example.workers.dev/", {
    method: "POST",
    body: JSON.stringify({ type: 1 }),
  });
  const resMissing = await worker.fetch(unsignedReq, env);
  assert.equal(resMissing.status, 401);

  const badSigReq = await makeSignedRequest({ type: 1 }, fixture, {
    signatureOverride: "00".repeat(64),
  });
  const resInvalid = await worker.fetch(badSigReq, env);
  assert.equal(resInvalid.status, 401);
});

test("2. Validly signed PING (type: 1) returns { type: 1 } (200)", async () => {
  const fixture = await createSigningFixture();
  const env = makeEnv(fixture.publicKeyHex);
  const req = await makeSignedRequest({ type: 1 }, fixture);

  const res = await worker.fetch(req, env);
  assert.equal(res.status, 200);
  assert.deepEqual(await res.json(), { type: 1 });
});

test("3. Unauthorized user returns ephemeral Unauthorized. and makes 0 GitHub API calls", async (t) => {
  const fixture = await createSigningFixture();
  const env = makeEnv(fixture.publicKeyHex);
  const originalFetch = globalThis.fetch;
  let fetchCalls = 0;
  globalThis.fetch = async () => {
    fetchCalls += 1;
    return new Response(null, { status: 204 });
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const req = await makeSignedRequest(
    {
      type: 2,
      member: { user: { id: "999999999" } },
      data: {
        name: "brief",
        options: [{ name: "mode", value: "tactical" }],
      },
    },
    fixture
  );

  const res = await worker.fetch(req, env);
  assert.equal(res.status, 200);
  const json = await res.json();
  assert.equal(json.type, 4);
  assert.equal(json.data.flags, 64);
  assert.equal(json.data.content, "Unauthorized.");
  assert.equal(fetchCalls, 0);
});

test("4. Authorized /brief mode:tactical target_date:today dispatches tactical_morning.yml", async (t) => {
  const fixture = await createSigningFixture();
  const env = makeEnv(fixture.publicKeyHex);
  const originalFetch = globalThis.fetch;
  const captured = [];
  globalThis.fetch = async (url, init) => {
    captured.push({ url, init });
    return new Response(null, { status: 204 });
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const req = await makeSignedRequest(
    {
      type: 2,
      user: { id: "444555666" },
      data: {
        name: "brief",
        options: [
          { name: "mode", value: "tactical" },
          { name: "target_date", value: "today" },
        ],
      },
    },
    fixture
  );

  const res = await worker.fetch(req, env);
  assert.equal(res.status, 200);
  const json = await res.json();
  assert.equal(json.type, 4);
  assert.equal(json.data.flags, 64);
  assert.equal(
    json.data.content,
    "✅ Triggered **tactical** brief (target: today) — watch this channel in ~45s."
  );

  assert.equal(captured.length, 1);
  assert.equal(
    captured[0].url,
    "https://api.github.com/repos/Flx-xlF/engelberg-freeride-brief/actions/workflows/tactical_morning.yml/dispatches"
  );
  assert.equal(captured[0].init.method, "POST");
  assert.deepEqual(JSON.parse(captured[0].init.body), {
    ref: "main",
    inputs: { target_date: "today" },
  });
});

test("5. Authorized /brief mode:strategic dispatches strategic_evening.yml without target_date", async (t) => {
  const fixture = await createSigningFixture();
  const env = makeEnv(fixture.publicKeyHex);
  const originalFetch = globalThis.fetch;
  const captured = [];
  globalThis.fetch = async (url, init) => {
    captured.push({ url, init });
    return new Response(null, { status: 204 });
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const req = await makeSignedRequest(
    {
      type: 2,
      member: { user: { id: "111222333" } },
      data: {
        name: "brief",
        options: [{ name: "mode", value: "strategic" }],
      },
    },
    fixture
  );

  const res = await worker.fetch(req, env);
  assert.equal(res.status, 200);
  const json = await res.json();
  assert.equal(json.type, 4);
  assert.equal(json.data.flags, 64);
  assert.equal(
    json.data.content,
    "✅ Triggered **strategic** brief — watch this channel in ~45s."
  );

  assert.equal(captured.length, 1);
  assert.equal(
    captured[0].url,
    "https://api.github.com/repos/Flx-xlF/engelberg-freeride-brief/actions/workflows/strategic_evening.yml/dispatches"
  );
  assert.deepEqual(JSON.parse(captured[0].init.body), { ref: "main" });
});

test("6. GitHub non-204 error returns ephemeral error with status code and never leaks GITHUB_PAT", async (t) => {
  const fixture = await createSigningFixture();
  const env = makeEnv(fixture.publicKeyHex);
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () => new Response("Forbidden", { status: 403 });
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const req = await makeSignedRequest(
    {
      type: 2,
      member: { user: { id: "111222333" } },
      data: {
        name: "brief",
        options: [{ name: "mode", value: "strategic" }],
      },
    },
    fixture
  );

  const res = await worker.fetch(req, env);
  assert.equal(res.status, 200);
  const json = await res.json();
  assert.equal(json.type, 4);
  assert.equal(json.data.flags, 64);
  assert.match(json.data.content, /403/);
  assert.equal(json.data.content.includes(env.GITHUB_PAT), false);
});

test("7. scheduled() dispatches Tactical on 12 18 * * * and Strategic on 12 9 * * *", async (t) => {
  const env = makeEnv("00".repeat(32));
  const originalFetch = globalThis.fetch;
  const captured = [];
  globalThis.fetch = async (url, init) => {
    captured.push({ url, init });
    return new Response(null, { status: 204 });
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const waitUntilPromises = [];
  const ctx = { waitUntil: (p) => waitUntilPromises.push(p) };

  await worker.scheduled({ cron: "12 18 * * *" }, env, ctx);
  await worker.scheduled({ cron: "12 9 * * *" }, env, ctx);
  await Promise.all(waitUntilPromises);

  assert.equal(captured.length, 2);
  assert.equal(
    captured[0].url,
    "https://api.github.com/repos/Flx-xlF/engelberg-freeride-brief/actions/workflows/tactical_morning.yml/dispatches"
  );
  assert.deepEqual(JSON.parse(captured[0].init.body), {
    ref: "main",
    inputs: { target_date: "auto" },
  });

  assert.equal(
    captured[1].url,
    "https://api.github.com/repos/Flx-xlF/engelberg-freeride-brief/actions/workflows/strategic_evening.yml/dispatches"
  );
  assert.deepEqual(JSON.parse(captured[1].init.body), { ref: "main" });
});

test("8. Authorized /outcome creates manual_outcomes JSON on history branch when file does not exist", async (t) => {
  const fixture = await createSigningFixture();
  const env = makeEnv(fixture.publicKeyHex);
  const originalFetch = globalThis.fetch;
  const captured = [];
  globalThis.fetch = async (url, init) => {
    captured.push({ url, init });
    if (init.method === "GET") {
      return new Response("Not Found", { status: 404 });
    }
    return new Response(JSON.stringify({ content: { path: "ok" } }), { status: 201 });
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const req = await makeSignedRequest(
    {
      type: 2,
      member: { user: { id: "111222333" } },
      data: {
        name: "outcome",
        options: [
          { name: "rating", value: "epic" },
          { name: "date", value: "2026-12-21" },
          { name: "wind_hold", value: false },
          { name: "visibility", value: "bluebird" },
          { name: "snow_quality", value: "powder" },
          { name: "note", value: "Best Laub lap" },
        ],
      },
    },
    fixture
  );

  const res = await worker.fetch(req, env);
  assert.equal(res.status, 200);
  const json = await res.json();
  assert.equal(json.type, 4);
  assert.equal(json.data.flags, 64);
  assert.match(json.data.content, /Logged outcome for \*\*2026-12-21\*\*: \*\*epic\*\*/);

  assert.equal(captured.length, 2);
  assert.equal(
    captured[0].url,
    "https://api.github.com/repos/Flx-xlF/engelberg-freeride-brief/contents/manual_outcomes/2026/12/2026-12-21.json?ref=history"
  );
  assert.equal(captured[1].init.method, "PUT");
  const putBody = JSON.parse(captured[1].init.body);
  assert.equal(putBody.branch, "history");
  assert.equal(putBody.sha, undefined);
  const decoded = JSON.parse(atob(putBody.content));
  assert.equal(decoded.rating, "epic");
  assert.equal(decoded.wind_hold, false);
  assert.equal(decoded.visibility, "bluebird");
  assert.equal(decoded.snow_quality, "powder");
  assert.equal(decoded.note, "Best Laub lap");
});

test("9. Authorized /outcome updates existing file using sha", async (t) => {
  const fixture = await createSigningFixture();
  const env = makeEnv(fixture.publicKeyHex);
  const originalFetch = globalThis.fetch;
  const captured = [];
  globalThis.fetch = async (url, init) => {
    captured.push({ url, init });
    if (init.method === "GET") {
      return new Response(JSON.stringify({ sha: "abc123sha" }), { status: 200 });
    }
    return new Response(JSON.stringify({ content: { path: "ok" } }), { status: 200 });
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const req = await makeSignedRequest(
    {
      type: 2,
      user: { id: "444555666" },
      data: {
        name: "outcome",
        options: [
          { name: "rating", value: "good" },
          { name: "date", value: "2026-12-21" },
        ],
      },
    },
    fixture
  );

  const res = await worker.fetch(req, env);
  const json = await res.json();
  assert.match(json.data.content, /Updated outcome for \*\*2026-12-21\*\*/);
  const putBody = JSON.parse(captured[1].init.body);
  assert.equal(putBody.sha, "abc123sha");
});

test("10. /outcome rejects invalid date and unauthorized user with 0 GitHub API calls", async (t) => {
  const fixture = await createSigningFixture();
  const env = makeEnv(fixture.publicKeyHex);
  const originalFetch = globalThis.fetch;
  let fetchCalls = 0;
  globalThis.fetch = async () => {
    fetchCalls += 1;
    return new Response(null, { status: 200 });
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const badDateReq = await makeSignedRequest(
    {
      type: 2,
      member: { user: { id: "111222333" } },
      data: {
        name: "outcome",
        options: [
          { name: "rating", value: "ok" },
          { name: "date", value: "2026-02-31" },
        ],
      },
    },
    fixture
  );
  const badDateJson = await (await worker.fetch(badDateReq, env)).json();
  assert.match(badDateJson.data.content, /Invalid date/);

  const unauthReq = await makeSignedRequest(
    {
      type: 2,
      member: { user: { id: "999999999" } },
      data: {
        name: "outcome",
        options: [{ name: "rating", value: "ok" }],
      },
    },
    fixture
  );
  const unauthJson = await (await worker.fetch(unauthReq, env)).json();
  assert.equal(unauthJson.data.content, "Unauthorized.");
  assert.equal(fetchCalls, 0);
});

test("11. /outcome GitHub error surfaces status and never leaks GITHUB_PAT", async (t) => {
  const fixture = await createSigningFixture();
  const env = makeEnv(fixture.publicKeyHex);
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () => new Response("Not Found", { status: 404 });
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  // First GET returns 404, second PUT returns 404 (e.g. missing history branch)
  const req = await makeSignedRequest(
    {
      type: 2,
      member: { user: { id: "111222333" } },
      data: {
        name: "outcome",
        options: [
          { name: "rating", value: "poor" },
          { name: "date", value: "2026-12-21" },
        ],
      },
    },
    fixture
  );
  const json = await (await worker.fetch(req, env)).json();
  assert.match(json.data.content, /404/);
  assert.equal(json.data.content.includes(env.GITHUB_PAT), false);
});

test("12. Authorized /scorecard fetches raw markdown, strips H1, keeps UTF-8, and moves Generated timestamp to footer", async (t) => {
  const fixture = await createSigningFixture();
  const env = makeEnv(fixture.publicKeyHex);
  const originalFetch = globalThis.fetch;
  const captured = [];
  const sampleMd = [
    "# Freeride Brief Backtest Report",
    "Generated: `2026-12-22T09:00:00Z`",
    "",
    "## Summary",
    "- **Trübsee** sector hit rate: 88%",
    "- Brier score: 0.14",
  ].join("\r\n");

  globalThis.fetch = async (url, init) => {
    captured.push({ url, init });
    return new Response(sampleMd, { status: 200 });
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const req = await makeSignedRequest(
    {
      type: 2,
      member: { user: { id: "111222333" } },
      data: { name: "scorecard" },
    },
    fixture
  );

  const res = await worker.fetch(req, env);
  assert.equal(res.status, 200);
  const json = await res.json();
  assert.equal(json.type, 4);
  assert.equal(json.data.flags, 64);
  assert.equal(json.data.embeds.length, 1);

  const embed = json.data.embeds[0];
  assert.equal(embed.title, "📊 Freeride Backtest Scorecard");
  assert.equal(embed.color, 0x1d4ed8);
  assert.equal(embed.description.includes("# Freeride Brief Backtest Report"), false);
  assert.equal(embed.description.includes("Generated:"), false);
  assert.match(embed.description, /Trübsee/);
  assert.equal(
    embed.footer.text,
    "history:reports/latest_backtest.md · Generated 2026-12-22T09:00:00Z"
  );

  assert.equal(captured.length, 1);
  assert.equal(
    captured[0].url,
    "https://api.github.com/repos/Flx-xlF/engelberg-freeride-brief/contents/reports/latest_backtest.md?ref=history"
  );
  assert.equal(captured[0].init.method, "GET");
  assert.equal(captured[0].init.headers.Accept, "application/vnd.github.raw+json");
});

test("13. /scorecard safely truncates markdown longer than 5,000 characters", async (t) => {
  const fixture = await createSigningFixture();
  const env = makeEnv(fixture.publicKeyHex);
  const originalFetch = globalThis.fetch;
  const lines = ["# Freeride Brief Backtest Report", "Generated: `2026-12-22T09:00:00Z`", ""];
  for (let i = 0; i < 120; i++) {
    lines.push(`- Row ${i}: Engelberg Titlis calibration entry with extra detail text`);
  }
  const longMd = lines.join("\n");
  assert.ok(longMd.length > 5000);

  globalThis.fetch = async () => new Response(longMd, { status: 200 });
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const req = await makeSignedRequest(
    {
      type: 2,
      user: { id: "444555666" },
      data: { name: "scorecard" },
    },
    fixture
  );

  const json = await (await worker.fetch(req, env)).json();
  const embed = json.data.embeds[0];
  assert.ok(embed.description.length <= 4096);
  assert.ok(embed.description.endsWith("… _(truncated)_"));
});

test("14. Unauthorized /scorecard returns ephemeral Unauthorized. with 0 GitHub API calls", async (t) => {
  const fixture = await createSigningFixture();
  const env = makeEnv(fixture.publicKeyHex);
  const originalFetch = globalThis.fetch;
  let fetchCalls = 0;
  globalThis.fetch = async () => {
    fetchCalls += 1;
    return new Response("ok", { status: 200 });
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const req = await makeSignedRequest(
    {
      type: 2,
      member: { user: { id: "999999999" } },
      data: { name: "scorecard" },
    },
    fixture
  );

  const json = await (await worker.fetch(req, env)).json();
  assert.equal(json.type, 4);
  assert.equal(json.data.flags, 64);
  assert.equal(json.data.content, "Unauthorized.");
  assert.equal(fetchCalls, 0);
});

test("15. /scorecard handles 404 and 403 errors ephemerally without leaking GITHUB_PAT", async (t) => {
  const fixture = await createSigningFixture();
  const env = makeEnv(fixture.publicKeyHex);
  const originalFetch = globalThis.fetch;
  let statusToReturn = 404;
  globalThis.fetch = async () => new Response("err", { status: statusToReturn });
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const req404 = await makeSignedRequest(
    {
      type: 2,
      member: { user: { id: "111222333" } },
      data: { name: "scorecard" },
    },
    fixture
  );
  const json404 = await (await worker.fetch(req404, env)).json();
  assert.equal(json404.type, 4);
  assert.equal(json404.data.flags, 64);
  assert.match(json404.data.content, /No scorecard found yet/);
  assert.match(json404.data.content, /history:reports\/latest_backtest\.md/);

  statusToReturn = 403;
  const req403 = await makeSignedRequest(
    {
      type: 2,
      member: { user: { id: "111222333" } },
      data: { name: "scorecard" },
    },
    fixture
  );
  const json403 = await (await worker.fetch(req403, env)).json();
  assert.equal(json403.type, 4);
  assert.equal(json403.data.flags, 64);
  assert.match(json403.data.content, /403/);
  assert.equal(json403.data.content.includes(env.GITHUB_PAT), false);
});
