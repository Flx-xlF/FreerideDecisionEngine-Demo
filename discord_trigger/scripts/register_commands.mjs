const APPLICATION_ID = process.env.DISCORD_APPLICATION_ID;
const BOT_TOKEN = process.env.DISCORD_BOT_TOKEN;
const GUILD_ID = process.env.DISCORD_GUILD_ID;

if (!APPLICATION_ID || !BOT_TOKEN) {
  console.error("Missing required env vars: DISCORD_APPLICATION_ID and DISCORD_BOT_TOKEN");
  process.exit(1);
}

const commands = [
  {
    name: "brief",
    description: "Trigger a Freeride Decision Engine brief on demand",
    options: [
      {
        name: "mode",
        description: "Which brief workflow to run",
        type: 3, // STRING
        required: true,
        choices: [
          { name: "Tactical", value: "tactical" },
          { name: "Strategic", value: "strategic" },
        ],
      },
      {
        name: "target_date",
        description: "Target ski day for tactical brief",
        type: 3, // STRING
        required: false,
        choices: [
          { name: "Auto (tomorrow after 10:00)", value: "auto" },
          { name: "Today", value: "today" },
          { name: "Tomorrow", value: "tomorrow" },
        ],
      },
    ],
  },
  {
    name: "outcome",
    description: "Log the actual ski-day outcome for backtesting",
    options: [
      {
        name: "rating",
        description: "How was the ski day?",
        type: 3, // STRING
        required: true,
        choices: [
          { name: "Epic", value: "epic" },
          { name: "Good", value: "good" },
          { name: "OK", value: "ok" },
          { name: "Poor", value: "poor" },
          { name: "Skipped", value: "skip" },
        ],
      },
      {
        name: "date",
        description: "Ski date YYYY-MM-DD (defaults to today CET)",
        type: 3, // STRING
        required: false,
      },
      {
        name: "wind_hold",
        description: "Were critical lifts on wind hold?",
        type: 5, // BOOLEAN
        required: false,
      },
      {
        name: "visibility",
        description: "Observed visibility / contrast",
        type: 3, // STRING
        required: false,
        choices: [
          { name: "Bluebird", value: "bluebird" },
          { name: "Variable / Flat", value: "variable" },
          { name: "Whiteout", value: "whiteout" },
        ],
      },
      {
        name: "snow_quality",
        description: "Dominant snow surface",
        type: 3, // STRING
        required: false,
        choices: [
          { name: "Powder", value: "powder" },
          { name: "Packed / Chalk", value: "packed" },
          { name: "Heavy", value: "heavy" },
          { name: "Crust / Rain", value: "crust" },
        ],
      },
      {
        name: "note",
        description: "Optional short note",
        type: 3, // STRING
        required: false,
      },
    ],
  },
  {
    name: "scorecard",
    description: "View the latest Freeride Backtest Scorecard privately",
  },
];

const endpoint = GUILD_ID
  ? `https://discord.com/api/v10/applications/${APPLICATION_ID}/guilds/${GUILD_ID}/commands`
  : `https://discord.com/api/v10/applications/${APPLICATION_ID}/commands`;

const scope = GUILD_ID ? `guild ${GUILD_ID}` : "global";

for (const command of commands) {
  const response = await fetch(endpoint, {
    method: "POST",
    headers: {
      Authorization: `Bot ${BOT_TOKEN}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify(command),
  });

  if (!response.ok) {
    const errorText = await response.text();
    console.error(`Failed to register /${command.name} (${response.status}): ${errorText}`);
    process.exit(1);
  }

  const data = await response.json();
  console.log(`Registered /${data.name} (${data.id}) for ${scope}.`);
}
