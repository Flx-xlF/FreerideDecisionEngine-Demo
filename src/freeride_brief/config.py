"""Configuration, coordinates, thresholds, and environment settings."""

from dataclasses import dataclass
from pydantic_settings import BaseSettings, SettingsConfigDict


@dataclass(frozen=True)
class GeoPoint:
    name: str
    lat: float
    lon: float
    elevation_m: int


ENGELBERG_POINTS: dict[str, GeoPoint] = {
    "village": GeoPoint("Engelberg Village", 46.8211, 8.4013, 1000),
    "truebsee": GeoPoint("Trübsee", 46.7945, 8.3930, 1800),
    "stand": GeoPoint("Stand", 46.7790, 8.4265, 2428),
    "titlis": GeoPoint("Titlis", 46.7720, 8.4375, 3020),
}

ALPSPASS_POINTS: dict[str, GeoPoint] = {
    "jungfrau": GeoPoint("Jungfrau Ski Region", 46.5770, 7.9730, 2300),
    "adelboden": GeoPoint("Adelboden-Lenk", 46.4530, 7.4930, 1950),
    "aletsch": GeoPoint("Aletsch Arena", 46.4140, 8.0790, 2650),
}

# Wind-hold thresholds (km/h gusts at Titlis / Stand)
WIND_HOLD_LOW_MAX_KMH = 45.0
WIND_HOLD_MODERATE_MAX_KMH = 65.0

# Rain / freezing level thresholds (meters)
FREEZING_LEVEL_COLD_MAX_M = 1500.0
FREEZING_LEVEL_BORDERLINE_MAX_M = 2000.0
RAIN_CRUST_ELEVATION_M = 1800.0

# Bluebird & AlpsPass thresholds
BLUEBIRD_MIN_PRIOR_SNOW_CM = 20.0
BLUEBIRD_MAX_CLOUD_COVER_PCT = 35.0
BLUEBIRD_MAX_GUST_KMH = 45.0
ALPSPASS_SNOW_DELTA_CM = 15.0

# Critical freeride lifts at Titlis
CRITICAL_LIFTS = [
    "Titlis Xpress",
    "Rotair",
    "Ice Flyer",
    "Jochpass",
    "Jochstock",
    "Laubersgrat",
]

TITLIS_ROUNDSHOT_WEBCAMS: list[tuple[str, int, str]] = [
    ("Titlis 3020m", 3020, "https://titlis.roundshot.com/cams/167/quarter"),
    ("Jochpass 2207m", 2207, "https://titlis.roundshot.com/cams/2065/quarter"),
    ("Trübsee 1800m", 1800, "https://titlis.roundshot.com/cams/2064/quarter"),
]

BACKTEST_SCORECARD_URL = (
    "https://github.com/Flx-xlF/engelberg-freeride-brief/blob/history/reports/latest_backtest.md"
)

DEEP_DIVE_LINKS = [
    ("Open-Meteo", "https://open-meteo.com/"),
    ("MeteoSwiss", "https://www.meteoswiss.admin.ch/"),
    ("SLF Avalanche Bulletin", "https://www.slf.ch/en/avalanche-bulletin-and-snow-situation.html"),
    ("SLF IMIS Stations", "https://www.slf.ch/en/avalanche-bulletin-and-snow-situation/measured-values.html"),
    ("Titlis Live", "https://www.titlis.ch/en/live"),
    ("Titlis Webcams", "https://titlis.roundshot.com/"),
    ("Brunni Live", "https://brunni.ch/en/Info/open-today"),
    ("Jungfrau Live", "https://www.jungfrau.ch/en-gb/live/"),
    ("Aletsch Arena Live", "https://www.aletscharena.ch/en/weather-webcams/"),
    ("Backtest Scorecard", BACKTEST_SCORECARD_URL),
]

# Approximate pricing per 1M tokens (USD) for cost logging
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-helium": (1.50, 7.50),
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3.6-flash": (0.75, 3.75),
    "gemini-3.5-flash": (0.30, 2.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-flash-lite-latest": (0.30, 2.50),
    "gemini-3.1-flash-lite": (0.25, 1.50),
}
USD_TO_CHF = 0.88

DEFAULT_GEMINI_MODEL_CASCADE = (
    "gemini-helium,gemini-4-hydrogen,gemini-3.6-flash,gemini-3.5-flash-lite,gemini-3.1-flash-lite"
)
DEFAULT_GUIDE_EXTRACTOR_MODELS = (
    "gemini-3.5-flash-lite,gemini-flash-lite-latest,gemini-3.1-flash-lite"
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = ""
    gemini_model: str = ""
    gemini_model_cascade: str = DEFAULT_GEMINI_MODEL_CASCADE
    guide_extractor_models: str = DEFAULT_GUIDE_EXTRACTOR_MODELS
    discord_webhook_url: str = ""
    discord_webhook_tactical_url: str = ""
    discord_webhook_strategic_url: str = ""
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 465
    smtp_user: str = ""
    smtp_password: str = ""
    email_from: str = ""
    email_to: str = ""
    http_timeout_s: float = 25.0
    gemini_timeout_s: float = 60.0

    def get_model_cascade(self) -> list[str]:
        """Return deduplicated ordered list of Gemini models to try."""
        cascade_str = self.gemini_model_cascade.strip() or DEFAULT_GEMINI_MODEL_CASCADE
        raw = [m.strip() for m in cascade_str.split(",") if m.strip()]
        if self.gemini_model and self.gemini_model.strip():
            raw.insert(0, self.gemini_model.strip())
        seen: set[str] = set()
        cascade: list[str] = []
        for m in raw:
            if m not in seen:
                seen.add(m)
                cascade.append(m)
        return cascade

    def get_guide_extractor_models(self) -> list[str]:
        """Return deduplicated ordered list of lite Gemini models for engelberg.guide extraction."""
        models_str = self.guide_extractor_models.strip() or DEFAULT_GUIDE_EXTRACTOR_MODELS
        raw = [m.strip() for m in models_str.split(",") if m.strip()]
        seen: set[str] = set()
        models: list[str] = []
        for m in raw:
            if m not in seen:
                seen.add(m)
                models.append(m)
        return models

    def get_discord_webhook_url(self, mode: str) -> str:
        """Resolve the Discord webhook URL for the given mode with fallback to DISCORD_WEBHOOK_URL."""
        if mode == "tactical":
            return self.discord_webhook_tactical_url.strip() or self.discord_webhook_url.strip()
        if mode == "strategic":
            return self.discord_webhook_strategic_url.strip() or self.discord_webhook_url.strip()
        if mode == "digest":
            return (
                self.discord_webhook_url.strip()
                or self.discord_webhook_strategic_url.strip()
                or self.discord_webhook_tactical_url.strip()
            )
        return self.discord_webhook_url.strip()


def get_settings() -> Settings:
    return Settings()
