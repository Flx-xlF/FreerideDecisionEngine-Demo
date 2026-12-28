"""Pydantic schemas for normalized weather/snow/avalanche snapshots and verdicts."""

from datetime import date, datetime
from typing import Literal, Optional
from pydantic import BaseModel, Field


class HourlyForecast(BaseModel):
    time: list[str] = Field(default_factory=list)
    temperature_2m: list[Optional[float]] = Field(default_factory=list)
    freezing_level_height: list[Optional[float]] = Field(default_factory=list)
    precipitation: list[Optional[float]] = Field(default_factory=list)
    snowfall: list[Optional[float]] = Field(default_factory=list)
    rain: list[Optional[float]] = Field(default_factory=list)
    precipitation_probability: list[Optional[float]] = Field(default_factory=list)
    snow_depth: list[Optional[float]] = Field(default_factory=list)
    wind_speed_10m: list[Optional[float]] = Field(default_factory=list)
    wind_gusts_10m: list[Optional[float]] = Field(default_factory=list)
    wind_direction_10m: list[Optional[float]] = Field(default_factory=list)
    cloud_cover: list[Optional[float]] = Field(default_factory=list)
    cloud_cover_low: list[Optional[float]] = Field(default_factory=list)
    cloud_cover_mid: list[Optional[float]] = Field(default_factory=list)
    cloud_cover_high: list[Optional[float]] = Field(default_factory=list)
    visibility: list[Optional[float]] = Field(default_factory=list)
    sunshine_duration: list[Optional[float]] = Field(default_factory=list)


class OpenMeteoPointForecast(BaseModel):
    point_key: str
    name: str
    elevation_m: int
    model: str
    hourly: HourlyForecast


class MeteoSwissObservation(BaseModel):
    station_id: str
    station_name: str
    timestamp: str
    temperature_c: Optional[float] = None
    wind_speed_kmh: Optional[float] = None
    wind_gust_kmh: Optional[float] = None
    wind_direction_deg: Optional[float] = None
    sunshine_min: Optional[float] = None
    humidity_pct: Optional[float] = None
    pressure_qff_hpa: Optional[float] = None
    age_hours: Optional[float] = None
    is_stale: bool = False


class SLFProblemDetail(BaseModel):
    problem_type: str
    danger_rating: Optional[int] = None
    subdivision: Optional[str] = None
    elevation_bound: Optional[str] = None
    aspects: list[str] = Field(default_factory=list)
    comment: Optional[str] = None


class SLFAvalancheBulletin(BaseModel):
    region_id: Optional[str] = None
    region_name: Optional[str] = None
    danger_rating: Optional[int] = None
    subdivision: Optional[str] = None  # minus, neutral, plus
    elevation_bound: Optional[str] = None
    aspects: list[str] = Field(default_factory=list)
    problems: list[str] = Field(default_factory=list)
    problem_details: list[SLFProblemDetail] = Field(default_factory=list)
    danger_description: Optional[str] = None
    snowpack_stability: Optional[str] = None
    tendency: Optional[str] = None
    valid_from: Optional[str] = None
    valid_until: Optional[str] = None
    bulletin_url: str = "https://www.slf.ch"


class IMISStationReading(BaseModel):
    station_code: str
    station_name: str
    elevation_m: Optional[int] = None
    timestamp: Optional[str] = None
    snow_depth_cm: Optional[float] = None
    snow_depth_24h_delta_cm: Optional[float] = None
    air_temp_c: Optional[float] = None
    surface_temp_c: Optional[float] = None
    wind_speed_kmh: Optional[float] = None
    wind_gust_kmh: Optional[float] = None
    wind_direction_deg: Optional[float] = None
    humidity_pct: Optional[float] = None
    age_hours: Optional[float] = None
    is_stale: bool = False
    overnight_tss_min_c: Optional[float] = None
    overnight_ta_min_c: Optional[float] = None
    daytime_ta_max_c: Optional[float] = None
    daytime_tss_max_c: Optional[float] = None
    overnight_wind_max_kmh: Optional[float] = None
    overnight_dew_point_c: Optional[float] = None
    overnight_hoar_hours: Optional[float] = None
    overnight_max_ta_tss_grad_c: Optional[float] = None
    data_quality_note: Optional[str] = None


class LiftStatus(BaseModel):
    name: str
    status: str  # Open, Closed, Unknown
    is_critical: bool = False


class WebcamSnapshot(BaseModel):
    name: str
    elevation_m: Optional[int] = None
    url: str
    image_bytes: Optional[bytes] = None
    cid: Optional[str] = None


class TitlisLiveStatus(BaseModel):
    live_ticker: Optional[str] = None
    lifts: list[LiftStatus] = Field(default_factory=list)
    webcams: list[WebcamSnapshot] = Field(default_factory=list)
    source_url: str = "https://www.titlis.ch/en/live"


class BrunniLiveStatus(BaseModel):
    status_note: Optional[str] = None
    updated_at_text: Optional[str] = None
    updated_date: Optional[date] = None
    is_stale: Optional[bool] = None
    ristis_cablecar_open: Optional[bool] = None
    brunnihuette_chair_open: Optional[bool] = None
    valley_run_open: Optional[bool] = None
    open_lifts_summary: Optional[str] = None
    source_url: str = "https://brunni.ch/en/Info/open-today"


class SnowfallRollup(BaseModel):
    overnight_cm: float = 0.0
    ski_day_cm: float = 0.0
    h24_cm: float = 0.0
    h48_cm: float = 0.0
    h72_cm: float = 0.0
    h144_cm: float = 0.0


class ModelSpread(BaseModel):
    min_72h_cm: float = 0.0
    median_72h_cm: float = 0.0
    max_72h_cm: float = 0.0
    min_144h_cm: float = 0.0
    median_144h_cm: float = 0.0
    max_144h_cm: float = 0.0
    icon_72h_cm: Optional[float] = None
    ecmwf_72h_cm: Optional[float] = None
    gfs_72h_cm: Optional[float] = None
    ecmwf_144h_cm: Optional[float] = None
    gfs_144h_cm: Optional[float] = None
    confidence: Literal["High", "Medium", "Low"] = "Medium"


class AlpsPassComparison(BaseModel):
    resort_key: str
    resort_name: str
    elevation_m: int
    snow_72h_cm: float = 0.0
    snow_144h_cm: float = 0.0
    max_gust_72h_kmh: float = 0.0
    snow_delta_vs_engelberg_72h_cm: float = 0.0
    snow_delta_vs_engelberg_144h_cm: Optional[float] = None
    is_notably_better: bool = False
    reason: Optional[str] = None


class BluebirdCandidate(BaseModel):
    date: str
    prior_72h_snow_cm: float
    cloud_cover_pct: float
    sunshine_hours: float
    max_gust_kmh: float
    score: float


class ElevationBandSummary(BaseModel):
    band_key: str
    name: str
    elevation_m: int
    snow_24h_cm: float = 0.0
    rain_24h_mm: float = 0.0
    temp_min_c: Optional[float] = None
    temp_max_c: Optional[float] = None
    surface_label: str = "Dry / Cold Powder"
    visibility_class: Literal[
        "Whiteout / In Cloud", "Flat Light / Variable", "Good Contrast"
    ] = "Good Contrast"
    visibility_m: Optional[float] = None
    cloud_cover_pct: Optional[float] = None
    sunshine_hours: Optional[float] = None


class IntraDayWindow(BaseModel):
    window_label: str
    elevation_m: int
    station_name: str
    snow_cm: float = 0.0
    temp_c: Optional[float] = None
    max_gust_kmh: float = 0.0
    wind_direction_deg: Optional[float] = None
    visibility_class: Literal[
        "Whiteout / In Cloud", "Flat Light / Variable", "Good Contrast"
    ] = "Good Contrast"


class SurfacePhysicsSummary(BaseModel):
    overnight_refreeze_flag: str = "Unknown"
    surface_hoar_risk: Literal[
        "Low", "Elevated Surface Hoar Risk", "Pending (AM IMIS)", "Unknown"
    ] = "Low"
    refreeze_detail: str = ""
    hoar_detail: str = ""
    live_station_label: str = ""
    live_temp_c: Optional[float] = None
    live_wind_kmh: Optional[float] = None
    live_gust_kmh: Optional[float] = None
    live_is_fresh: bool = False
    meteoswiss_is_stale: bool = False
    telemetry_note: str = ""


class DailyOutlookRow(BaseModel):
    date: str
    weekday: str = ""
    is_weekend: bool = False
    is_holiday: bool = False
    snow_icon_cm: Optional[float] = None
    snow_ecmwf_cm: Optional[float] = None
    snow_gfs_cm: Optional[float] = None
    freezing_level_m: Optional[float] = None
    freezing_level_max_m: Optional[float] = None
    sunshine_hours: float = 0.0
    max_gust_kmh: float = 0.0
    truebsee_rain_mm: float = 0.0
    truebsee_rain_risk: bool = False


class EnsembleDay(BaseModel):
    date: str
    p25_cm: float = 0.0
    p50_cm: float = 0.0
    p75_cm: float = 0.0
    member_count: int = 0


class StormConfidence(BaseModel):
    h72_p25_cm: float = 0.0
    h72_p50_cm: float = 0.0
    h72_p75_cm: float = 0.0
    d4_6_p25_cm: float = 0.0
    d4_6_p50_cm: float = 0.0
    d4_6_p75_cm: float = 0.0
    h144_p25_cm: float = 0.0
    h144_p50_cm: float = 0.0
    h144_p75_cm: float = 0.0
    d7_10_p50_cm: float = 0.0
    d7_10_p75_cm: float = 0.0
    prob_72h_ge_15cm: float = 0.0
    prob_72h_ge_30cm: float = 0.0
    prob_d4_6_ge_20cm: float = 0.0
    prob_144h_ge_30cm: float = 0.0
    storm_signal: Literal["NONE", "MODEST", "SIGNIFICANT", "MAJOR"] = "NONE"
    peak_window: Optional[str] = None
    confidence_tier: Literal["HIGH", "MEDIUM", "LOW"] = "LOW"
    days: list[EnsembleDay] = Field(default_factory=list)


class SevenDayMemory(BaseModel):
    snowfall_7d_cm: float = 0.0
    temp_mean_c: Optional[float] = None
    temp_min_c: Optional[float] = None
    temp_max_c: Optional[float] = None
    max_gust_kmh: float = 0.0
    summary_label: str = "Mixed / transitional 7d base"


class AspectCondition(BaseModel):
    aspect: Literal["N", "E", "S", "W"]
    peak_gti_wm2: float = 0.0
    solar_load: str = "Low"
    wind_effect: str = "Sheltered"
    surface_outlook: str = "Cold / Preserved"


class WindLoadingSummary(BaseModel):
    dominant_wind_dir_deg: Optional[float] = None
    lee_sector: str = "N/A"
    transport_active: bool = False
    heavy_slab_risk: bool = False


class FoehnStatus(BaseModel):
    live_delta_hpa: Optional[float] = None
    live_stations: Optional[str] = None
    live_is_stale: bool = False
    forecast_peak_delta_hpa: Optional[float] = None
    forecast_min_delta_hpa: Optional[float] = None
    peak_day: Optional[str] = None
    stau_day: Optional[str] = None
    regime: str = "Neutral"
    summary: str = ""


class ValleySnowTelemetry(BaseModel):
    station_id: str = "ENG"
    elevation_m: int = 1036
    snow_depth_cm: Optional[float] = None
    snow_depth_change_24h_cm: Optional[float] = None
    temp_c: Optional[float] = None
    timestamp_utc: Optional[datetime] = None
    is_stale: bool = False


class SectorExposureSummary(BaseModel):
    snow_preservation_line: str
    sheltered_fallback_line: str
    ops_caution_line: Optional[str] = None
    valley_exit_note: Optional[str] = None


class AnalyticsSummary(BaseModel):
    truebsee_snow: SnowfallRollup = Field(default_factory=SnowfallRollup)
    stand_snow: SnowfallRollup = Field(default_factory=SnowfallRollup)
    snow_quality_flag: Literal[
        "Dry / Cold Powder",
        "Cold / Fresh Top-Up",
        "Cold / Dry (Chalk / Packed)",
        "Dense / Heavy Powder",
        "Heavy / Borderline",
        "Melt-Freeze / Crust",
        "Wind-Pressed / Variable",
        "Rain Crust Risk",
    ] = "Dry / Cold Powder"
    freezing_level_range_m: tuple[Optional[float], Optional[float]] = (None, None)
    wind_hold_risk: Literal["Low", "Moderate", "High"] = "Low"
    max_gust_kmh: float = 0.0
    live_wind_warning: Optional[str] = None
    dominant_wind_dir_deg: Optional[float] = None
    aspect_loading_note: str = ""
    model_spread: Optional[ModelSpread] = None
    bluebird_candidates: list[BluebirdCandidate] = Field(default_factory=list)
    alpspass: list[AlpsPassComparison] = Field(default_factory=list)
    daily_outlook: list[DailyOutlookRow] = Field(default_factory=list)
    elevation_matrix: list[ElevationBandSummary] = Field(default_factory=list)
    visibility_recommendation: str = ""
    intraday_windows: list[IntraDayWindow] = Field(default_factory=list)
    surface_physics: Optional[SurfacePhysicsSummary] = None
    storm_confidence: Optional[StormConfidence] = None
    seven_day_memory: Optional[SevenDayMemory] = None
    aspect_conditions: list[AspectCondition] = Field(default_factory=list)
    wind_loading: Optional[WindLoadingSummary] = None
    foehn_status: Optional[FoehnStatus] = None
    sector_exposure: Optional[SectorExposureSummary] = None
    slf_covers_target_date: Optional[bool] = None
    slf_validity_note: Optional[str] = None


class PTODay(BaseModel):
    date: str
    confidence: Literal["High", "Medium", "Low"]
    rationale: str


class TacticalVerdict(BaseModel):
    verdict: Literal["GO", "MARGINAL", "NO-GO"]
    headline: str
    executive_summary: list[str]
    webcam_assessment: str
    intraday_plan: str = ""
    terrain_and_touring_notes: str
    alpspass_recommendation: str
    field_report_summary: Optional[str] = None


class StrategicVerdict(BaseModel):
    verdict: Literal["BOOK PTO", "WATCH", "HOLD"]
    headline: str
    executive_summary: list[str]
    alpspass_recommendation: str
    best_pto_days: list[PTODay] = Field(default_factory=list)
    field_report_summary: Optional[str] = None


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    output_tokens: int = 0
    thoughts_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    estimated_cost_chf: float = 0.0
    model: str = ""


class GuideFieldReport(BaseModel):
    source_name: str = "engelberg.guide"
    title: str
    url: str
    report_date: date
    age_days: int
    excerpt: str
    post_report_weather_reset: bool = False
    weather_reset_reason: Optional[str] = None


class FreerideSnapshot(BaseModel):
    mode: Literal["tactical", "strategic"]
    generated_at: datetime
    target_date: Optional[date] = None
    is_evening_preview: bool = False
    forecasts: dict[str, OpenMeteoPointForecast] = Field(default_factory=dict)
    meteoswiss_titlis: Optional[MeteoSwissObservation] = None
    meteoswiss_lugano: Optional[MeteoSwissObservation] = None
    meteoswiss_north_foehn: Optional[MeteoSwissObservation] = None
    valley_snow: Optional[ValleySnowTelemetry] = None
    slf_bulletin: Optional[SLFAvalancheBulletin] = None
    imis_stations: list[IMISStationReading] = Field(default_factory=list)
    titlis_live: Optional[TitlisLiveStatus] = None
    brunni_live: Optional[BrunniLiveStatus] = None
    guide_report: Optional[GuideFieldReport] = None
    ensemble_snowfall_hourly: Optional[dict] = None
    stand_memory_hourly: Optional[HourlyForecast] = None
    aspect_gti_hourly: Optional[dict] = None
    foehn_forecast_hourly: Optional[dict] = None
    analytics: AnalyticsSummary = Field(default_factory=AnalyticsSummary)
    warnings: list[str] = Field(default_factory=list)
