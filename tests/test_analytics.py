"""Unit tests for deterministic freeride analytics."""

from datetime import datetime
from freeride_brief.analytics import compute_analytics
from freeride_brief.models import HourlyForecast, OpenMeteoPointForecast


def _make_forecast(
    point_key: str,
    model: str,
    hours: int = 72,
    snow_per_h: float = 0.5,
    fz_level: float = 1200.0,
    gust: float = 30.0,
    wind_dir: float = 300.0,
    rain_per_h: float = 0.0,
) -> OpenMeteoPointForecast:
    times = [f"2026-12-16T{h % 24:02d}:00" for h in range(hours)]
    return OpenMeteoPointForecast(
        point_key=point_key,
        name=point_key,
        elevation_m=2428,
        model=model,
        hourly=HourlyForecast(
            time=times,
            snowfall=[snow_per_h] * hours,
            freezing_level_height=[fz_level] * hours,
            wind_gusts_10m=[gust] * hours,
            wind_direction_10m=[wind_dir] * hours,
            rain=[rain_per_h] * hours,
            cloud_cover=[20.0] * hours,
            sunshine_duration=[1800.0] * hours,
        ),
    )


def test_tactical_analytics_powder_and_low_wind():
    forecasts = {
        "truebsee_icon_ch1": _make_forecast("truebsee", "meteoswiss_icon_ch1", 36, snow_per_h=1.0, fz_level=1200.0, gust=30.0),
        "stand_icon_ch1": _make_forecast("stand", "meteoswiss_icon_ch1", 36, snow_per_h=1.5, fz_level=1200.0, gust=35.0),
        "alpspass_aletsch": _make_forecast("aletsch", "meteoswiss_icon_ch2", 72, snow_per_h=1.0, gust=25.0),
    }
    summary = compute_analytics("tactical", forecasts, now=datetime(2026, 12, 16, 6, 15))
    assert summary.snow_quality_flag == "Dry / Cold Powder"
    assert summary.wind_hold_risk == "Low"
    assert summary.truebsee_snow.h24_cm == 24.0
    assert summary.stand_snow.h24_cm == 36.0


def test_rain_crust_and_high_wind_hold():
    forecasts = {
        "truebsee_icon_ch1": _make_forecast("truebsee", "meteoswiss_icon_ch1", 36, snow_per_h=0.0, fz_level=2100.0, rain_per_h=1.0),
        "stand_icon_ch1": _make_forecast("stand", "meteoswiss_icon_ch1", 36, snow_per_h=0.5, fz_level=2100.0, gust=75.0),
    }
    summary = compute_analytics("tactical", forecasts, now=datetime(2026, 12, 16, 6, 15))
    assert summary.snow_quality_flag == "Rain Crust Risk"
    assert summary.wind_hold_risk == "High"
    assert summary.max_gust_kmh == 75.0


def test_warm_melt_freeze_zero_snow_returns_melt_freeze_crust():
    forecasts = {
        "truebsee_icon_ch1": _make_forecast("truebsee", "meteoswiss_icon_ch1", 36, snow_per_h=0.0, fz_level=2500.0, gust=20.0),
        "stand_icon_ch1": _make_forecast("stand", "meteoswiss_icon_ch1", 36, snow_per_h=0.0, fz_level=2500.0, gust=25.0),
    }
    summary = compute_analytics("tactical", forecasts, now=datetime(2026, 12, 16, 6, 15))
    assert summary.snow_quality_flag == "Melt-Freeze / Crust"


def test_wave1_3band_matrix_intraday_and_stale_fallback():
    from datetime import datetime
    from datetime import timedelta
    from freeride_brief.analytics import compute_analytics
    from freeride_brief.models import (
        HourlyForecast,
        IMISStationReading,
        MeteoSwissObservation,
        OpenMeteoPointForecast,
    )

    times = [f"2026-12-16T{h:02d}:00" for h in range(24)]
    tb_h = HourlyForecast(
        time=times,
        temperature_2m=[2.0] * 24,
        freezing_level_height=[2100.0] * 24,
        snowfall=[0.0] * 24,
        rain=[0.5] * 24,
        wind_gusts_10m=[25.0] * 24,
        wind_direction_10m=[270.0] * 24,
        cloud_cover_low=[20.0] * 24,
        cloud_cover_mid=[20.0] * 24,
        visibility=[10000.0] * 24,
    )
    st_h = HourlyForecast(
        time=times,
        temperature_2m=[-4.0] * 24,
        freezing_level_height=[2100.0] * 24,
        snowfall=[0.5 if 8 <= h < 12 else 0.0 for h in range(24)],
        rain=[0.0] * 24,
        wind_gusts_10m=[30.0 if h < 12 else 65.0 for h in range(24)],
        wind_direction_10m=[270.0] * 24,
        cloud_cover_low=[90.0] * 24,
        cloud_cover_mid=[50.0] * 24,
        visibility=[300.0] * 24,
    )
    ti_h = HourlyForecast(
        time=times,
        temperature_2m=[-8.0] * 24,
        freezing_level_height=[2100.0] * 24,
        snowfall=[1.0] * 24,
        rain=[0.0] * 24,
        wind_gusts_10m=[45.0] * 24,
        wind_direction_10m=[270.0] * 24,
        cloud_cover_low=[95.0] * 24,
        cloud_cover_mid=[80.0] * 24,
        visibility=[200.0] * 24,
    )
    forecasts = {
        "truebsee_icon_ch1": OpenMeteoPointForecast(
            point_key="truebsee", name="Trübsee", elevation_m=1800, model="meteoswiss_icon_seamless", hourly=tb_h
        ),
        "stand_icon_ch1": OpenMeteoPointForecast(
            point_key="stand", name="Stand", elevation_m=2428, model="meteoswiss_icon_seamless", hourly=st_h
        ),
        "titlis_icon_ch1": OpenMeteoPointForecast(
            point_key="titlis", name="Titlis", elevation_m=3020, model="meteoswiss_icon_seamless", hourly=ti_h
        ),
    }
    stale_ms = MeteoSwissObservation(
        station_id="TIT", station_name="Titlis", timestamp="16.12.2026 06:00",
        temperature_c=-9.0, wind_speed_kmh=50.0, age_hours=6.0, is_stale=True,
    )
    fresh_imis = [
        IMISStationReading(
            station_code="TIT2", station_name="Titlis IMIS", elevation_m=2140,
            air_temp_c=-3.2, wind_speed_kmh=18.0, wind_gust_kmh=26.0,
            age_hours=0.4, is_stale=False,
            daytime_ta_max_c=1.5, overnight_tss_min_c=-5.0,
            overnight_ta_min_c=-0.5, overnight_dew_point_c=-2.0, overnight_wind_max_kmh=8.0,
        )
    ]

    summary = compute_analytics(
        "tactical", forecasts, now=datetime(2026, 12, 16, 7, 0),
        meteoswiss_titlis=stale_ms, imis_stations=fresh_imis,
    )
    assert len(summary.elevation_matrix) == 3
    assert summary.elevation_matrix[0].visibility_class == "Good Contrast"
    assert summary.elevation_matrix[1].visibility_class == "Whiteout / In Cloud"
    assert "sheltered trees" in summary.visibility_recommendation.lower()

    stand_am = [w for w in summary.intraday_windows if w.elevation_m == 2428 and "AM" in w.window_label][0]
    stand_pm = [w for w in summary.intraday_windows if w.elevation_m == 2428 and "PM" in w.window_label][0]
    assert stand_am.max_gust_kmh == 30.0
    assert stand_pm.max_gust_kmh == 65.0

    sp = summary.surface_physics
    assert sp is not None
    assert "Firm Refreeze" in sp.overnight_refreeze_flag
    assert sp.surface_hoar_risk == "Low"
    assert sp.meteoswiss_is_stale is True
    assert "TIT2" in sp.live_station_label


def test_per_band_elevation_matrix_2100m_freezing_level():
    from freeride_brief.analytics import _compute_elevation_matrix
    from freeride_brief.models import HourlyForecast, OpenMeteoPointForecast

    now = datetime(2026, 12, 16, 8, 0)
    times = [f"2026-12-16T{h:02d}:00" for h in range(24)]
    tb_fc = OpenMeteoPointForecast(
        point_key="truebsee",
        name="Trübsee",
        elevation_m=1800,
        model="icon",
        hourly=HourlyForecast(
            time=times,
            snowfall=[0.0] * 24,
            rain=[0.0] * 24,
            temperature_2m=[2.0] * 24,
            freezing_level_height=[2100.0] * 24,
        ),
    )
    titlis_fc = OpenMeteoPointForecast(
        point_key="titlis",
        name="Titlis",
        elevation_m=3020,
        model="icon",
        hourly=HourlyForecast(
            time=times,
            snowfall=[0.0] * 24,
            rain=[0.0] * 24,
            temperature_2m=[-6.0] * 24,
            freezing_level_height=[2100.0] * 24,
            wind_gusts_10m=[20.0] * 24,
        ),
    )
    matrix, _ = _compute_elevation_matrix(tb_fc, None, titlis_fc, now=now)
    by_key = {b.band_key: b for b in matrix}
    assert by_key["titlis"].surface_label == "Cold / Dry (Chalk / Packed)"
    assert by_key["truebsee"].surface_label == "Melt-Freeze / Crust"


def test_circular_wind_mean_north_wraparound():
    from freeride_brief.analytics import _circular_mean_deg

    mean_deg = _circular_mean_deg([350.0, 10.0, 355.0, 5.0])
    assert mean_deg is not None
    assert mean_deg < 10.0 or mean_deg > 350.0


def test_tactical_horizon_and_overnight_rollup():
    from datetime import timedelta
    from freeride_brief.analytics import compute_analytics
    from freeride_brief.models import HourlyForecast, OpenMeteoPointForecast

    now = datetime(2026, 12, 16, 8, 0)
    # 48h icon_ch1 starting yesterday 18:00 (14h overnight + 34h forward)
    times_ch1 = []
    snow_ch1 = []
    for i in range(48):
        dt = datetime(2026, 12, 15, 18, 0) + timedelta(hours=i)
        times_ch1.append(dt.strftime("%Y-%m-%dT%H:%M"))
        # 1 cm/hr during overnight (18:00-07:00), 0.5 cm/hr after
        snow_ch1.append(1.0 if (dt.date() == datetime(2026, 12, 15).date() or dt.hour <= 7) else 0.5)

    times_ch2 = [(datetime(2026, 12, 16, 8, 0) + timedelta(hours=i)).strftime("%Y-%m-%dT%H:%M") for i in range(96)]
    snow_ch2 = [1.0] * 96  # 72h = 72.0 cm

    forecasts = {
        "stand_icon_ch1": OpenMeteoPointForecast(
            point_key="stand", name="Stand", elevation_m=2428, model="icon_ch1",
            hourly=HourlyForecast(time=times_ch1, snowfall=snow_ch1),
        ),
        "stand_icon_ch2": OpenMeteoPointForecast(
            point_key="stand", name="Stand", elevation_m=2428, model="icon_ch2",
            hourly=HourlyForecast(time=times_ch2, snowfall=snow_ch2),
        ),
    }
    res = compute_analytics("tactical", forecasts, now=now)
    assert res.stand_snow.overnight_cm == 14.0
    assert res.stand_snow.h72_cm == 72.0


def test_paired_row_imis_surface_hoar_and_staleness_guard():
    from freeride_brief.fetchers.slf_imis import _extract_overnight_physics
    from freeride_brief.analytics import _compute_surface_physics
    from freeride_brief.models import IMISStationReading, MeteoSwissObservation

    # Unpaired minima across different timestamps should NOT trigger hoar
    unpaired_rows = [
        {"measure_date": "2026-12-16T01:00:00+01:00", "TA": -2.0, "TSS": -2.5, "RH": 90.0, "VW": 1.0},
        {"measure_date": "2026-12-16T02:00:00+01:00", "TA": -8.0, "TSS": -8.5, "RH": 90.0, "VW": 1.0},
    ]
    phys_unpaired = _extract_overnight_physics(unpaired_rows)
    assert phys_unpaired["overnight_hoar_hours"] == 0.0

    # >= 2 paired qualifying rows SHOULD trigger hoar
    paired_rows = [
        {"measure_date": "2026-12-16T01:00:00+01:00", "TA": -2.0, "TSS": -8.0, "RH": 90.0, "VW": 1.0},
        {"measure_date": "2026-12-16T01:30:00+01:00", "TA": -2.0, "TSS": -8.0, "RH": 90.0, "VW": 1.0},
    ]
    phys_paired = _extract_overnight_physics(paired_rows)
    assert phys_paired["overnight_hoar_hours"] == 1.0

    stale_mt = MeteoSwissObservation(
        station_id="TIT", station_name="Titlis", timestamp="2026-12-16T03:00:00Z", is_stale=True, age_hours=5.0
    )
    stale_imis = IMISStationReading(
        station_code="TIT2", station_name="Titlis 2", is_stale=True, age_hours=4.0,
        **phys_paired
    )
    sp = _compute_surface_physics(stale_mt, [stale_imis], (1800.0, 2100.0))
    assert sp.surface_hoar_risk == "Low"
    assert sp.live_is_fresh is False
    assert sp.live_station_label.startswith("Stale (IMIS")


def test_imis_station_fallback_to_gad2_when_tit2_missing_overnight():
    from freeride_brief.analytics import _compute_surface_physics
    from freeride_brief.models import IMISStationReading

    tit2_empty = IMISStationReading(
        station_code="TIT2", station_name="Titlis 2", is_stale=False, age_hours=0.5,
        overnight_tss_min_c=None,
    )
    gad2_valid = IMISStationReading(
        station_code="GAD2", station_name="Gadmen 2", is_stale=False, age_hours=0.5,
        overnight_tss_min_c=-4.1, daytime_ta_max_c=6.4,
    )
    sp = _compute_surface_physics(None, [tit2_empty, gad2_valid], (2200.0, 2600.0))
    assert "GAD2" in sp.refreeze_detail
    assert sp.overnight_refreeze_flag == "Firm Refreeze (Supportable Crust / Hardpack)"


def test_tactical_wind_hold_scoped_to_24h_from_now():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from freeride_brief.analytics import _assess_wind
    from freeride_brief.models import HourlyForecast

    zurich = ZoneInfo("Europe/Zurich")
    now = datetime(2026, 2, 10, 8, 0, tzinfo=zurich)
    # 48 hours: past 8h (00..07), today 24h (08..07+1), tomorrow (hours 32..47)
    times = [f"2026-02-10T{h:02d}:00" for h in range(24)] + [f"2026-02-11T{h:02d}:00" for h in range(24)]
    gusts = [15.0] * 48
    gusts[2] = 95.0   # past spike before now
    gusts[35] = 90.0  # tomorrow spike beyond 24h window
    gusts[10] = 35.0  # today's actual peak

    hf = HourlyForecast(time=times, wind_gusts_10m=gusts, wind_direction_10m=[270.0] * 48)
    risk, max_gust, _, _ = _assess_wind(hf, None, now=now, horizon_hours=24)
    assert max_gust == 35.0
    assert risk == "Low"


def test_tactical_wind_hold_ignores_overnight_spikes():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from freeride_brief.analytics import _assess_wind
    from freeride_brief.models import HourlyForecast

    zurich = ZoneInfo("Europe/Zurich")
    now = datetime(2026, 12, 17, 7, 30, tzinfo=zurich)
    times = [f"2026-12-17T{h:02d}:00" for h in range(24)]
    gusts = [25.0] * 24
    gusts[14] = 30.0  # 14:00 ski hours peak
    gusts[23] = 97.0  # 23:00 overnight spike

    hf = HourlyForecast(time=times, wind_gusts_10m=gusts, wind_direction_10m=[270.0] * 24)
    risk, max_gust, _, _ = _assess_wind(hf, None, now=now, horizon_hours=24, ski_hours_only=True)
    assert max_gust == 30.0
    assert risk == "Low"


def test_live_wind_warning_on_am_confirm_without_mutating_forecast_tier():
    from zoneinfo import ZoneInfo
    from freeride_brief.models import MeteoSwissObservation

    zurich = ZoneInfo("Europe/Zurich")
    now = datetime(2026, 12, 16, 7, 30, tzinfo=zurich)
    forecasts = {
        "truebsee_icon_ch1": _make_forecast("truebsee", "meteoswiss_icon_ch1", 36, snow_per_h=0.2, fz_level=1200.0, gust=30.0),
        "stand_icon_ch1": _make_forecast("stand", "meteoswiss_icon_ch1", 36, snow_per_h=0.3, fz_level=1200.0, gust=43.0),
    }
    fresh_gust = MeteoSwissObservation(
        station_id="TIT",
        station_name="Titlis",
        timestamp="2026-12-16T07:20:00+01:00",
        wind_gust_kmh=65.0,
        age_hours=0.2,
        is_stale=False,
    )

    summary = compute_analytics(
        "tactical",
        forecasts,
        now=now,
        meteoswiss_titlis=fresh_gust,
        is_evening_preview=False,
    )
    assert summary.wind_hold_risk == "Low"
    assert summary.max_gust_kmh == 43.0
    assert summary.live_wind_warning is not None
    assert "65 km/h" in summary.live_wind_warning
    assert "exceeds forecast Low (43 km/h)" in summary.live_wind_warning

    # Evening preview: suppressed
    eve = compute_analytics(
        "tactical",
        forecasts,
        now=now,
        meteoswiss_titlis=fresh_gust,
        is_evening_preview=True,
    )
    assert eve.live_wind_warning is None

    # Stale observation: suppressed
    stale_gust = fresh_gust.model_copy(update={"is_stale": True, "age_hours": 4.0})
    stale = compute_analytics(
        "tactical",
        forecasts,
        now=now,
        meteoswiss_titlis=stale_gust,
        is_evening_preview=False,
    )
    assert stale.live_wind_warning is None

    # Live gust <= forecast tier: suppressed
    calm_gust = fresh_gust.model_copy(update={"wind_gust_kmh": 40.0})
    calm = compute_analytics(
        "tactical",
        forecasts,
        now=now,
        meteoswiss_titlis=calm_gust,
        is_evening_preview=False,
    )
    assert calm.live_wind_warning is None


def _build_two_day_times() -> list[str]:
    return [f"2026-12-15T{h:02d}:00" for h in range(24)] + [
        f"2026-12-16T{h:02d}:00" for h in range(24)
    ]


def test_blind_spot_1_prior_day_rain_and_thaw_plus_overnight_freeze():
    from zoneinfo import ZoneInfo

    zurich = ZoneInfo("Europe/Zurich")
    now = datetime(2026, 12, 16, 7, 30, tzinfo=zurich)
    times = _build_two_day_times()

    # Yesterday (12-15): warm/rainy daytime; overnight freeze to -5°C; today (12-16): cold dry 0 cm
    def _fc(key: str, elev: int, prev_rain: float, prev_t: float, prev_fz: float, today_t: float, ov_snow: float = 0.0) -> OpenMeteoPointForecast:
        temps = [prev_t if h < 20 else -5.0 for h in range(24)] + [
            -5.0 if h <= 6 else today_t for h in range(24)
        ]
        fzs = [prev_fz] * 24 + [1400.0] * 24
        rains = [prev_rain if 10 <= h <= 15 else 0.0 for h in range(24)] + [0.0] * 24
        snows = [0.0] * 24 + [ov_snow if 0 <= h <= 5 else 0.0 for h in range(24)]
        return OpenMeteoPointForecast(
            point_key=key,
            name=key,
            elevation_m=elev,
            model="icon_ch1",
            hourly=HourlyForecast(
                time=times,
                temperature_2m=temps,
                freezing_level_height=fzs,
                rain=rains,
                snowfall=snows,
                wind_gusts_10m=[20.0] * 48,
                wind_direction_10m=[270.0] * 48,
            ),
        )

    # Case A: Rain yesterday -> Rain Crust Risk
    rain_fc = {
        "truebsee_icon_ch1": _fc("truebsee", 1800, 1.0, 4.0, 2600.0, -3.0),
        "stand_icon_ch1": _fc("stand", 2428, 0.8, 1.5, 2600.0, -5.0),
        "titlis_icon_ch1": _fc("titlis", 3020, 0.0, -2.0, 2600.0, -8.0),
    }
    res_rain = compute_analytics("tactical", rain_fc, now=now)
    assert res_rain.snow_quality_flag == "Rain Crust Risk"
    by_band_rain = {b.band_key: b.surface_label for b in res_rain.elevation_matrix}
    assert by_band_rain["truebsee"] == "Rain Crust Risk"
    assert by_band_rain["stand"] == "Rain Crust Risk"

    # Case B: Thaw (no rain) yesterday -> Melt-Freeze / Crust
    thaw_fc = {
        "truebsee_icon_ch1": _fc("truebsee", 1800, 0.0, 3.0, 2550.0, -3.0),
        "stand_icon_ch1": _fc("stand", 2428, 0.0, 1.5, 2550.0, -5.0),
        "titlis_icon_ch1": _fc("titlis", 3020, 0.0, -2.0, 2550.0, -8.0),
    }
    res_thaw = compute_analytics("tactical", thaw_fc, now=now)
    assert res_thaw.snow_quality_flag == "Melt-Freeze / Crust"
    by_band_thaw = {b.band_key: b.surface_label for b in res_thaw.elevation_matrix}
    assert by_band_thaw["truebsee"] == "Melt-Freeze / Crust"
    assert by_band_thaw["stand"] == "Melt-Freeze / Crust"

    # Case C: >= 8 cm cold overnight snow resurfaces it (does NOT force crust)
    buried_fc = {
        "truebsee_icon_ch1": _fc("truebsee", 1800, 1.0, 4.0, 2600.0, -3.0, ov_snow=1.5),
        "stand_icon_ch1": _fc("stand", 2428, 0.8, 1.5, 2600.0, -5.0, ov_snow=1.5),
    }
    res_buried = compute_analytics("tactical", buried_fc, now=now)
    assert res_buried.snow_quality_flag != "Rain Crust Risk"
    assert res_buried.snow_quality_flag != "Melt-Freeze / Crust"


def test_blind_spot_2_mid_mountain_crust_below_2100m():
    from zoneinfo import ZoneInfo
    from freeride_brief.models import IMISStationReading

    zurich = ZoneInfo("Europe/Zurich")
    now = datetime(2026, 12, 16, 7, 30, tzinfo=zurich)
    times = _build_two_day_times()

    # Yesterday warmed/rained at Trübsee (1800 m) while Stand (2428 m) & Titlis (3020 m) stayed cold
    tb_fc = OpenMeteoPointForecast(
        point_key="truebsee",
        name="Trübsee",
        elevation_m=1800,
        model="icon_ch1",
        hourly=HourlyForecast(
            time=times,
            temperature_2m=[2.5 if 10 <= h <= 16 else -3.0 for h in range(24)] + [-3.0] * 24,
            freezing_level_height=[2100.0] * 24 + [1300.0] * 24,
            rain=[1.0 if 11 <= h <= 14 else 0.0 for h in range(24)] + [0.0] * 24,
            snowfall=[0.0] * 48,
            wind_gusts_10m=[20.0] * 48,
            wind_direction_10m=[270.0] * 48,
        ),
    )
    st_fc = OpenMeteoPointForecast(
        point_key="stand",
        name="Stand",
        elevation_m=2428,
        model="icon_ch1",
        hourly=HourlyForecast(
            time=times,
            temperature_2m=[-2.0 if 10 <= h <= 16 else -6.0 for h in range(24)] + [-6.0] * 24,
            freezing_level_height=[1950.0] * 24 + [1300.0] * 24,
            rain=[0.0] * 48,
            snowfall=[0.0] * 48,
            wind_gusts_10m=[20.0] * 48,
            wind_direction_10m=[270.0] * 48,
        ),
    )
    ti_fc = OpenMeteoPointForecast(
        point_key="titlis",
        name="Titlis",
        elevation_m=3020,
        model="icon_ch1",
        hourly=HourlyForecast(
            time=times,
            temperature_2m=[-8.0] * 48,
            freezing_level_height=[1950.0] * 24 + [1300.0] * 24,
            rain=[0.0] * 48,
            snowfall=[0.0] * 48,
            wind_gusts_10m=[20.0] * 48,
            wind_direction_10m=[270.0] * 48,
        ),
    )
    tit2 = IMISStationReading(
        station_code="TIT2",
        station_name="Titlis IMIS",
        elevation_m=2149,
        age_hours=0.3,
        is_stale=False,
        daytime_ta_max_c=-0.4,
        overnight_tss_min_c=-5.0,
    )
    # Consolidated base -> Mid-Mountain Refreeze Crust
    res = compute_analytics(
        "tactical",
        {"truebsee_icon_ch1": tb_fc, "stand_icon_ch1": st_fc, "titlis_icon_ch1": ti_fc},
        now=now,
        imis_stations=[tit2],
    )
    assert res.surface_physics is not None
    assert "Mid-Mountain Refreeze Crust" in res.surface_physics.overnight_refreeze_flag
    by_band = {b.band_key: b.surface_label for b in res.elevation_matrix}
    assert by_band["truebsee"] == "Rain Crust Risk"
    assert by_band["titlis"] == "Cold / Dry (Chalk / Packed)"

    # With recent 7d fresh snow -> Mid-Mountain Breakable Crust
    mem_times = [f"2026-12-14T{h:02d}:00" for h in range(24)]
    mem = HourlyForecast(time=mem_times, snowfall=[1.0] * 24, temperature_2m=[-5.0] * 24)
    res_fresh = compute_analytics(
        "tactical",
        {"truebsee_icon_ch1": tb_fc, "stand_icon_ch1": st_fc, "titlis_icon_ch1": ti_fc},
        now=now,
        imis_stations=[tit2],
        stand_memory_hourly=mem,
    )
    assert res_fresh.surface_physics is not None
    assert res_fresh.surface_physics.overnight_refreeze_flag == "Mid-Mountain Breakable Crust (below ~2100m)"


def test_blind_spot_3_solar_surface_melt_and_supportable_vs_breakable():
    from zoneinfo import ZoneInfo
    from freeride_brief.models import IMISStationReading

    zurich = ZoneInfo("Europe/Zurich")
    now = datetime(2026, 12, 16, 7, 30, tzinfo=zurich)
    forecasts = {
        "stand_icon_ch1": _make_forecast("stand", "icon_ch1", 36, snow_per_h=0.0, fz_level=1400.0, gust=20.0),
    }
    tit2_solar = IMISStationReading(
        station_code="TIT2",
        station_name="Titlis IMIS",
        elevation_m=2149,
        age_hours=0.2,
        is_stale=False,
        daytime_ta_max_c=-2.5,
        daytime_tss_max_c=-0.2,
        overnight_tss_min_c=-6.5,
    )
    # With 20 cm 7d snow -> Breakable Risk
    mem_times = [f"2026-12-14T{h:02d}:00" for h in range(24)]
    mem_fresh = HourlyForecast(time=mem_times, snowfall=[20.0 / 24.0] * 24, temperature_2m=[-5.0] * 24)
    res_breakable = compute_analytics(
        "tactical",
        forecasts,
        now=now,
        imis_stations=[tit2_solar],
        stand_memory_hourly=mem_fresh,
    )
    sp = res_breakable.surface_physics
    assert sp is not None
    assert sp.overnight_refreeze_flag == "Refrozen Crust (Breakable Risk)"
    assert "daytime snow-surface max -0.2°C" in sp.refreeze_detail

    # Consolidated snowpack (no recent fresh snow) -> Supportable Crust / Hardpack
    res_supportable = compute_analytics(
        "tactical",
        forecasts,
        now=now,
        imis_stations=[tit2_solar],
    )
    assert res_supportable.surface_physics is not None
    assert res_supportable.surface_physics.overnight_refreeze_flag == "Firm Refreeze (Supportable Crust / Hardpack)"


def test_blind_spot_4_evening_preview_forecast_refrozen_crust():
    from zoneinfo import ZoneInfo

    zurich = ZoneInfo("Europe/Zurich")
    now = datetime(2026, 12, 15, 18, 0, tzinfo=zurich)
    target_date = datetime(2026, 12, 16, 0, 0, tzinfo=zurich).date()
    times = _build_two_day_times()

    st_fc = OpenMeteoPointForecast(
        point_key="stand",
        name="Stand",
        elevation_m=2428,
        model="icon_ch1",
        hourly=HourlyForecast(
            time=times,
            temperature_2m=[1.5 if 10 <= h <= 16 else -6.0 for h in range(24)] + [-6.0] * 24,
            freezing_level_height=[2600.0] * 24 + [1400.0] * 24,
            rain=[0.5 if 11 <= h <= 14 else 0.0 for h in range(24)] + [0.0] * 24,
            snowfall=[0.0] * 48,
            cloud_cover=[20.0] * 48,
            wind_gusts_10m=[20.0] * 48,
            wind_direction_10m=[270.0] * 48,
        ),
    )
    tb_fc = OpenMeteoPointForecast(
        point_key="truebsee",
        name="Trübsee",
        elevation_m=1800,
        model="icon_ch1",
        hourly=HourlyForecast(
            time=times,
            temperature_2m=[4.0 if 10 <= h <= 16 else -3.0 for h in range(24)] + [-3.0] * 24,
            freezing_level_height=[2600.0] * 24 + [1400.0] * 24,
            rain=[1.0 if 11 <= h <= 14 else 0.0 for h in range(24)] + [0.0] * 24,
            snowfall=[0.0] * 48,
            cloud_cover=[20.0] * 48,
            wind_gusts_10m=[20.0] * 48,
            wind_direction_10m=[270.0] * 48,
        ),
    )
    mem_times = [f"2026-12-13T{h:02d}:00" for h in range(24)]
    mem_fresh = HourlyForecast(time=mem_times, snowfall=[1.0] * 24, temperature_2m=[-5.0] * 24)

    res = compute_analytics(
        "tactical",
        {"stand_icon_ch1": st_fc, "truebsee_icon_ch1": tb_fc},
        now=now,
        target_date=target_date,
        is_evening_preview=True,
        stand_memory_hourly=mem_fresh,
    )
    sp = res.surface_physics
    assert sp is not None
    assert sp.overnight_refreeze_flag == "Forecast Refrozen Crust (Breakable Risk — verify IMIS AM)"
    assert "prior-day rain" in sp.refreeze_detail


def test_refreeze_detail_dedup_and_stale_evening_preview_imis():
    from datetime import date
    from freeride_brief.models import IMISStationReading
    from zoneinfo import ZoneInfo

    zurich = ZoneInfo("Europe/Zurich")
    now = datetime(2026, 12, 15, 7, 0, tzinfo=zurich)
    target_date = date(2026, 12, 15)
    times = [f"2026-12-14T{h:02d}:00" for h in range(24)] + [
        f"2026-12-15T{h:02d}:00" for h in range(24)
    ]

    # 1. AM Confirm: prior-day alpine thaw + cold-air solar melt -> no duplicate "solar TSS max"
    st_fc = OpenMeteoPointForecast(
        point_key="stand",
        name="Stand",
        elevation_m=2428,
        model="icon_ch1",
        hourly=HourlyForecast(
            time=times,
            temperature_2m=[2.0 if 10 <= h <= 15 else -5.0 for h in range(24)] + [-6.0] * 24,
            freezing_level_height=[2600.0] * 24 + [1400.0] * 24,
            rain=[0.0] * 48,
            snowfall=[0.0] * 48,
            cloud_cover=[10.0] * 48,
            wind_gusts_10m=[15.0] * 48,
            wind_direction_10m=[270.0] * 48,
        ),
    )
    tb_fc = OpenMeteoPointForecast(
        point_key="truebsee",
        name="Trübsee",
        elevation_m=1800,
        model="icon_ch1",
        hourly=HourlyForecast(
            time=times,
            temperature_2m=[-3.0] * 48,
            freezing_level_height=[1400.0] * 48,
            rain=[0.0] * 48,
            snowfall=[0.0] * 48,
            cloud_cover=[10.0] * 48,
            wind_gusts_10m=[15.0] * 48,
            wind_direction_10m=[270.0] * 48,
        ),
    )
    imis_am = IMISStationReading(
        station_code="SLF2",
        station_name="Titlis",
        elevation_m=2400,
        is_stale=False,
        daytime_ta_max_c=-2.0,
        daytime_tss_max_c=-0.2,
        overnight_tss_min_c=-6.0,
    )
    res_am = compute_analytics(
        "tactical",
        {"stand_icon_ch1": st_fc, "truebsee_icon_ch1": tb_fc},
        imis_stations=[imis_am],
        now=now,
        target_date=target_date,
        is_evening_preview=False,
    )
    sp_am = res_am.surface_physics
    assert sp_am is not None
    assert "daytime snow-surface max -0.2°C" in sp_am.refreeze_detail
    assert "prior-day thaw" in sp_am.refreeze_detail
    assert "solar snow-surface max" not in sp_am.refreeze_detail

    # 2. Evening preview with cold dry forecasts and stale IMIS station -> no false crust warning
    now_pm = datetime(2026, 12, 14, 18, 0, tzinfo=zurich)
    st_cold = OpenMeteoPointForecast(
        point_key="stand",
        name="Stand",
        elevation_m=2428,
        model="icon_ch1",
        hourly=HourlyForecast(
            time=times,
            temperature_2m=[-6.0] * 48,
            freezing_level_height=[1200.0] * 48,
            rain=[0.0] * 48,
            snowfall=[0.0] * 48,
            cloud_cover=[20.0] * 48,
            wind_gusts_10m=[15.0] * 48,
            wind_direction_10m=[270.0] * 48,
        ),
    )
    tb_cold = OpenMeteoPointForecast(
        point_key="truebsee",
        name="Trübsee",
        elevation_m=1800,
        model="icon_ch1",
        hourly=HourlyForecast(
            time=times,
            temperature_2m=[-3.0] * 48,
            freezing_level_height=[1200.0] * 48,
            rain=[0.0] * 48,
            snowfall=[0.0] * 48,
            cloud_cover=[20.0] * 48,
            wind_gusts_10m=[15.0] * 48,
            wind_direction_10m=[270.0] * 48,
        ),
    )
    stale_imis = IMISStationReading(
        station_code="SLF2",
        station_name="Titlis",
        elevation_m=2400,
        is_stale=True,
        daytime_tss_max_c=0.0,
    )
    res_pm = compute_analytics(
        "tactical",
        {"stand_icon_ch1": st_cold, "truebsee_icon_ch1": tb_cold},
        imis_stations=[stale_imis],
        now=now_pm,
        target_date=target_date,
        is_evening_preview=True,
    )
    sp_pm = res_pm.surface_physics
    assert sp_pm is not None
    assert sp_pm.overnight_refreeze_flag == "Forecast Cold Dry Overnight"


def test_aspect_matrix_overcast_clamp_and_ew_solar_anchoring():
    from datetime import date
    from freeride_brief.analytics import compute_aspect_matrix

    times = [f"2026-12-28T{h:02d}:00" for h in range(24)]
    stand_fc = OpenMeteoPointForecast(
        point_key="stand",
        name="Stand",
        elevation_m=2428,
        model="icon_ch1",
        hourly=HourlyForecast(
            time=times,
            temperature_2m=[-5.0] * 24,
            wind_speed_10m=[15.0] * 24,
            wind_gusts_10m=[25.0] * 24,
            wind_direction_10m=[270.0] * 24,
        ),
    )
    gti_high = {
        "time": times,
        "N": [100.0] * 24,
        "E": [350.0 if 12 <= h < 16 else 200.0 for h in range(24)],
        "S": [600.0 if 10 <= h <= 14 else 100.0 for h in range(24)],
        "W": [350.0 if 8 <= h < 12 else 200.0 for h in range(24)],
    }

    # 1. Overcast / 100% cloud clamps solar_load to Low even when raw GTI > 500
    overcast_conds, _ = compute_aspect_matrix(
        aspect_gti_hourly=gti_high,
        stand_fc=stand_fc,
        titlis_fc=None,
        dom_dir=270.0,
        max_gust=25.0,
        stand_snow_72h=0.0,
        seven_day_memory=None,
        fz_range=(1200.0, 1400.0),
        target_date=date(2026, 12, 28),
        stand_cloud_cover_pct=100.0,
        stand_sunshine_hours=0.5,
    )
    assert all(c.solar_load == "Low" for c in overcast_conds)

    # 2. Clear sky with 0.5h? No, sunshine >= 1.0 and cloud < 85 -> E=Mod AM, W=Mod PM
    clear_conds, _ = compute_aspect_matrix(
        aspect_gti_hourly=gti_high,
        stand_fc=stand_fc,
        titlis_fc=None,
        dom_dir=270.0,
        max_gust=25.0,
        stand_snow_72h=0.0,
        seven_day_memory=None,
        fz_range=(1200.0, 1400.0),
        target_date=date(2026, 12, 28),
        stand_cloud_cover_pct=30.0,
        stand_sunshine_hours=4.0,
    )
    by_asp = {c.aspect: c.solar_load for c in clear_conds}
    assert by_asp["E"] == "Mod AM"
    assert by_asp["W"] == "Mod PM"
    assert by_asp["S"] == "High"


def test_titlis_3020m_cold_band_immune_to_midnight_prev_fz_spike():
    from datetime import date
    from freeride_brief.analytics import _assess_band_surface

    prev_times = [f"2026-12-27T{h:02d}:00" for h in range(24)]
    today_times = [f"2026-12-28T{h:02d}:00" for h in range(24)]
    times = prev_times + today_times
    prev_fzs = [3100.0 if h == 0 else 1500.0 for h in range(24)]
    today_fzs = [1400.0] * 24
    prev_temps = [-2.0] * 24
    today_temps = [-7.0] * 24
    hourly = HourlyForecast(
        time=times,
        temperature_2m=prev_temps + today_temps,
        freezing_level_height=prev_fzs + today_fzs,
        rain=[0.0] * 48,
        snowfall=[0.0] * 48,
        wind_gusts_10m=[20.0] * 48,
    )
    today_idxs = list(range(24, 48))
    label = _assess_band_surface(
        hourly=hourly,
        elevation_m=3020,
        today_idxs=today_idxs,
        target_date=date(2026, 12, 28),
    )
    assert label == "Cold / Dry (Chalk / Packed)"


def test_refreeze_detail_humanized_no_raw_tss():
    from zoneinfo import ZoneInfo
    from freeride_brief.models import IMISStationReading

    zurich = ZoneInfo("Europe/Zurich")
    now = datetime(2026, 12, 28, 7, 30, tzinfo=zurich)
    tit2 = IMISStationReading(
        station_code="TIT2",
        station_name="Titlis",
        elevation_m=2149,
        is_stale=False,
        daytime_ta_max_c=-3.0,
        daytime_tss_max_c=-2.0,
        overnight_tss_min_c=-6.0,
    )
    res = compute_analytics(
        "tactical",
        {},
        now=now,
        imis_stations=[tit2],
    )
    assert res.surface_physics is not None
    assert "TIT2 2149m snow-surface min -6.0°C" in res.surface_physics.refreeze_detail
    assert "TSS" not in res.surface_physics.refreeze_detail
