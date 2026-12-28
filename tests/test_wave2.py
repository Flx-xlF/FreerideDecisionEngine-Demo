"""Unit tests for Wave 2: Ensemble Confidence, Aspect Physics & Cross-Alpine Föhn/Stau."""

from datetime import datetime, timezone
import json
from zoneinfo import ZoneInfo
import httpx
import respx

from freeride_brief.analytics import (
    compute_aspect_matrix,
    compute_foehn_status,
    compute_seven_day_memory,
    compute_storm_confidence,
)
from freeride_brief.discord_notifier import build_discord_payload
from freeride_brief.fetchers.meteoswiss_ogd import fetch_foehn_stations
from freeride_brief.fetchers.open_meteo import (
    OPEN_METEO_ENSEMBLE_URL,
    OPEN_METEO_URL,
    fetch_aspect_gti,
    fetch_open_meteo_ensemble,
)
from freeride_brief.models import (
    AnalyticsSummary,
    AspectCondition,
    FoehnStatus,
    FreerideSnapshot,
    HourlyForecast,
    MeteoSwissObservation,
    OpenMeteoPointForecast,
    SevenDayMemory,
    StormConfidence,
    StrategicVerdict,
    TacticalVerdict,
    TokenUsage,
)


def test_storm_confidence_tiers():
    times = [f"2026-12-{17 + (i // 24):02d}T{i % 24:02d}:00" for i in range(144)]

    # HIGH: P25 >= 15 cm in 72h
    high_ens = {"time": times}
    for m in range(1, 21):
        # 20 members, all >= 0.3 cm/hr for first 72h -> >= 21.6 cm
        high_ens[f"snowfall_member{m:02d}"] = [0.3] * 72 + [0.0] * 72
    sc_high = compute_storm_confidence(high_ens)
    assert sc_high is not None
    assert sc_high.confidence_tier == "HIGH"
    assert sc_high.prob_72h_ge_15cm == 100.0
    assert sc_high.h72_p50_cm >= 20.0

    # MEDIUM: P50 >= 15 cm, P25 < 15 cm
    med_ens = {"time": times}
    for m in range(1, 21):
        val = 0.05 if m <= 8 else 0.25  # 8 members = 3.6 cm, 12 members = 18.0 cm
        med_ens[f"snowfall_member{m:02d}"] = [val] * 72 + [0.0] * 72
    sc_med = compute_storm_confidence(med_ens)
    assert sc_med is not None
    assert sc_med.confidence_tier == "MEDIUM"
    assert sc_med.prob_72h_ge_15cm == 60.0

    # LOW: only P75 spikes
    low_ens = {"time": times}
    for m in range(1, 21):
        val = 0.3 if m >= 16 else 0.02
        low_ens[f"snowfall_member{m:02d}"] = [val] * 72 + [0.0] * 72
    sc_low = compute_storm_confidence(low_ens)
    assert sc_low is not None
    assert sc_low.confidence_tier == "LOW"


def test_aspect_matrix_solar_and_ssw_wind_loading():
    times = [f"2026-12-17T{h:02d}:00" for h in range(24)]
    gti = {
        "time": times,
        "N": [20.0] * 24,
        "E": [350.0 if 8 <= h < 12 else 50.0 for h in range(24)],
        "S": [650.0 if 11 <= h <= 14 else 100.0 for h in range(24)],
        "W": [380.0 if 13 <= h <= 16 else 40.0 for h in range(24)],
    }
    stand_fc = OpenMeteoPointForecast(
        point_key="stand",
        name="Stand",
        elevation_m=2428,
        model="icon",
        hourly=HourlyForecast(
            time=times,
            temperature_2m=[-3.0] * 24,
            wind_speed_10m=[50.0] * 24,
        ),
    )
    # SSW wind (202.5 deg) -> scours S, loads N
    conditions, wind_sum = compute_aspect_matrix(
        aspect_gti_hourly=gti,
        stand_fc=stand_fc,
        titlis_fc=None,
        dom_dir=202.5,
        max_gust=65.0,
        stand_snow_72h=15.0,
        seven_day_memory=None,
        fz_range=(1800.0, 2100.0),
        stand_snow_24h=15.0,
    )
    assert wind_sum is not None
    assert wind_sum.transport_active is True
    assert wind_sum.heavy_slab_risk is True
    by_asp = {c.aspect: c for c in conditions}
    assert by_asp["N"].solar_load == "Low"
    assert by_asp["N"].wind_effect == "Lee-Loaded"
    assert by_asp["N"].surface_outlook == "Cold / Slab Risk"
    assert by_asp["S"].solar_load == "High"
    assert by_asp["S"].wind_effect == "Scoured"
    assert by_asp["E"].solar_load == "Mod AM"
    assert by_asp["W"].solar_load == "Mod PM"


def test_foehn_regimes_and_alt_klo_fallback():
    # 1. Strong South Föhn (> +8 hPa)
    f_strong = compute_foehn_status(
        MeteoSwissObservation(station_id="LUG", station_name="Lugano", timestamp="now", pressure_qff_hpa=1025.0),
        MeteoSwissObservation(station_id="ALT", station_name="Altdorf", timestamp="now", pressure_qff_hpa=1015.5),
        None,
    )
    assert f_strong is not None and f_strong.regime == "Strong South Föhn"

    # 2. Moderate South Föhn (+4 to +8 hPa)
    f_mod = compute_foehn_status(
        MeteoSwissObservation(station_id="LUG", station_name="Lugano", timestamp="now", pressure_qff_hpa=1020.0),
        MeteoSwissObservation(station_id="ALT", station_name="Altdorf", timestamp="now", pressure_qff_hpa=1015.0),
        None,
    )
    assert f_mod is not None and f_mod.regime == "Moderate South Föhn"

    # 3. Neutral (-4 to +4 hPa)
    f_neu = compute_foehn_status(
        MeteoSwissObservation(station_id="LUG", station_name="Lugano", timestamp="now", pressure_qff_hpa=1016.0),
        MeteoSwissObservation(station_id="ALT", station_name="Altdorf", timestamp="now", pressure_qff_hpa=1015.0),
        None,
    )
    assert f_neu is not None and f_neu.regime == "Neutral"

    # 4. North Stau (< -4 hPa)
    f_stau = compute_foehn_status(
        None,
        None,
        {"time": ["2026-12-17T00:00"], "lugano": [1010.0], "altdorf": [1016.0]},
    )
    assert f_stau is not None and f_stau.regime == "North Stau"

    # 5. ALT stale -> fallback to KLO
    now_str = datetime.now(timezone.utc).strftime("%d.%m.%Y %H:%M")
    stale_str = "01.01.2020 00:00"
    with respx.mock(assert_all_called=False) as mock:
        for st, ts, qff in (("lug", now_str, "1025.0"), ("alt", stale_str, "1015.0"), ("klo", now_str, "1016.0")):
            mock.get(f"https://data.geo.admin.ch/api/stac/v1/collections/ch.meteoschweiz.ogd-smn/items/{st}").mock(
                return_value=httpx.Response(200, json={"assets": {f"{st}_t_now.csv": {"href": f"https://example.com/{st}.csv"}}})
            )
            mock.get(f"https://example.com/{st}.csv").mock(
                return_value=httpx.Response(200, text=f"reference_timestamp;pp0qffs0\n{ts};{qff}\n")
            )
        lug, north, _ = fetch_foehn_stations()
        assert lug is not None and lug.station_id == "LUG"
        assert north is not None and north.station_id == "KLO"


def test_graceful_degradation_on_http_500():
    with respx.mock() as mock:
        mock.get(OPEN_METEO_ENSEMBLE_URL).mock(return_value=httpx.Response(500))
        mock.get(OPEN_METEO_URL).mock(return_value=httpx.Response(500))

        ens, w1 = fetch_open_meteo_ensemble()
        gti, w2 = fetch_aspect_gti()
        assert ens is None and w1
        assert gti is None and w2


def test_discord_embeds_wave2_and_limits():
    now = datetime(2026, 12, 17, 6, 30, tzinfo=ZoneInfo("Europe/Zurich"))
    tac_snap = FreerideSnapshot(
        mode="tactical",
        generated_at=now,
        analytics=AnalyticsSummary(
            foehn_status=FoehnStatus(
                live_delta_hpa=6.2,
                live_stations="LUG-ALT",
                forecast_peak_delta_hpa=7.5,
                regime="Moderate South Föhn",
                summary="Live LUG-ALT: +6.2 hPa | Fcst range: +2.0 to +7.5 hPa",
            ),
            aspect_conditions=[
                AspectCondition(aspect="N", peak_gti_wm2=40.0, solar_load="Low", wind_effect="Lee-Loaded", surface_outlook="Cold / Slab Risk"),
                AspectCondition(aspect="E", peak_gti_wm2=300.0, solar_load="Mod AM", wind_effect="Cross-Load", surface_outlook="Cold / Preserved"),
                AspectCondition(aspect="S", peak_gti_wm2=600.0, solar_load="High", wind_effect="Scoured", surface_outlook="Wind-Pressed"),
                AspectCondition(aspect="W", peak_gti_wm2=320.0, solar_load="Mod PM", wind_effect="Cross-Load", surface_outlook="Cold / Preserved"),
            ],
        ),
    )
    tac_verdict = TacticalVerdict(
        verdict="GO",
        headline="Good morning powder",
        executive_summary=["Cold powder on N/E.", "Watch wind-loaded N lee slopes."],
        webcam_assessment="Clear.",
        intraday_plan="Ski early.",
        terrain_and_touring_notes="Stick to sheltered trees.",
        alpspass_recommendation="Stay in Engelberg.",
    )
    tac_payload = build_discord_payload(tac_snap, tac_verdict, TokenUsage(model="gemini-2.5-flash"))
    tac_embed = tac_payload["embeds"][0]
    assert len(json.dumps(tac_embed)) < 6000
    for f in tac_embed["fields"]:
        assert len(f["value"]) <= 1024
    field_names = [f["name"] for f in tac_embed["fields"]]
    assert "Conditions" in field_names
    assert "Aspect Matrix (2428m · 35°)" in field_names

    strat_snap = FreerideSnapshot(
        mode="strategic",
        generated_at=now,
        analytics=AnalyticsSummary(
            storm_confidence=StormConfidence(
                h72_p25_cm=18.0,
                h72_p50_cm=25.0,
                h72_p75_cm=34.0,
                h144_p25_cm=22.0,
                h144_p50_cm=35.0,
                h144_p75_cm=48.0,
                prob_72h_ge_15cm=85.0,
                prob_72h_ge_30cm=40.0,
                confidence_tier="HIGH",
            ),
            seven_day_memory=SevenDayMemory(
                snowfall_7d_cm=4.0,
                temp_mean_c=-6.5,
                max_gust_kmh=25.0,
                summary_label="Cold dry spell (faceting / weak-layer risk)",
            ),
            foehn_status=FoehnStatus(regime="North Stau", forecast_min_delta_hpa=-6.0, forecast_peak_delta_hpa=1.0),
        ),
    )
    strat_verdict = StrategicVerdict(
        verdict="BOOK PTO",
        headline="High-confidence storm",
        executive_summary=["85% of members >= 15 cm."],
        terrain_and_touring_notes="Watch faceted base.",
        alpspass_recommendation="Engelberg favored.",
    )
    strat_payload = build_discord_payload(strat_snap, strat_verdict, TokenUsage(model="gemini-2.5-flash"))
    strat_embed = strat_payload["embeds"][0]
    assert len(json.dumps(strat_embed)) < 6000
    for f in strat_embed["fields"]:
        assert len(f["value"]) <= 1024
    s_names = [f["name"] for f in strat_embed["fields"]]
    assert "Stand Snow & Storm Confidence" in s_names
    assert "Base, SLF & Regime" in s_names
    assert "7d Pre-Storm Base" not in s_names
    assert "Föhn / Stau (6d)" not in s_names
