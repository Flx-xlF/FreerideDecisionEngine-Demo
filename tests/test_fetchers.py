"""Unit tests for fetchers with mocked HTTP responses."""

import httpx
import respx

from freeride_brief.fetchers.open_meteo import OPEN_METEO_URL, fetch_all_open_meteo
from freeride_brief.fetchers.slf_avalanche import SLF_BULLETIN_URL, fetch_slf_bulletin


@respx.mock
def test_slf_bulletin_polygon_match():
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[8.0, 46.5], [8.8, 46.5], [8.8, 47.0], [8.0, 47.0], [8.0, 46.5]]],
                },
                "properties": {
                    "regions": [{"regionID": "CH-3111", "name": "Engelberg"}],
                    "dangerRatings": [
                        {
                            "mainValue": "considerable",
                            "customData": {"CH": {"subdivision": "minus"}},
                            "elevation": {"lowerBound": "2000"},
                        }
                    ],
                    "avalancheProblems": [{"problemType": "wind_slab", "aspects": ["N", "NE"]}],
                    "avalancheActivity": {"comment": "Watch wind slabs."},
                },
            }
        ],
    }
    respx.get(SLF_BULLETIN_URL).mock(return_value=httpx.Response(200, json=geojson))
    bulletin, warnings = fetch_slf_bulletin(lat=46.7945, lon=8.3930)
    assert not warnings
    assert bulletin is not None
    assert bulletin.danger_rating == 3
    assert bulletin.subdivision == "minus"
    assert "wind_slab" in bulletin.problems


@respx.mock
def test_open_meteo_graceful_fallback_on_error():
    respx.get(OPEN_METEO_URL).mock(return_value=httpx.Response(500))
    results, warnings = fetch_all_open_meteo(mode="tactical")
    assert results == {}
    assert len(warnings) > 0


@respx.mock
def test_open_meteo_tactical_icon_ch_fallback_and_3_bands():
    from freeride_brief.fetchers.open_meteo import fetch_all_open_meteo, OPEN_METEO_URL

    def _mock_handler(request):
        model = request.url.params.get("models")
        if model == "meteoswiss_icon_seamless":
            return httpx.Response(500, json={"error": "upstream error"})
        return httpx.Response(
            200,
            json={
                "hourly": {
                    "time": ["2026-12-16T08:00", "2026-12-16T09:00"],
                    "temperature_2m": [-4.0, -3.5],
                    "snowfall": [1.0, 2.0],
                    "rain": [0.0, 0.0],
                    "wind_speed_10m": [10.0, 12.0],
                    "wind_gusts_10m": [20.0, 25.0],
                    "wind_direction_10m": [270.0, 280.0],
                    "freezing_level_height": [1500.0, 1550.0],
                    "cloud_cover_low": [20.0, 30.0],
                    "cloud_cover_mid": [10.0, 15.0],
                    "cloud_cover_high": [5.0, 5.0],
                    "visibility": [None, 8000.0],
                }
            },
        )

    respx.get(OPEN_METEO_URL).mock(side_effect=_mock_handler)
    forecasts, warnings = fetch_all_open_meteo("tactical")
    assert "truebsee_icon_ch1" in forecasts
    assert "stand_icon_ch1" in forecasts
    assert "titlis_icon_ch1" in forecasts
    assert forecasts["stand_icon_ch1"].model == "icon_seamless"
    assert forecasts["stand_icon_ch1"].hourly.visibility == [None, 8000.0]


@respx.mock
def test_meteoswiss_staleness_and_imis_physics_parsing():
    from datetime import datetime, timezone
    from freeride_brief.fetchers.meteoswiss_ogd import _compute_age_hours
    from freeride_brief.fetchers.slf_imis import _extract_overnight_physics

    now_utc = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
    age_stale = _compute_age_hours("16.12.2026 08:00", now_utc=now_utc)
    assert age_stale == 4.0
    age_fresh = _compute_age_hours("16.12.2026 11:30", now_utc=now_utc)
    assert age_fresh == 0.5

    m_data = [
        {"measure_date": "2026-12-15T14:00:00Z", "TA": 2.5, "TSS": 0.5, "RH": 60.0, "VW": 2.0},
        {"measure_date": "2026-12-16T02:00:00Z", "TA": -1.0, "TSS": -6.0, "RH": 85.0, "VW": 1.5},
    ]
    phys = _extract_overnight_physics(m_data)
    assert phys["daytime_ta_max_c"] == 2.5
    assert phys["overnight_tss_min_c"] == -6.0
    assert phys["overnight_wind_max_kmh"] == 5.4


def test_imis_30min_alias_parsing():
    from freeride_brief.fetchers.slf_imis import _extract_overnight_physics

    m_data = [
        {"measure_date": "2026-12-16T14:00:00Z", "TA_30MIN_MEAN": 5.9, "TSS_30MIN_MEAN": -1.2, "RH_30MIN_MEAN": 50.0, "VW_30MIN_MEAN": 2.0},
        {"measure_date": "2026-12-16T02:00:00Z", "TA_30MIN_MEAN": -0.5, "TSS_30MIN_MEAN": -5.5, "RH_30MIN_MEAN": 80.0, "VW_30MIN_MEAN": 1.0},
    ]
    phys = _extract_overnight_physics(m_data)
    assert phys["daytime_ta_max_c"] == 5.9
    assert phys["overnight_tss_min_c"] == -5.5
    assert phys["overnight_wind_max_kmh"] == 3.6


def test_imis_daytime_tss_max_extracts_zurich_10_to_16_only():
    from freeride_brief.fetchers.slf_imis import _extract_overnight_physics

    m_data = [
        # Cold air + sunny snow surface at 14:00+01:00 (inside 10..16 Zurich)
        {"measure_date": "2026-12-15T14:00:00+01:00", "TA": -3.0, "TSS": 0.0, "RH": 45.0, "VW": 1.0},
        # Morning 08:00+01:00 (outside 10..16 Zurich) — ignored even though TSS is higher
        {"measure_date": "2026-12-15T08:00:00+01:00", "TA": -2.0, "TSS": 1.5, "RH": 50.0, "VW": 1.0},
        # Overnight 02:00+01:00 (outside 10..16 Zurich)
        {"measure_date": "2026-12-16T02:00:00+01:00", "TA": -4.0, "TSS": -7.2, "RH": 75.0, "VW": 1.0},
    ]
    phys = _extract_overnight_physics(m_data)
    assert phys["daytime_ta_max_c"] == -2.0
    assert phys["daytime_tss_max_c"] == 0.0
    assert phys["overnight_tss_min_c"] == -7.2



def test_get_with_retry_succeeds_after_transient_failures(monkeypatch):
    import httpx
    from freeride_brief.fetchers._http import get_with_retry

    sleeps: list[float] = []
    monkeypatch.setattr("freeride_brief.fetchers._http.time.sleep", lambda s: sleeps.append(s))

    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.RemoteProtocolError("Server disconnected")
        if attempts == 2:
            raise httpx.ReadTimeout("timed out")
        return httpx.Response(200, json={"ok": True})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    resp = get_with_retry(client, "https://example.test/data")
    assert resp.status_code == 200
    assert attempts == 3
    assert sleeps == [1.0, 2.5]


def test_get_with_retry_fails_fast_on_404(monkeypatch):
    import httpx
    from freeride_brief.fetchers._http import get_with_retry

    sleeps: list[float] = []
    monkeypatch.setattr("freeride_brief.fetchers._http.time.sleep", lambda s: sleeps.append(s))

    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(404, text="Not Found")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    resp = get_with_retry(client, "https://example.test/missing")
    assert resp.status_code == 404
    assert attempts == 1
    assert sleeps == []


def test_slf_bulletin_recovers_from_read_timeout():
    import httpx
    from freeride_brief.fetchers.slf_avalanche import fetch_slf_bulletin

    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ReadTimeout("timed out")
        return httpx.Response(
            200,
            json={
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [[[8.2, 46.7], [8.6, 46.7], [8.6, 46.9], [8.2, 46.9], [8.2, 46.7]]],
                        },
                        "properties": {
                            "regions": [{"regionID": "CH-1222", "name": "Engelberg"}],
                            "dangerRatings": [{"mainValue": "considerable", "elevation": {"lowerBound": "1800"}}],
                            "avalancheProblems": [],
                        },
                    }
                ],
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    bulletin, warnings = fetch_slf_bulletin(client=client)
    assert bulletin is not None
    assert bulletin.danger_rating == 3
    assert warnings == []
    assert attempts == 2
