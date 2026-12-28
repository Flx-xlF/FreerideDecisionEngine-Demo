"""Unit tests for Gemini model cascade and retry logic in synthesizer.py."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import httpx

from freeride_brief.config import Settings
from freeride_brief.models import (
    AnalyticsSummary,
    FreerideSnapshot,
    SnowfallRollup,
    TacticalVerdict,
)
from freeride_brief.synthesizer import synthesize_brief


def _make_snapshot() -> FreerideSnapshot:
    snow = SnowfallRollup(h24_cm=15.0, h48_cm=25.0, h72_cm=30.0, h144_cm=45.0)
    analytics = AnalyticsSummary(
        truebsee_snow=snow,
        stand_snow=snow,
        titlis_snow=snow,
        wind_hold_risk="Low",
        max_gust_kmh=30.0,
        snow_quality_flag="Dry / Cold Powder",
        freezing_level_m=1200.0,
        bluebird_alert=True,
        alpspass_pivots=[],
        aspect_loading_note="Test aspect note.",
    )
    return FreerideSnapshot(
        mode="tactical",
        generated_at=datetime.now(timezone.utc),
        forecasts={},
        analytics=analytics,
    )


def _make_response(model_version: str = "gemini-flash-latest-001") -> SimpleNamespace:
    verdict = TacticalVerdict(
        verdict="GO",
        headline="Good powder conditions.",
        executive_summary=["15 cm fresh snow."],
        webcam_assessment="Clear visibility.",
        terrain_and_touring_notes="Watch wind-loaded N/NE aspects.",
        alpspass_recommendation="Stay in Engelberg.",
    )
    return SimpleNamespace(
        text=verdict.model_dump_json(),
        model_version=model_version,
        usage_metadata=SimpleNamespace(
            prompt_token_count=100,
            candidates_token_count=50,
            total_token_count=150,
        ),
    )


class _FakeAPIError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(f"{code} {message}")
        self.code = code


def test_503_fails_fast_and_cascades_to_second_model():
    snapshot = _make_snapshot()
    settings = Settings(
        gemini_api_key="test-key",
        gemini_model_cascade="model-a,model-b",
    )

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        _FakeAPIError(503, "503 UNAVAILABLE"),
        _make_response("model-b-v1"),
    ]

    with (
        patch("freeride_brief.synthesizer.genai.Client", return_value=mock_client),
        patch("freeride_brief.synthesizer.time.sleep") as mock_sleep,
    ):
        verdict, usage = synthesize_brief(snapshot, settings)

    assert verdict.verdict == "GO"
    assert usage.model == "model-b-v1"
    assert usage.total_tokens == 150
    assert mock_client.models.generate_content.call_count == 2
    mock_sleep.assert_not_called()


def test_429_immediately_cascades_without_retry():
    snapshot = _make_snapshot()
    settings = Settings(
        gemini_api_key="test-key",
        gemini_model_cascade="model-a,model-b",
    )

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        _FakeAPIError(429, "RESOURCE_EXHAUSTED"),
        _make_response("model-b-v1"),
    ]

    with (
        patch("freeride_brief.synthesizer.genai.Client", return_value=mock_client),
        patch("freeride_brief.synthesizer.time.sleep") as mock_sleep,
    ):
        verdict, usage = synthesize_brief(snapshot, settings)

    assert verdict.verdict == "GO"
    assert usage.model == "model-b-v1"
    assert mock_client.models.generate_content.call_count == 2
    mock_sleep.assert_not_called()


def test_all_models_fail_returns_fallback_verdict():
    snapshot = _make_snapshot()
    settings = Settings(
        gemini_api_key="test-key",
        gemini_model_cascade="model-a,model-b",
    )

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        _FakeAPIError(429, "quota exceeded"),
        _FakeAPIError(403, "permission denied"),
    ]

    with (
        patch("freeride_brief.synthesizer.genai.Client", return_value=mock_client),
        patch("freeride_brief.synthesizer.time.sleep"),
    ):
        verdict, usage = synthesize_brief(snapshot, settings)

    assert verdict.verdict == "MARGINAL"
    assert "Gemini cascade failed" in verdict.headline
    assert "model-a" in verdict.headline
    assert "model-b" in verdict.headline
    assert usage.total_tokens == 0


def test_timeout_immediately_cascades_to_next_model():
    snapshot = _make_snapshot()
    settings = Settings(
        gemini_api_key="test-key",
        gemini_model_cascade="model-a,model-b",
        gemini_timeout_s=15.0,
    )

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        httpx.ReadTimeout("timed out"),
        _make_response("model-b-v1"),
    ]

    with (
        patch("freeride_brief.synthesizer.genai.Client", return_value=mock_client) as mock_client_cls,
        patch("freeride_brief.synthesizer.time.sleep") as mock_sleep,
    ):
        verdict, usage = synthesize_brief(snapshot, settings)

    assert verdict.verdict == "GO"
    assert usage.model == "model-b-v1"
    assert mock_client.models.generate_content.call_count == 2
    mock_sleep.assert_not_called()
    http_opts = mock_client_cls.call_args.kwargs["http_options"]
    assert http_opts.timeout == 15_000
    assert http_opts.retry_options.attempts == 1


def test_504_deadline_exceeded_fails_fast_without_retry():
    snapshot = _make_snapshot()
    settings = Settings(
        gemini_api_key="test-key",
        gemini_model_cascade="model-a,model-b",
    )

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        _FakeAPIError(504, "DEADLINE_EXCEEDED: deadline expired"),
        _make_response("model-b-v1"),
    ]

    with (
        patch("freeride_brief.synthesizer.genai.Client", return_value=mock_client),
        patch("freeride_brief.synthesizer.time.sleep") as mock_sleep,
    ):
        verdict, usage = synthesize_brief(snapshot, settings)

    assert verdict.verdict == "GO"
    assert usage.model == "model-b-v1"
    assert mock_client.models.generate_content.call_count == 2
    mock_sleep.assert_not_called()


def test_deterministic_book_pto_gate_downgrades_on_low_confidence():
    from freeride_brief.synthesizer import _apply_strategic_pto_gate
    from freeride_brief.models import AnalyticsSummary, FreerideSnapshot, StormConfidence, StrategicVerdict

    snap = FreerideSnapshot(
        mode="strategic",
        generated_at="2026-12-16T18:00:00+01:00",
        analytics=AnalyticsSummary(
            storm_confidence=StormConfidence(
                h72_p25_cm=2.0,
                h72_p50_cm=8.0,
                h72_p75_cm=14.0,
                h144_p25_cm=5.0,
                h144_p50_cm=15.0,
                h144_p75_cm=25.0,
                prob_72h_ge_15cm=10.0,
                prob_72h_ge_30cm=0.0,
                confidence_tier="LOW",
            )
        ),
    )
    verdict = StrategicVerdict(
        verdict="BOOK PTO",
        headline="Big storm maybe",
        executive_summary=["Looks interesting"],
        terrain_and_touring_notes="All aspects",
        alpspass_recommendation="Stay",
        bluebird_outlook="Maybe",
        risk_flags=[],
    )
    gated = _apply_strategic_pto_gate(snap, verdict)
    assert gated.verdict == "WATCH"
    assert any("LOW" in line for line in gated.executive_summary)


def test_synthesize_brief_prompt_is_compact_and_excludes_redundant_fields(monkeypatch):
    from freeride_brief.config import Settings
    from freeride_brief.models import (
        AnalyticsSummary,
        FreerideSnapshot,
        IMISStationReading,
        MeteoSwissObservation,
        SLFAvalancheBulletin,
        TacticalVerdict,
        TitlisLiveStatus,
        WebcamSnapshot,
    )
    from freeride_brief.synthesizer import synthesize_brief

    captured = {}

    class _FakeUsage:
        prompt_token_count = 100
        candidates_token_count = 50
        total_token_count = 150

    class _FakeResp:
        text = TacticalVerdict(
            verdict="GO",
            headline="Powder day",
            executive_summary=["Good snow"],
            terrain_and_touring_notes="North aspects",
            intraday_plan="Morning",
            alpspass_recommendation="Titlis",
            webcam_assessment="Clear visibility",
            risk_flags=[],
        ).model_dump_json()
        usage_metadata = _FakeUsage()

    class _FakeModels:
        def generate_content(self, **kwargs):
            captured["contents"] = kwargs["contents"]
            return _FakeResp()

    class _FakeClient:
        def __init__(self, **kwargs):
            self.models = _FakeModels()

    monkeypatch.setattr("freeride_brief.synthesizer.genai.Client", _FakeClient)

    snap = FreerideSnapshot(
        mode="tactical",
        generated_at="2026-12-17T06:00:00+01:00",
        slf_bulletin=SLFAvalancheBulletin(danger_level=2, danger_level_text="Moderate"),
        meteoswiss_titlis=MeteoSwissObservation(station_id="TIT", station_name="Titlis", timestamp="2026-12-17T06:00:00+01:00"),
        meteoswiss_lugano=MeteoSwissObservation(station_id="LUG", station_name="Lugano", timestamp="2026-12-17T06:00:00+01:00"),
        meteoswiss_north_foehn=MeteoSwissObservation(station_id="ALT", station_name="Altdorf", timestamp="2026-12-17T06:00:00+01:00"),
        imis_stations=[IMISStationReading(station_code="TIT2", station_name="Titlis IMIS", timestamp="2026-12-17T06:00:00+01:00")],
        titlis_live=TitlisLiveStatus(
            source_url="https://example.com",
            webcams=[WebcamSnapshot(name="cam1", url="https://example.com/1.jpg", image_bytes=b"abc")],
        ),
        analytics=AnalyticsSummary(tactical_fresh_24h_cm=15.0),
    )

    settings = Settings(gemini_api_key="test-key")
    synthesize_brief(snap, settings)

    prompt_text = captured["contents"][0]
    assert '\n  "' not in prompt_text
    assert ":null" not in prompt_text
    for omitted in (
        "meteoswiss_titlis",
        "meteoswiss_lugano",
        "meteoswiss_north_foehn",
        "imis_stations",
        '"webcams"',
        '"source_url"',
    ):
        assert omitted not in prompt_text
    assert '"analytics"' in prompt_text
    assert '"slf_bulletin"' in prompt_text
    assert len(captured["contents"]) == 2


def test_strategic_gemini_context_excludes_today_only_fields(monkeypatch):
    import json
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from freeride_brief.models import AnalyticsSummary, FreerideSnapshot, SnowfallRollup, StrategicVerdict
    from freeride_brief.synthesizer import synthesize_brief
    from freeride_brief.config import Settings

    captured_prompt = {}

    class _FakeUsage:
        prompt_token_count = 10
        candidates_token_count = 10
        total_token_count = 20

    class _FakeResp:
        text = StrategicVerdict(
            verdict="WATCH",
            confidence="MEDIUM",
            headline="Storm watch",
            executive_summary=["Day 4-6 storm."],
            terrain_and_touring_notes="Watch days 4-6.",
            alpspass_recommendation="Stay Engelberg.",
        ).model_dump_json()
        usage_metadata = _FakeUsage()

    class _FakeModels:
        def generate_content(self, model, contents, config):
            captured_prompt["text"] = contents
            return _FakeResp()

    class _FakeClient:
        def __init__(self, **kwargs):
            self.models = _FakeModels()

    monkeypatch.setattr("freeride_brief.synthesizer.genai.Client", _FakeClient)
    snapshot = FreerideSnapshot(
        mode="strategic",
        generated_at=datetime(2026, 12, 17, 7, 30, tzinfo=ZoneInfo("Europe/Zurich")),
        analytics=AnalyticsSummary(
            truebsee_snow=SnowfallRollup(),
            stand_snow=SnowfallRollup(),
            snow_quality_flag="Melt-Freeze / Crust",
            freezing_level_range_m=(1200, 1600),
            wind_hold_risk="Low",
            max_gust_kmh=25.0,
            visibility_recommendation="Flat light",
        ),
    )
    settings = Settings(gemini_api_key="test-key")
    synthesize_brief(snapshot, settings)
    prompt_text = captured_prompt["text"]
    assert "elevation_matrix" not in prompt_text
    assert "visibility_recommendation" not in prompt_text
    assert "snow_quality_flag" not in prompt_text


def test_synthesizer_formats_slf_problems_and_includes_grounding_bans(monkeypatch):
    from freeride_brief.models import SLFAvalancheBulletin

    captured = {}

    class _FakeUsage:
        prompt_token_count = 10
        candidates_token_count = 10
        total_token_count = 20

    class _FakeResp:
        text = '{"verdict":"HOLD","confidence":"MEDIUM","headline":"Watch wind slab","summary_bullets":["Wind slab on leeward slopes"],"terrain_aspect_notes":"Steinberg"}'
        usage_metadata = _FakeUsage()

    class _FakeModels:
        def generate_content(self, **kwargs):
            captured["contents"] = kwargs["contents"]
            return _FakeResp()

    class _FakeClient:
        def __init__(self, **kwargs):
            self.models = _FakeModels()

    monkeypatch.setattr("freeride_brief.synthesizer.genai.Client", _FakeClient)

    snap = FreerideSnapshot(
        mode="tactical",
        generated_at="2026-12-17T06:00:00+01:00",
        slf_bulletin=SLFAvalancheBulletin(
            danger_rating=2,
            problems=["wind_slab", "gliding_snow"],
        ),
        analytics=AnalyticsSummary(tactical_fresh_24h_cm=15.0),
    )

    synthesize_brief(snap, Settings(gemini_api_key="test-key"))
    prompt_text = captured["contents"][0]

    assert '"Wind Slab"' in prompt_text
    assert '"Gliding Snow"' in prompt_text
    assert '"wind_slab"' not in prompt_text
    assert '"gliding_snow"' not in prompt_text
    assert "slf_bulletin.snowpack_stability" in prompt_text
    assert "melt-freeze crust development" in prompt_text


def test_strategic_prompt_includes_confidence_alignment_day7_14_and_slf_ban(monkeypatch):
    from freeride_brief.models import SLFAvalancheBulletin, StrategicVerdict

    captured = {}

    class _FakeUsage:
        prompt_token_count = 10
        candidates_token_count = 10
        total_token_count = 20

    class _FakeResp:
        text = StrategicVerdict(
            verdict="WATCH",
            confidence="MEDIUM",
            headline="Medium-confidence mid-week storm window",
            executive_summary=["72h-144h storm signal with medium ensemble confidence."],
            best_pto_days=[],
            alpspass_recommendation="Engelberg leads.",
            terrain_and_touring_notes="Wind slab on leeward slopes.",
        ).model_dump_json()
        usage_metadata = _FakeUsage()

    class _FakeModels:
        def generate_content(self, **kwargs):
            captured["contents"] = kwargs["contents"]
            return _FakeResp()

    class _FakeClient:
        def __init__(self, **kwargs):
            self.models = _FakeModels()

    monkeypatch.setattr("freeride_brief.synthesizer.genai.Client", _FakeClient)

    snap = FreerideSnapshot(
        mode="strategic",
        generated_at="2026-12-17T06:00:00+01:00",
        slf_bulletin=SLFAvalancheBulletin(
            danger_rating=2,
            problems=["wind_slab", "gliding_snow"],
        ),
        analytics=AnalyticsSummary(tactical_fresh_24h_cm=15.0),
    )

    synthesize_brief(snap, Settings(gemini_api_key="test-key"))
    prompt_text = captured["contents"][0]

    assert "ENSEMBLE CONFIDENCE ALIGNMENT" in prompt_text
    assert "analytics.storm_confidence.confidence_tier" in prompt_text
    assert "Day 7–14" in prompt_text
    assert "d7_10" in prompt_text
    assert "NEVER mention 'Föhn'" in prompt_text
    assert '"Wind Slab"' in prompt_text
    assert '"wind_slab"' not in prompt_text
    assert "slf_bulletin.snowpack_stability" in prompt_text
    assert "slf_bulletin.snowpack_stability" in prompt_text


def test_default_model_cascade_uses_helium_and_hydrogen():
    settings = Settings(gemini_model_cascade="", gemini_model="")
    cascade = settings.get_model_cascade()
    assert cascade == [
        "gemini-helium",
        "gemini-4-hydrogen",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
    ]
    assert "gemini-3.8-flash" not in cascade
    assert "gemini-3.5-flash" not in cascade
    assert settings.gemini_timeout_s == 60.0


def test_helium_and_hydrogen_use_thinking_level_medium_without_temperature():
    from google.genai import types

    snapshot = _make_snapshot()
    for model_id in ("gemini-helium", "gemini-4-hydrogen"):
        settings = Settings(
            gemini_api_key="test-key",
            gemini_model_cascade=model_id,
        )
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = _make_response(model_id)

        with patch("freeride_brief.synthesizer.genai.Client", return_value=mock_client):
            verdict, usage = synthesize_brief(snapshot, settings)

        assert verdict.verdict == "GO"
        assert usage.model == model_id
        cfg = mock_client.models.generate_content.call_args.kwargs["config"]
        assert cfg.temperature is None
        assert cfg.max_output_tokens == 8192
        assert cfg.thinking_config is not None
        assert cfg.thinking_config.thinking_level == types.ThinkingLevel.MEDIUM
        assert cfg.thinking_config.thinking_budget is None


def test_flash_lite_omits_temperature_and_thinking_config():
    snapshot = _make_snapshot()
    settings = Settings(
        gemini_api_key="test-key",
        gemini_model_cascade="gemini-3.5-flash-lite",
    )
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = _make_response("gemini-3.5-flash-lite")

    with patch("freeride_brief.synthesizer.genai.Client", return_value=mock_client):
        verdict, usage = synthesize_brief(snapshot, settings)

    assert verdict.verdict == "GO"
    assert usage.model == "gemini-3.5-flash-lite"
    cfg = mock_client.models.generate_content.call_args.kwargs["config"]
    assert cfg.temperature is None
    assert cfg.max_output_tokens == 1500
    assert cfg.thinking_config is None


def test_thoughts_token_count_tracked_and_billed():
    from freeride_brief.config import MODEL_PRICING_USD_PER_1M, USD_TO_CHF
    from freeride_brief.models import TokenUsage
    from freeride_brief.synthesizer import _estimate_cost

    snapshot = _make_snapshot()
    settings = Settings(
        gemini_api_key="test-key",
        gemini_model_cascade="gemini-helium",
    )

    resp_with_thoughts = _make_response("gemini-helium")
    resp_with_thoughts.usage_metadata = MagicMock(
        prompt_token_count=1000,
        candidates_token_count=500,
        thoughts_token_count=2000,
        total_token_count=3500,
    )
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = resp_with_thoughts

    with patch("freeride_brief.synthesizer.genai.Client", return_value=mock_client):
        _, usage = synthesize_brief(snapshot, settings)

    in_price, out_price = MODEL_PRICING_USD_PER_1M["gemini-helium"]
    expected_usd = round(
        (1000 / 1_000_000) * in_price + (2500 / 1_000_000) * out_price, 6
    )
    expected_chf = round(expected_usd * USD_TO_CHF, 6)

    assert usage.thoughts_tokens == 2000
    assert usage.output_tokens == 500
    assert usage.total_tokens == 3500
    assert usage.estimated_cost_usd == expected_usd
    assert usage.estimated_cost_chf == expected_chf

    # Missing/None thoughts_token_count defaults to 0
    resp_none = _make_response("gemini-helium")
    resp_none.usage_metadata = MagicMock(
        prompt_token_count=1000,
        candidates_token_count=500,
        thoughts_token_count=None,
        total_token_count=1500,
    )
    mock_client.models.generate_content.return_value = resp_none
    with patch("freeride_brief.synthesizer.genai.Client", return_value=mock_client):
        _, usage_none = synthesize_brief(snapshot, settings)
    assert usage_none.thoughts_tokens == 0
    assert usage_none.total_tokens == 1500

    # 3-arg _estimate_cost still works and TokenUsage loads legacy dicts cleanly
    usd3, chf3 = _estimate_cost("gemini-helium", 1000, 500)
    assert usd3 == usage_none.estimated_cost_usd
    assert chf3 == usage_none.estimated_cost_chf
    legacy = TokenUsage.model_validate(
        {"prompt_tokens": 10, "output_tokens": 20, "total_tokens": 30}
    )
    assert legacy.thoughts_tokens == 0


def test_empty_titlis_live_omitted_from_morning_confirm_prompt():
    from freeride_brief.models import TitlisLiveStatus, WebcamSnapshot

    assert TitlisLiveStatus().source_url == "https://www.titlis.ch/en/live"

    snapshot = _make_snapshot()
    snapshot.is_evening_preview = False
    snapshot.titlis_live = TitlisLiveStatus(
        lifts=[],
        live_ticker=None,
        webcams=[WebcamSnapshot(name="cam1", url="https://example.com/1.jpg", image_bytes=b"abc")],
    )
    settings = Settings(gemini_api_key="test-key", gemini_model_cascade="model-a")

    captured = {}
    mock_client = MagicMock()

    def _capture(**kwargs):
        captured["contents"] = kwargs["contents"]
        return _make_response("model-a")

    mock_client.models.generate_content.side_effect = _capture

    with patch("freeride_brief.synthesizer.genai.Client", return_value=mock_client):
        synthesize_brief(snapshot, settings)

    prompt_text = captured["contents"][0]
    assert '"titlis_live"' not in prompt_text
    assert "live morning lift ops" not in prompt_text
    assert "live Brunni lift ops (Titlis lift status is link-only" in prompt_text


def test_tactical_live_wind_guard_prepends_deduplicates_and_skips_preview():
    from freeride_brief.synthesizer import _apply_verdict_guards

    warning = "Live Titlis gust 65 km/h (Moderate tier) exceeds forecast Low (43 km/h) — verify Titlis Live for upper-lift holds."
    snap = _make_snapshot()
    snap.is_evening_preview = False
    snap.analytics.live_wind_warning = warning

    verdict = TacticalVerdict(
        verdict="MARGINAL",
        headline="Watch summit wind.",
        executive_summary=["Cold packed snow on Stand."],
        webcam_assessment="Clear at Titlis 3020m.",
        intraday_plan="Stick to sheltered Jochpass early.",
        terrain_and_touring_notes="Watch leeward slabs.",
        alpspass_recommendation="Stay local.",
    )
    guarded = _apply_verdict_guards(snap, verdict)
    assert guarded.executive_summary[0] == f"⚠️ {warning}"

    # Does not duplicate when already mentioned
    already = verdict.model_copy(
        update={"executive_summary": ["Live Titlis gust 65 km/h exceeds forecast Low tier."]}
    )
    guarded_already = _apply_verdict_guards(snap, already)
    assert len(guarded_already.executive_summary) == 1

    # Skips evening preview
    eve_snap = snap.model_copy(update={"is_evening_preview": True})
    eve_verdict = verdict.model_copy(update={"executive_summary": ["Cold packed snow on Stand."]})
    guarded_eve = _apply_verdict_guards(eve_snap, eve_verdict)
    assert guarded_eve.executive_summary == ["Cold packed snow on Stand."]


def test_tactical_crust_guard_prepends_and_deduplicates():
    from freeride_brief.models import SurfacePhysicsSummary
    from freeride_brief.synthesizer import _apply_verdict_guards

    for flag in (
        "Refrozen Crust (Breakable Risk)",
        "Mid-Mountain Refreeze Crust (below ~2100m)",
    ):
        snap = _make_snapshot()
        snap.analytics.surface_physics = SurfacePhysicsSummary(
            overnight_refreeze_flag=flag,
            refreeze_detail="TIT2 overnight TSS min -6.5°C",
        )
        verdict = TacticalVerdict(
            verdict="MARGINAL",
            headline="Variable conditions.",
            executive_summary=["Sunny morning on Stand."],
            webcam_assessment="Clear.",
            intraday_plan="Ski high early.",
            terrain_and_touring_notes="Watch wind slabs.",
            alpspass_recommendation="Stay local.",
        )
        guarded = _apply_verdict_guards(snap, verdict)
        assert guarded.executive_summary[0].startswith("⚠️ Overnight crust risk:")
        assert flag in guarded.executive_summary[0]

        already = verdict.model_copy(
            update={"executive_summary": ["Expect refrozen crust below 2100m."]}
        )
        guarded_already = _apply_verdict_guards(snap, already)
        assert len(guarded_already.executive_summary) == 1


def test_tactical_prompt_includes_verdict_coherence_and_no_guide_prefix(monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from freeride_brief.config import Settings
    from freeride_brief.models import AnalyticsSummary, FreerideSnapshot
    from freeride_brief.synthesizer import synthesize_brief

    captured = {}

    class _FakeUsage:
        prompt_token_count = 10
        candidates_token_count = 10
        total_token_count = 20

    class _FakeResp:
        text = (
            '{"verdict":"NO-GO","headline":"Wind hold and rain crust",'
            '"executive_summary":["High winds all day."],'
            '"webcam_assessment":"Whiteout.",'
            '"intraday_plan":"Abort Engelberg; consider calmer AlpsPass alternative.",'
            '"terrain_and_touring_notes":"Skip.",'
            '"alpspass_recommendation":"Check Andermatt."}'
        )
        usage_metadata = _FakeUsage()

    class _FakeModels:
        def generate_content(self, **kwargs):
            captured["text"] = kwargs["contents"][0]
            return _FakeResp()

    class _FakeClient:
        def __init__(self, **kwargs):
            self.models = _FakeModels()

    monkeypatch.setattr("freeride_brief.synthesizer.genai.Client", _FakeClient)
    snap = FreerideSnapshot(
        mode="tactical",
        generated_at=datetime(2026, 12, 28, 7, 30, tzinfo=ZoneInfo("Europe/Zurich")),
        analytics=AnalyticsSummary(),
    )
    synthesize_brief(snap, Settings(gemini_api_key="test-key"))
    prompt = captured["text"]
    assert "VERDICT COHERENCE (NO-GO & CRUST):" in prompt
    assert "Do NOT start field_report_summary with 'Engelberg.guide'" in prompt
