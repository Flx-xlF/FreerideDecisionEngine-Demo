from freeride_brief.config import DEFAULT_GEMINI_MODEL_CASCADE, Settings


def test_empty_gemini_model_cascade_falls_back_to_default() -> None:
    settings = Settings(gemini_model_cascade="")
    cascade = settings.get_model_cascade()
    assert cascade == DEFAULT_GEMINI_MODEL_CASCADE.split(",")
    assert len(cascade) == 5
    assert cascade[0] == "gemini-helium"
    assert "gemini-2.5-flash" not in cascade
    assert "gemini-3.8-flash" not in cascade
    assert "gemini-3.5-flash" not in cascade
    assert settings.gemini_timeout_s == 60.0
    assert settings.http_timeout_s == 25.0


def test_guide_extractor_models_default_and_dedup() -> None:
    assert Settings(guide_extractor_models="").get_guide_extractor_models() == [
        "gemini-3.5-flash-lite",
        "gemini-flash-lite-latest",
        "gemini-3.1-flash-lite",
    ]
    assert Settings(
        guide_extractor_models="gemini-4-flash-lite, gemini-flash-lite-latest, gemini-4-flash-lite"
    ).get_guide_extractor_models() == [
        "gemini-4-flash-lite",
        "gemini-flash-lite-latest",
    ]
