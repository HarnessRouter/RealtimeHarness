"""A harness's `languages`: what callers speak, given to the provider that transcribes them."""
import pytest

from realtime_harness.config import ConfigError, HarnessConfig, languages_of, transcription_language


def test_languages_are_read_from_a_list_or_one_string_in_order_once():
    assert languages_of(["en-US", " es-US ", "en-US", ""]) == ["en-US", "es-US"]
    assert languages_of("en-US, fr") == ["en-US", "fr"]
    assert languages_of(None) == [] and languages_of("") == []
    assert HarnessConfig.from_dict({"id": "desk", "languages": ["cmn-CN"]}).languages == ["cmn-CN"]
    assert HarnessConfig.from_dict({"id": "desk"}).languages == []


@pytest.mark.parametrize("bad", [["english"], ["en_US"], ["en-US; drop"], [{"code": "en"}], 7])
def test_a_language_that_is_not_a_code_is_refused(bad):
    with pytest.raises(ConfigError):
        HarnessConfig.from_dict({"id": "desk", "languages": bad})


def test_the_openai_transcription_language_is_the_first_codes_two_letter_form():
    assert transcription_language(["en-US", "es-US"]) == "en"
    assert transcription_language(["ES"]) == "es"
    assert transcription_language(["cmn-CN"]) == "zh" and transcription_language(["yue-HK"]) == "zh"
    assert transcription_language(["fil-PH"]) is None
    assert transcription_language([]) is None


def test_what_a_harness_may_name_is_bounded_before_any_code_is_read():
    """A list of 100,000 distinct codes (or a long string, or a long code) is refused at once: reading each one, deduping
    as it went, took seconds."""
    import time
    import pytest
    many = [f"aa-{i:05d}" for i in range(100_000)]
    t = time.perf_counter()
    with pytest.raises(ConfigError, match="at most 32"):
        languages_of(many)
    with pytest.raises(ConfigError, match="at most 512"):
        languages_of(",".join(many))
    assert time.perf_counter() - t < 0.1
    thirty_two = [f"aa-{i:04d}" for i in range(32)]
    assert languages_of(thirty_two) == thirty_two
    with pytest.raises(ConfigError, match="at most 32"):
        languages_of(thirty_two + ["bb"])
    for bad in (["en-" + "-".join(["abcdefgh"] * 4)], ["e" * 1_000_000], [{"a": 1}], [7]):
        with pytest.raises(ConfigError):
            languages_of(bad)

