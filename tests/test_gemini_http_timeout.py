"""The shared CUSTOM_*_TIMEOUT seconds reach google-genai as milliseconds.

``HttpOptions.timeout`` is documented in milliseconds; passing the configured
seconds through unchanged made a 900 s read timeout a 0.9 s one.
"""

from unittest.mock import patch

import pytest

from providers.gemini import GeminiModelProvider

TIMEOUT_VARS = ("CUSTOM_CONNECT_TIMEOUT", "CUSTOM_READ_TIMEOUT", "CUSTOM_WRITE_TIMEOUT", "CUSTOM_POOL_TIMEOUT")


@pytest.fixture
def no_timeout_vars(monkeypatch):
    for name in TIMEOUT_VARS:
        monkeypatch.delenv(name, raising=False)


def test_configured_seconds_reach_the_client_as_milliseconds(no_timeout_vars, monkeypatch):
    monkeypatch.setenv("CUSTOM_READ_TIMEOUT", "900")
    provider = GeminiModelProvider(api_key="test-key")

    with patch("providers.gemini.genai.Client") as client, patch("providers.gemini.types.HttpOptions") as options:
        assert provider.client is client.return_value

    options.assert_called_once_with(timeout=900000)
    client.assert_called_once_with(api_key="test-key", http_options=options.return_value)


def test_largest_value_wins_and_is_an_int(no_timeout_vars, monkeypatch):
    monkeypatch.setenv("CUSTOM_CONNECT_TIMEOUT", "45.5")
    monkeypatch.setenv("CUSTOM_WRITE_TIMEOUT", "120")

    timeout = GeminiModelProvider(api_key="test-key")._timeout_override

    assert timeout == 120000
    assert isinstance(timeout, int)


def test_unset_variables_pass_no_http_options(no_timeout_vars):
    provider = GeminiModelProvider(api_key="test-key")

    assert provider._timeout_override is None
    with patch("providers.gemini.genai.Client") as client:
        assert provider.client is client.return_value
    client.assert_called_once_with(api_key="test-key")


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "1e400", "1e306"])
def test_non_finite_values_are_ignored_like_other_invalid_ones(no_timeout_vars, monkeypatch, caplog, value):
    monkeypatch.setenv("CUSTOM_READ_TIMEOUT", value)

    assert GeminiModelProvider(api_key="test-key")._timeout_override is None
    assert f"Invalid CUSTOM_READ_TIMEOUT value '{value}'" in caplog.text


def test_a_sub_millisecond_timeout_does_not_become_no_timeout(no_timeout_vars, monkeypatch):
    monkeypatch.setenv("CUSTOM_READ_TIMEOUT", "0.0005")

    assert GeminiModelProvider(api_key="test-key")._timeout_override == 1
