"""Tests covering shared retry behaviour for providers."""

from types import SimpleNamespace

import pytest

from providers.openai import OpenAIModelProvider


def _mock_chat_response(content: str = "retry success") -> SimpleNamespace:
    """Create a minimal chat completion response for tests."""

    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    message = SimpleNamespace(content=content)
    choice = SimpleNamespace(message=message, finish_reason="stop")
    return SimpleNamespace(choices=[choice], model="gpt-4.1", id="resp-1", created=123, usage=usage)


async def test_openai_provider_retries_on_transient_error(monkeypatch):
    """Provider should retry once for retryable errors and eventually succeed."""

    async def _noop_sleep(_delay):
        return None

    monkeypatch.setattr("providers.base.asyncio.sleep", _noop_sleep)

    provider = OpenAIModelProvider(api_key="test-key")

    attempts = {"count": 0}

    async def create_completion(**kwargs):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("temporary network interruption")
        return _mock_chat_response("second attempt response")

    provider._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create_completion)),
        responses=SimpleNamespace(create=lambda **_: None),
    )

    result = await provider.generate_content("hello", "gpt-4.1")

    assert attempts["count"] == 2, "Expected a retry before succeeding"
    assert result.content == "second attempt response"


async def test_openai_provider_bails_on_non_retryable_error(monkeypatch):
    """Provider should stop immediately when the error is marked non-retryable."""

    async def _noop_sleep(_delay):
        return None

    monkeypatch.setattr("providers.base.asyncio.sleep", _noop_sleep)

    provider = OpenAIModelProvider(api_key="test-key")

    attempts = {"count": 0}

    async def create_completion(**kwargs):
        attempts["count"] += 1
        raise RuntimeError("context length exceeded 429")

    provider._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create_completion)),
        responses=SimpleNamespace(create=lambda **_: None),
    )

    monkeypatch.setattr(
        OpenAIModelProvider,
        "_is_error_retryable",
        lambda self, error: False,
    )

    with pytest.raises(RuntimeError) as excinfo:
        await provider.generate_content("hello", "gpt-4.1")

    assert "after 1 attempt" in str(excinfo.value)
    assert attempts["count"] == 1


class _StatusError(Exception):
    """Stand-in for an SDK error that carries an HTTP status attribute."""

    def __init__(self, message: str, **attrs):
        super().__init__(message)
        for name, value in attrs.items():
            setattr(self, name, value)


def _classifiers():
    """Each provider's classifier, plus the base one applied to a concrete provider."""
    from providers.base import ModelProvider
    from providers.gemini import GeminiModelProvider

    openai_provider = OpenAIModelProvider(api_key="test-key")
    gemini_provider = GeminiModelProvider(api_key="test-key")
    return {
        "base": lambda error: ModelProvider._is_error_retryable(openai_provider, error),
        "openai_compatible": openai_provider._is_error_retryable,
        "gemini": gemini_provider._is_error_retryable,
    }


@pytest.mark.parametrize("classifier", ["base", "openai_compatible", "gemini"])
def test_permanent_4xx_is_not_retried_even_when_its_text_mentions_500(classifier):
    error = _StatusError("Error code: 400 - request id 500abc: invalid request", status_code=400)
    assert _classifiers()[classifier](error) is False


@pytest.mark.parametrize("classifier", ["base", "openai_compatible", "gemini"])
def test_5xx_status_is_retried_whatever_the_text_says(classifier):
    error = _StatusError("upstream rejected the request", status_code=503)
    assert _classifiers()[classifier](error) is True


@pytest.mark.parametrize("classifier", ["base", "openai_compatible", "gemini"])
def test_network_error_without_a_status_still_retries(classifier):
    assert _classifiers()[classifier](ConnectionResetError("connection reset by peer")) is True


def test_google_genai_api_error_code_is_read_as_the_status():
    from google.genai import errors

    gemini = _classifiers()["gemini"]
    assert gemini(errors.APIError(400, {"error": {"message": "server error 500 happened"}})) is False
    assert gemini(errors.APIError(503, {"error": {"message": "unavailable"}})) is True


def test_openai_string_code_is_not_mistaken_for_a_status():
    """openai's ``code`` is an error-code string; only an int status counts."""
    error = _StatusError("timeout talking upstream", code="context_length_exceeded")
    assert _classifiers()["openai_compatible"](error) is True


def test_openai_429_with_a_plain_text_body_is_retried_as_a_rate_limit():
    """The SDK's message is then just the body, with no "429" anywhere in it."""
    import httpx
    import openai

    response = httpx.Response(429, request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"))
    error = openai.RateLimitError("Too Many Requests", response=response, body="Too Many Requests")

    assert _classifiers()["openai_compatible"](error) is True


@pytest.mark.parametrize("body", ["context_length_exceeded", "invalid_request_error: prompt too long"])
def test_openai_429_with_a_plain_text_permanent_failure_is_not_retried(body):
    import httpx
    import openai

    response = httpx.Response(429, request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"))
    error = openai.RateLimitError(body, response=response, body=body)

    assert _classifiers()["openai_compatible"](error) is False


@pytest.mark.parametrize(
    ("body", "retried"),
    [
        ("insufficient_quota", False),
        # A structured body keeps the structured-code rules, which do not list this code.
        ({"error": {"type": "insufficient_quota", "code": "insufficient_quota"}}, True),
    ],
    ids=["plain-text", "structured"],
)
def test_openai_429_insufficient_quota(body, retried):
    import httpx
    import openai

    response = httpx.Response(429, request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"))
    message = body if isinstance(body, str) else f"Error code: 429 - {body}"
    error = openai.RateLimitError(message, response=response, body=body)

    assert _classifiers()["openai_compatible"](error) is retried


@pytest.mark.parametrize(
    ("body", "retried"),
    [
        ("Context length exceeded", False),
        ("You exceeded your current quota, please check your plan and billing details.", False),
        ("Rate limit reached, try again in 20s", True),
    ],
)
def test_openai_429_plain_text_prose(body, retried):
    import httpx
    import openai

    response = httpx.Response(429, request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"))
    error = openai.RateLimitError(body, response=response, body=body)

    assert _classifiers()["openai_compatible"](error) is retried
