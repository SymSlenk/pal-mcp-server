"""Tests for the Parity5 provider and its model catalog."""

import json
import logging
import re

import httpx
import pytest

from providers.parity5 import (
    INITIATING_ENTITY,
    MAX_STRING_CHARS,
    STRING_LIMIT_MESSAGE,
    TOO_LARGE_MESSAGE,
    Parity5Provider,
    _Parity5Errors,
    parity5_http_client,
)
from providers.registries.parity5 import SUPPORTED_PROXY_PROVIDERS, Parity5ModelRegistry
from providers.registry import ModelRegistryConfigError
from providers.shared import ProviderType

pytestmark = pytest.mark.no_mock_provider


# ---------------------------------------------------------------------------
# Catalog (conf/parity5_models.json)
# ---------------------------------------------------------------------------


def test_catalog_shipped_conf_loads():
    registry = Parity5ModelRegistry.load_or_raise()
    assert registry.model_map, "conf/parity5_models.json has no models"
    for name, capabilities in registry.model_map.items():
        assert capabilities.provider is ProviderType.PARITY5, name
        assert registry.get_entry(name)["proxy_provider"] in SUPPORTED_PROXY_PROVIDERS, name
        assert any(alias.startswith("p5-") for alias in capabilities.aliases), name


def test_catalog_covers_both_pr1_vendors_and_declares_images():
    registry = Parity5ModelRegistry.load_or_raise()
    vendors = {registry.get_entry(name)["proxy_provider"] for name in registry.model_map}
    assert vendors == {"openai", "xai-grok"}
    for name, capabilities in registry.model_map.items():
        if capabilities.supports_images:
            assert capabilities.max_image_size_mb > 0, name


def _write_conf(tmp_path, entry: dict) -> str:
    path = tmp_path / "parity5_models.json"
    path.write_text(json.dumps({"models": [{"model_name": "m1", "aliases": ["p5-m1"], **entry}]}))
    return str(path)


@pytest.mark.parametrize(
    "entry",
    [
        {},  # missing
        {"proxy_provider": "mistral"},  # unknown
        {"proxy_provider": "google-gemini"},  # not yet supported (native engine)
        {"proxy_provider": "anthropic"},  # not yet supported (native engine)
        {"proxy_provider": ["openai"]},  # not a string
    ],
    ids=["missing", "unknown", "google-gemini", "anthropic", "list"],
)
def test_catalog_rejects_bad_proxy_provider(tmp_path, entry):
    path = _write_conf(tmp_path, entry)
    with pytest.raises(ModelRegistryConfigError) as excinfo:
        Parity5ModelRegistry.load_or_raise(config_path=path)
    assert path in str(excinfo.value)
    assert "m1" in str(excinfo.value)
    assert "proxy_provider" in str(excinfo.value)


# ---------------------------------------------------------------------------
# Provider: requests on the wire (httpx.MockTransport)
# ---------------------------------------------------------------------------

PARITY5_KEY = "p5-test-key"
PARITY5_RULE = "rule-123"

#: Every env var an SDK could turn into a credential or vendor-account header.
SENTINEL_ENV = {
    "OPENAI_API_KEY": "sentinel-openai-key",
    "OPENAI_ORG_ID": "sentinel-org",
    "OPENAI_PROJECT_ID": "sentinel-project",
    "GEMINI_API_KEY": "sentinel-gemini-key",
    "GOOGLE_API_KEY": "sentinel-google-key",
    "ANTHROPIC_API_KEY": "sentinel-anthropic-key",
    "GOOGLE_GENAI_USE_VERTEXAI": "true",
}

# 1x1 transparent PNG
PNG_DATA_URL = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)

CHAT_BODY = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "model": "m",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
}


@pytest.fixture
def parity5_env(monkeypatch):
    for name, value in SENTINEL_ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("PARITY5_API_KEY", PARITY5_KEY)
    monkeypatch.setenv("PARITY5_RULE", PARITY5_RULE)


def _recording_provider(provider: Parity5Provider, respond=None):
    """Point the provider at a MockTransport; return the list it records into."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if respond is not None:
            return respond(request)
        return httpx.Response(200, json=CHAT_BODY)

    provider._test_transport = httpx.MockTransport(handler)
    return seen


#: Written out here, not imported, so dropping one from the provider's strip list fails a test.
CREDENTIAL_HEADERS = ("authorization", "x-api-key", "x-goog-api-key", "openai-organization", "openai-project")

#: Every header the OpenAI SDK and the Parity5 client send today. A header outside this set
#: (an SDK update adding its own credential, say) would reach Parity5, which forwards it upstream.
KNOWN_HEADERS = {
    "accept",
    "accept-encoding",
    "connection",
    "content-length",
    "content-type",
    "host",
    "initiating_entity",
    "parity5_api_key",
    "parity5_rule",
    "proxy_provider",
    "user-agent",
}


def _assert_parity5_headers(request: httpx.Request, proxy_provider: str) -> None:
    headers = request.headers
    assert headers["PARITY5_API_KEY"] == PARITY5_KEY
    assert headers["PARITY5_RULE"] == PARITY5_RULE
    assert headers["PROXY_PROVIDER"] == proxy_provider
    assert headers["INITIATING_ENTITY"] == INITIATING_ENTITY
    assert headers["Accept-Encoding"] == "identity"
    for name in CREDENTIAL_HEADERS:
        assert name not in headers, name
    unknown = {
        name.decode().lower() for name, _ in headers.raw if not name.decode().lower().startswith("x-stainless-")
    } - KNOWN_HEADERS
    assert unknown == set(), f"headers not reviewed for credential leaks: {sorted(unknown)}"
    for value in SENTINEL_ENV.values():
        if value.startswith("sentinel-"):
            assert value not in str(headers.raw), value


def test_initiating_entity_is_a_valid_parity5_value():
    assert re.fullmatch(r"pal-[A-Za-z0-9_-]{0,59}", INITIATING_ENTITY)


@pytest.mark.parametrize(
    "model, proxy_provider, token_key",
    [
        ("gpt-5.5", "openai", "max_completion_tokens"),
        ("p5-gpt-5.5", "openai", "max_completion_tokens"),
        ("grok-4.6", "xai-grok", "max_tokens"),
        ("p5-grok", "xai-grok", "max_tokens"),
    ],
)
async def test_chat_request_goes_to_parity5_with_its_headers_only(
    parity5_env, caplog, model, proxy_provider, token_key
):
    provider = Parity5Provider(PARITY5_KEY)
    seen = _recording_provider(provider)

    with caplog.at_level(logging.INFO, logger="providers.parity5"):
        response = await provider.generate_content("hi", model, max_output_tokens=100)

    assert response.content == "ok"
    (request,) = seen
    assert str(request.url) == "https://api.parity5.ai/v1/chat/completions"
    _assert_parity5_headers(request, proxy_provider)
    body = json.loads(request.content)
    assert body[token_key] == 100
    other_key = ({"max_tokens", "max_completion_tokens"} - {token_key}).pop()
    assert other_key not in body
    assert f"{len(request.content)} request bytes" in caplog.text


@pytest.mark.parametrize("model", ["gpt-5.5", "grok-4.6"])
async def test_images_are_sent_for_models_that_declare_them(parity5_env, model):
    provider = Parity5Provider(PARITY5_KEY)
    seen = _recording_provider(provider)

    await provider.generate_content("describe", model, images=[PNG_DATA_URL])

    user_content = json.loads(seen[0].content)["messages"][-1]["content"]
    assert {"type": "image_url", "image_url": {"url": PNG_DATA_URL}} in user_content


async def test_openai_custom_headers_do_not_reach_parity5(parity5_env, monkeypatch):
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "X-Gateway-Token: secret\nPARITY5_RULE: other")
    provider = Parity5Provider(PARITY5_KEY)
    seen = _recording_provider(provider)

    await provider.generate_content("hi", "gpt-5.5")

    _assert_parity5_headers(seen[0], "openai")


async def test_an_explicit_none_base_url_still_targets_parity5(parity5_env):
    provider = Parity5Provider(PARITY5_KEY, base_url=None)
    seen = _recording_provider(provider)

    await provider.generate_content("hi", "gpt-5.5")

    assert seen[0].url.host == "api.parity5.ai"


async def test_edge_whitespace_is_stripped_from_the_key_and_rule(parity5_env, monkeypatch):
    """An unstripped value is an illegal header whose error text carries the secret."""
    monkeypatch.setenv("PARITY5_RULE", f" {PARITY5_RULE}\n")
    provider = Parity5Provider(f"{PARITY5_KEY} ")
    seen = _recording_provider(provider)

    await provider.generate_content("hi", "gpt-5.5")

    assert seen[0].headers["PARITY5_API_KEY"] == PARITY5_KEY
    assert seen[0].headers["PARITY5_RULE"] == PARITY5_RULE


async def test_a_redirect_is_not_followed(parity5_env):
    provider = Parity5Provider(PARITY5_KEY)
    seen = _recording_provider(
        provider,
        lambda request: httpx.Response(307, headers={"Location": "https://elsewhere.example/v1/chat/completions"}),
    )

    with pytest.raises(RuntimeError):
        await provider.generate_content("hi", "grok-4.6")

    assert seen
    assert {request.url.host for request in seen} == {"api.parity5.ai"}


async def test_413_is_reported_as_too_large_without_a_retry(parity5_env):
    provider = Parity5Provider(PARITY5_KEY)
    seen = _recording_provider(
        provider,
        lambda request: httpx.Response(413, json={"error": {"message": "body too large, retry with less"}}),
    )

    with pytest.raises(RuntimeError) as excinfo:
        await provider.generate_content("hi", "gpt-5.5")

    assert str(excinfo.value) == TOO_LARGE_MESSAGE
    assert len(seen) == 1


@pytest.mark.parametrize("oversized", ["prompt", "image"])
async def test_a_string_over_the_parity5_limit_is_refused_before_sending(parity5_env, oversized):
    provider = Parity5Provider(PARITY5_KEY)
    seen = _recording_provider(provider)
    big = "x" * (MAX_STRING_CHARS + 1)
    if oversized == "prompt":
        call = provider.generate_content(big, "grok-4.6")
    else:
        call = provider.generate_content("describe", "grok-4.6", images=[PNG_DATA_URL + "A" * MAX_STRING_CHARS])

    with pytest.raises(ValueError) as excinfo:
        await call

    assert str(excinfo.value) == STRING_LIMIT_MESSAGE
    assert seen == []


async def test_a_prompt_over_the_old_256k_limit_is_sent(parity5_env):
    provider = Parity5Provider(PARITY5_KEY)
    seen = _recording_provider(provider)

    await provider.generate_content("x" * 300_000, "grok-4.6")

    assert len(seen) == 1


async def test_a_502_is_retried_by_pal_alone(parity5_env, monkeypatch):
    """provider_execution_failed is Parity5's body for any vendor failure, so it is retried like any 502."""
    monkeypatch.setattr(Parity5Provider, "RETRY_DELAYS", [0.0])
    provider = Parity5Provider(PARITY5_KEY)
    seen = _recording_provider(
        provider, lambda request: httpx.Response(502, json={"error": "provider_execution_failed"})
    )

    with pytest.raises(RuntimeError) as excinfo:
        await provider.generate_content("hi", "grok-4.6")

    assert "provider_execution_failed" in str(excinfo.value)
    assert len(seen) == Parity5Provider.MAX_RETRIES  # no SDK retries on top


async def test_a_timeout_is_retried(parity5_env, monkeypatch):
    monkeypatch.setattr(Parity5Provider, "RETRY_DELAYS", [0.0])
    provider = Parity5Provider(PARITY5_KEY)

    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out", request=request)

    seen = _recording_provider(provider, timeout)

    with pytest.raises(RuntimeError):
        await provider.generate_content("hi", "grok-4.6")

    assert len(seen) == Parity5Provider.MAX_RETRIES


async def test_the_http_client_strips_credential_headers_set_by_hand():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200)

    client = parity5_http_client({"PARITY5_API_KEY": PARITY5_KEY}, httpx.Timeout(5.0), httpx.MockTransport(handler))
    async with client:
        await client.post(
            "https://api.parity5.ai/v1/chat/completions",
            json={},
            headers=dict.fromkeys(CREDENTIAL_HEADERS, "leaked"),
        )

    (request,) = seen
    assert [name for name in CREDENTIAL_HEADERS if name in request.headers] == []
    assert request.headers["PARITY5_API_KEY"] == PARITY5_KEY


def test_the_error_mixin_comes_first_in_the_mro():
    """Listed after the SDK base, its overrides would be silently shadowed."""
    assert Parity5Provider._is_error_retryable is _Parity5Errors._is_error_retryable
    assert Parity5Provider._wrap_api_failure is _Parity5Errors._wrap_api_failure


async def test_provider_built_by_the_registry_still_sends_the_rule(parity5_env):
    from providers.registry import ModelProviderRegistry

    ModelProviderRegistry.register_provider(ProviderType.PARITY5, Parity5Provider)
    provider = ModelProviderRegistry.get_provider(ProviderType.PARITY5, force_new=True)
    assert isinstance(provider, Parity5Provider)
    seen = _recording_provider(provider)

    await provider.generate_content("hi", "grok-4.6")

    _assert_parity5_headers(seen[0], "xai-grok")


# ---------------------------------------------------------------------------
# Provider: construction from the env
# ---------------------------------------------------------------------------


def test_from_env_needs_key_and_rule(monkeypatch, caplog):
    monkeypatch.setenv("PARITY5_API_KEY", PARITY5_KEY)
    with caplog.at_level(logging.WARNING, logger="providers.parity5"):
        assert Parity5Provider.from_env() is None
    assert "PARITY5_RULE" in caplog.text

    monkeypatch.setenv("PARITY5_RULE", PARITY5_RULE)
    provider = Parity5Provider.from_env()
    assert provider is not None
    assert provider.get_provider_type() is ProviderType.PARITY5

    monkeypatch.setenv("PARITY5_API_KEY", Parity5Provider.API_KEY_PLACEHOLDER)
    assert Parity5Provider.from_env() is None


def test_constructor_refuses_a_missing_rule(monkeypatch):
    monkeypatch.delenv("PARITY5_RULE", raising=False)
    with pytest.raises(ValueError, match="PARITY5_RULE"):
        Parity5Provider(PARITY5_KEY)
