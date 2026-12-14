"""Parity5 provider implementation.

Parity5 (https://api.parity5.ai) is a relay, not an aggregator: request bodies
and paths stay in each vendor's native format, and the ``PROXY_PROVIDER``
header picks the vendor. Parity5 holds the tenant's vendor credentials and
records each call as evidence, so PAL sends its Parity5 key and rule and never
a vendor credential.

This provider drives the OpenAI-format vendors (``openai``, ``xai-grok``)
through the shared :class:`OpenAICompatibleProvider` pipeline. The vendor for
each model comes from ``proxy_provider`` in ``conf/parity5_models.json``.
"""

import logging
import re
import socket
from typing import TYPE_CHECKING, Any, ClassVar

import httpx
from openai import AsyncOpenAI

if TYPE_CHECKING:
    from tools.models import ToolModelCategory

from utils.env import get_env, suppress_env_vars

from .openai_compatible import OpenAICompatibleProvider, add_request_header
from .registries.parity5 import Parity5ModelRegistry
from .registry_provider_mixin import RegistryBackedProviderMixin
from .shared import ModelCapabilities, ProviderType

logger = logging.getLogger(__name__)

PARITY5_BASE_URL = "https://api.parity5.ai/v1"

#: Must match Parity5's ``[A-Za-z0-9][A-Za-z0-9_-]{0,62}`` or the call is
#: rejected with 400 invalid_initiating_entity.
INITIATING_ENTITY = ("pal-" + re.sub(r"[^A-Za-z0-9_-]", "-", socket.gethostname()))[:63]

#: Parity5 forwards every non-control header upstream, and a credential header
#: replaces the tenant's stored vendor credential. The SDKs add these on their
#: own (AsyncOpenAI: Authorization, and OpenAI-Organization/OpenAI-Project from
#: OPENAI_ORG_ID/OPENAI_PROJECT_ID), so they are removed from every request.
STRIPPED_HEADERS = ("authorization", "x-api-key", "x-goog-api-key", "openai-organization", "openai-project")

TOO_LARGE_MESSAGE = (
    "Request too large for Parity5 (HTTP 413): the request body exceeds the server's inbound limit. "
    "Send fewer or smaller files, or a shorter conversation."
)

#: Parity5 fails any request holding a JSON string longer than this with
#: HTTP 502 provider_execution_failed (parity5-server ServerConfiguration).
#: PAL puts every file into one user message, so large reviews reach it.
MAX_STRING_CHARS = 262_144
STRING_LIMIT_MESSAGE = (
    "Parity5 rejected the request (HTTP 502 provider_execution_failed). This happens when a single message "
    "is over 256K characters, Parity5's current limit. Send fewer or smaller files, or a shorter conversation."
)


def parity5_http_client(
    headers: dict[str, str],
    timeout: httpx.Timeout,
    transport: httpx.AsyncBaseTransport | None = None,
) -> httpx.AsyncClient:
    """Return a new client that sends ``headers`` and no vendor credential.

    Each SDK client needs its own: closing an SDK client closes the httpx client
    it was given.
    """

    async def _on_request(request: httpx.Request) -> None:
        for name in STRIPPED_HEADERS:
            request.headers.pop(name, None)
        # The relay mishandled compressed bodies before (core-engine#118).
        request.headers["Accept-Encoding"] = "identity"
        logger.info("Parity5 %s %s: %d request bytes", request.method, request.url.path, len(request.content))

    return httpx.AsyncClient(
        headers=headers,
        timeout=timeout,
        transport=transport,
        follow_redirects=False,  # never replay the Parity5 key to another host
        event_hooks={"request": [_on_request]},
    )


def _longest_string(value: Any) -> int:
    if isinstance(value, str):
        return len(value)
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        return max(map(_longest_string, value), default=0)
    return 0


def _rejection_message(exc: Exception) -> str | None:
    """The user-facing message for a deterministic Parity5 rejection, else None."""
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status == 413:
        return TOO_LARGE_MESSAGE
    if status == 502 and "provider_execution_failed" in str(exc):
        return STRING_LIMIT_MESSAGE
    return None


class _Parity5Errors:
    """Error handling shared by every Parity5 request path; rejections are never retried."""

    def _is_error_retryable(self, error: Exception) -> bool:
        if _rejection_message(error):
            return False
        return super()._is_error_retryable(error)  # type: ignore[misc]

    def _wrap_api_failure(self, exc: Exception, **kwargs: Any) -> Exception:
        message = _rejection_message(exc)
        if message:
            return RuntimeError(message)
        return super()._wrap_api_failure(exc, **kwargs)  # type: ignore[misc]


class Parity5Provider(_Parity5Errors, RegistryBackedProviderMixin, OpenAICompatibleProvider):
    """Models reached through the Parity5 relay."""

    PROVIDER_TYPE = ProviderType.PARITY5
    FRIENDLY_NAME = "Parity5"
    HELP_SUMMARY = "models through the Parity5 relay"
    API_KEY_ENV = "PARITY5_API_KEY"
    API_KEY_PLACEHOLDER = "your_parity5_api_key_here"
    RULE_ENV = "PARITY5_RULE"
    REQUIRED_ENV = (RULE_ENV,)
    OPTIONAL_ENV = ("PARITY5_MODELS_CONFIG_PATH",)

    REGISTRY_CLASS = Parity5ModelRegistry
    MODEL_CAPABILITIES: ClassVar[dict[str, ModelCapabilities]] = {}
    # History is rendered into the prompt, the same way for every vendor path.
    SUPPORTS_MESSAGE_HISTORY = False

    PRIMARY_MODEL = "gpt-5.5"
    FAST_MODEL = "grok-4.6"

    def __init__(self, api_key: str, **kwargs):
        """Initialize with a Parity5 key; the rule is read from the env.

        ``ModelProviderRegistry.get_provider`` builds providers from the key
        alone, so the rule cannot be a constructor argument.
        """
        rule = get_env(self.RULE_ENV)
        if not rule:
            raise ValueError(f"{self.RULE_ENV} must be set to use the Parity5 provider")
        kwargs.setdefault("base_url", PARITY5_BASE_URL)
        self._ensure_registry()
        super().__init__(api_key, **kwargs)
        self._parity5_headers = {
            "PARITY5_API_KEY": api_key,
            "PARITY5_RULE": rule,
            "INITIATING_ENTITY": INITIATING_ENTITY,
        }
        self._invalidate_capability_cache()

    @classmethod
    def from_env(cls) -> "Parity5Provider | None":
        if not cls.is_configured():
            if cls.api_key_from_env() and not get_env(cls.RULE_ENV):
                logger.warning("%s is set but %s is not; skipping Parity5", cls.API_KEY_ENV, cls.RULE_ENV)
            return None
        return cls(api_key=cls.api_key_from_env() or "")

    @property
    def client(self):
        if self._client is None:
            proxy_env_vars = ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"]
            with suppress_env_vars(*proxy_env_vars):
                self._client = AsyncOpenAI(
                    api_key="parity5-unused",  # stripped by the request hook; Parity5 holds the vendor key
                    base_url=self.base_url,
                    max_retries=0,  # PAL's retry loop is the only one, so a rejection is sent once
                    http_client=parity5_http_client(
                        self._parity5_headers, self.timeout_config, getattr(self, "_test_transport", None)
                    ),
                )
        return self._client

    def _build_request(self, **kwargs: Any) -> dict[str, Any]:
        """Name the vendor for this model, and adapt the body to it."""
        request = super()._build_request(**kwargs)
        entry = self._registry.get_entry(request["model"]) if self._registry else None
        proxy_provider = (entry or {}).get("proxy_provider")
        if not proxy_provider:
            raise ValueError(f"Parity5 model {request['model']} has no proxy_provider")
        add_request_header(request, "PROXY_PROVIDER", proxy_provider)
        params = request["params"]
        if _longest_string(params) > MAX_STRING_CHARS:
            logger.warning(
                "Parity5 request for %s holds a string over %d characters; Parity5 currently rejects it (HTTP 502)",
                request["model"],
                MAX_STRING_CHARS,
            )
        # OpenAI rejects max_tokens for its reasoning models (gpt-5: HTTP 400), see providers/openai.py.
        if proxy_provider == "openai" and request.get("endpoint") == "chat" and "max_tokens" in params:
            params["max_completion_tokens"] = params.pop("max_tokens")
        return request

    def get_preferred_model(self, category: "ToolModelCategory", allowed_models: list[str]) -> str | None:
        """Get Parity5's preferred model for a given tool category."""
        from tools.models import ToolModelCategory

        if not allowed_models:
            return None

        if category == ToolModelCategory.FAST_RESPONSE:
            preference = [self.FAST_MODEL, self.PRIMARY_MODEL]
        else:  # EXTENDED_REASONING, BALANCED, or default
            preference = [self.PRIMARY_MODEL, self.FAST_MODEL]

        for model in preference:
            if model in allowed_models:
                return model
        return allowed_models[0]


# Load registry data at import time
Parity5Provider._ensure_registry()
