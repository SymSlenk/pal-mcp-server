"""Registry loader for the Parity5 model catalog."""

from __future__ import annotations

from ..shared import ModelCapabilities, ProviderType
from .base import CAPABILITY_FIELD_NAMES, CapabilityModelRegistry

#: Vendor ids Parity5 accepts in its ``PROXY_PROVIDER`` header (catalog-data
#: ``providers/*``) that this provider can drive. google-gemini and anthropic
#: need their native engines, which are not built yet.
SUPPORTED_PROXY_PROVIDERS = frozenset({"openai", "xai-grok"})


class Parity5ModelRegistry(CapabilityModelRegistry):
    """Capability registry backed by ``conf/parity5_models.json``.

    Each entry names the vendor Parity5 relays it to in ``proxy_provider``.
    """

    def __init__(self, config_path: str | None = None) -> None:
        super().__init__(
            env_var_name="PARITY5_MODELS_CONFIG_PATH",
            default_filename="parity5_models.json",
            provider=ProviderType.PARITY5,
            friendly_prefix="Parity5 ({model})",
            config_path=config_path,
        )

    def _extra_keys(self) -> set[str]:
        return {"proxy_provider"}

    def _finalise_entry(self, entry: dict) -> tuple[ModelCapabilities, dict]:
        proxy_provider = entry.get("proxy_provider")
        if not isinstance(proxy_provider, str) or proxy_provider not in SUPPORTED_PROXY_PROVIDERS:
            raise ValueError(
                f"Parity5 model '{entry['model_name']}' has proxy_provider {proxy_provider!r}; "
                f"expected one of {sorted(SUPPORTED_PROXY_PROVIDERS)}"
            )
        filtered = {k: v for k, v in entry.items() if k in CAPABILITY_FIELD_NAMES}
        filtered.setdefault("provider", ProviderType.PARITY5)
        return ModelCapabilities(**filtered), {"proxy_provider": proxy_provider}
