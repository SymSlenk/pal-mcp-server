"""Tests for the Parity5 provider and its model catalog."""

import json

import pytest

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
    ],
    ids=["missing", "unknown", "google-gemini", "anthropic"],
)
def test_catalog_rejects_bad_proxy_provider(tmp_path, entry):
    path = _write_conf(tmp_path, entry)
    with pytest.raises(ModelRegistryConfigError) as excinfo:
        Parity5ModelRegistry.load_or_raise(config_path=path)
    assert path in str(excinfo.value)
    assert "m1" in str(excinfo.value)
    assert "proxy_provider" in str(excinfo.value)
