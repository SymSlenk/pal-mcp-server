"""Tests for CustomProvider functionality."""

import json
import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import utils.model_restrictions as model_restrictions
from providers import ModelProviderRegistry
from providers.custom import CustomProvider
from providers.openai import OpenAIModelProvider
from providers.shared import ModelCapabilities, ProviderType
from tests.mcp_call_helpers import call_tool, call_tool_text


class TestCustomProvider:
    """Test CustomProvider class functionality."""

    def test_provider_initialization_with_params(self):
        """Test CustomProvider initializes correctly with explicit parameters."""
        provider = CustomProvider(api_key="test-key", base_url="http://localhost:11434/v1")

        assert provider.base_url == "http://localhost:11434/v1"
        assert provider.api_key == "test-key"
        assert provider.get_provider_type() == ProviderType.CUSTOM

    def test_provider_initialization_with_env_vars(self):
        """Test CustomProvider initializes correctly with environment variables."""
        with patch.dict(os.environ, {"CUSTOM_API_URL": "http://localhost:8000/v1", "CUSTOM_API_KEY": "env-key"}):
            provider = CustomProvider()

            assert provider.base_url == "http://localhost:8000/v1"
            assert provider.api_key == "env-key"

    def test_provider_initialization_missing_url(self):
        """Test CustomProvider raises error when URL is missing."""
        with patch.dict(os.environ, {"CUSTOM_API_URL": ""}, clear=False):
            with pytest.raises(ValueError, match="Custom API URL must be provided"):
                CustomProvider(api_key="test-key")

    def test_validate_model_names_always_true(self):
        """Test CustomProvider validates model names correctly."""
        provider = CustomProvider(api_key="test-key", base_url="http://localhost:11434/v1")

        # Known model should validate
        assert provider.validate_model_name("gemma4:e4b")

        # For custom provider, unknown models return False when not in registry
        # This is expected behavior - custom models need to be declared in custom_models.json
        assert not provider.validate_model_name("unknown-model")
        assert not provider.validate_model_name("anything")

    def test_get_capabilities_from_registry(self):
        """Test get_capabilities returns registry capabilities when available."""
        # Save original environment
        original_env = os.environ.get("OPENROUTER_ALLOWED_MODELS")

        try:
            # Clear any restrictions
            os.environ.pop("OPENROUTER_ALLOWED_MODELS", None)

            provider = CustomProvider(api_key="test-key", base_url="http://localhost:11434/v1")

            # OpenRouter-backed models should be handled by the OpenRouter provider
            with pytest.raises(ValueError):
                provider.get_capabilities("o3")

            # Test with a custom model from the local registry
            capabilities = provider.get_capabilities("local-llama")
            assert capabilities.provider == ProviderType.CUSTOM
            assert capabilities.context_window > 0

        finally:
            # Restore original environment
            if original_env is None:
                os.environ.pop("OPENROUTER_ALLOWED_MODELS", None)
            else:
                os.environ["OPENROUTER_ALLOWED_MODELS"] = original_env

    def test_get_capabilities_generic_fallback(self):
        """Test get_capabilities raises error for unknown models not in registry."""
        provider = CustomProvider(api_key="test-key", base_url="http://localhost:11434/v1")

        # Unknown models should raise ValueError when not in registry
        with pytest.raises(ValueError, match="Unsupported model 'unknown-model-xyz' for provider custom"):
            provider.get_capabilities("unknown-model-xyz")

    def test_model_alias_resolution(self):
        """Test model alias resolution works correctly."""
        provider = CustomProvider(api_key="test-key", base_url="http://localhost:11434/v1")

        # Test that aliases resolve properly
        # "llama" now resolves to "meta-llama/llama-3.3-70b-instruct" (the OpenRouter model)
        resolved = provider._resolve_model_name("llama")
        assert resolved == "meta-llama/llama-3.3-70b-instruct"

        # Test local model alias
        resolved_local = provider._resolve_model_name("local-llama")
        assert resolved_local == "gemma4:e4b"

    def test_tagged_model_name_is_sent_through_unchanged(self):
        """An Ollama tag selects the weights, so the name must reach the API as given."""
        provider = CustomProvider(api_key="test-key", base_url="http://localhost:11434/v1")

        assert provider._resolve_model_name("llama3.2:1b") == "llama3.2:1b"
        # An exact registry entry, tagged or not, still resolves to its canonical name.
        assert provider._resolve_model_name("local-llama") == "gemma4:e4b"
        assert provider._resolve_model_name("gemma4:e4b") == "gemma4:e4b"
        # A tag on an alias picks nothing: the alias already names the canonical model.
        assert provider._resolve_model_name("local-llama:latest") == "gemma4:e4b"

    def test_allowlist_entry_for_the_base_model_covers_its_tags(self):
        entries = {
            name: ModelCapabilities(
                provider=ProviderType.CUSTOM, model_name=name, friendly_name=name, context_window=4096
            )
            for name in ("llama3.2", "mistral")
        }
        registry = MagicMock()
        registry.resolve.side_effect = entries.get

        with patch.dict(os.environ, {"CUSTOM_ALLOWED_MODELS": "llama3.2"}):
            provider = CustomProvider(api_key="test-key", base_url="http://localhost:11434/v1")
            with patch.object(provider, "_get_registry", return_value=registry):
                assert provider.get_capabilities("llama3.2:1b").context_window == 4096
                with pytest.raises(ValueError, match="not allowed"):
                    provider.get_capabilities("mistral:7b")

    def test_blocking_an_exact_tagged_name_still_refuses_it(self):
        """The base-name rule widens allowlists only; a blocked tagged name stays blocked."""
        import utils.model_restrictions as model_restrictions

        with patch.dict(os.environ, {"DISABLED_MODELS": "custom:gemma4:e4b", "CUSTOM_ALLOWED_MODELS": "gemma4"}):
            model_restrictions._restriction_service = None  # re-read DISABLED_MODELS
            provider = CustomProvider(api_key="test-key", base_url="http://localhost:11434/v1")
            with pytest.raises(ValueError, match="disabled|not allowed"):
                provider.get_capabilities("gemma4:e4b")

    def test_tagged_model_borrows_the_base_entry_capabilities(self):
        """llama3.2:1b uses the llama3.2 registry entry for limits without renaming the model."""
        provider = CustomProvider(api_key="test-key", base_url="http://localhost:11434/v1")
        base_entry = ModelCapabilities(
            provider=ProviderType.CUSTOM, model_name="llama3.2", friendly_name="Llama", context_window=4096
        )
        registry = MagicMock()
        registry.resolve.side_effect = lambda name: base_entry if name == "llama3.2" else None

        with patch.object(provider, "_get_registry", return_value=registry):
            capabilities = provider.get_capabilities("llama3.2:1b")
            with pytest.raises(ValueError, match="Unsupported model"):
                provider.get_capabilities("mistral:7b")

        assert capabilities.context_window == 4096
        assert provider._resolve_model_name("llama3.2:1b") == "llama3.2:1b"

    def test_no_thinking_mode_support(self):
        """Custom provider generic capabilities default to no thinking mode."""
        provider = CustomProvider(api_key="test-key", base_url="http://localhost:11434/v1")

        # gemma4:e4b is a known model that should work
        assert not provider.get_capabilities("gemma4:e4b").supports_extended_thinking

        # Unknown models should raise error
        with pytest.raises(ValueError, match="Unsupported model 'any-model' for provider custom"):
            provider.get_capabilities("any-model")

    @patch("providers.custom.OpenAICompatibleProvider.generate_content")
    async def test_generate_content_with_alias_resolution(self, mock_generate):
        """Test generate_content resolves aliases before calling parent."""
        mock_response = MagicMock()
        mock_generate.return_value = mock_response

        provider = CustomProvider(api_key="test-key", base_url="http://localhost:11434/v1")

        # Call with an alias
        result = await provider.generate_content(
            prompt="test prompt",
            model_name="llama",
            temperature=0.7,  # This is an alias
        )

        # Verify parent method was called with resolved model name
        mock_generate.assert_called_once()
        call_args = mock_generate.call_args
        # The model_name should be either resolved or passed through
        assert "model_name" in call_args.kwargs
        assert result == mock_response


class TestCustomProviderRegistration:
    """Test CustomProvider integration with ModelProviderRegistry."""

    def setup_method(self):
        """Clear registry before each test."""
        ModelProviderRegistry.clear_cache()
        ModelProviderRegistry.unregister_provider(ProviderType.CUSTOM)

    def teardown_method(self):
        """Clean up after each test."""
        ModelProviderRegistry.clear_cache()
        ModelProviderRegistry.unregister_provider(ProviderType.CUSTOM)

    def test_custom_provider_factory_registration(self):
        """Test custom provider can be registered via factory function."""

        def custom_provider_factory(api_key=None):
            return CustomProvider(api_key="test-key", base_url="http://localhost:11434/v1")

        with patch.dict(os.environ, {"CUSTOM_API_PLACEHOLDER": "configured"}):
            ModelProviderRegistry.register_provider(ProviderType.CUSTOM, custom_provider_factory)

            # Verify provider is available
            available = ModelProviderRegistry.get_available_providers()
            assert ProviderType.CUSTOM in available

            # Verify provider can be retrieved
            provider = ModelProviderRegistry.get_provider(ProviderType.CUSTOM)
            assert provider is not None
            assert isinstance(provider, CustomProvider)

    def test_dual_provider_setup(self):
        """Test both OpenRouter and Custom providers can coexist."""
        from providers.openrouter import OpenRouterProvider

        # Create factory for custom provider
        def custom_provider_factory(api_key=None):
            return CustomProvider(api_key="", base_url="http://localhost:11434/v1")

        with patch.dict(
            os.environ,
            {
                "OPENROUTER_API_KEY": "test-openrouter-key",
                "CUSTOM_API_PLACEHOLDER": "configured",
                "OPENROUTER_ALLOWED_MODELS": "llama,anthropic/claude-opus-4.1",
            },
            clear=True,
        ):
            # Register both providers
            ModelProviderRegistry.register_provider(ProviderType.OPENROUTER, OpenRouterProvider)
            ModelProviderRegistry.register_provider(ProviderType.CUSTOM, custom_provider_factory)

            # Verify both are available
            available = ModelProviderRegistry.get_available_providers()
            assert ProviderType.OPENROUTER in available
            assert ProviderType.CUSTOM in available

            # Verify both can be retrieved
            openrouter_provider = ModelProviderRegistry.get_provider(ProviderType.OPENROUTER)
            custom_provider = ModelProviderRegistry.get_provider(ProviderType.CUSTOM)

            assert openrouter_provider is not None
            assert custom_provider is not None
            assert isinstance(custom_provider, CustomProvider)

    def test_provider_priority_selection(self):
        """Test provider selection prioritizes correctly."""
        from providers.openrouter import OpenRouterProvider

        def custom_provider_factory(api_key=None):
            return CustomProvider(api_key="", base_url="http://localhost:11434/v1")

        with patch.dict(
            os.environ,
            {
                "OPENROUTER_API_KEY": "test-openrouter-key",
                "CUSTOM_API_PLACEHOLDER": "configured",
                "OPENROUTER_ALLOWED_MODELS": "",
            },
            clear=True,
        ):
            import utils.model_restrictions

            utils.model_restrictions._restriction_service = None
            custom_provider = custom_provider_factory()
            openrouter_provider = OpenRouterProvider(api_key="test-openrouter-key")

            assert not custom_provider.validate_model_name("llama")
            assert openrouter_provider.validate_model_name("llama")


class TestConfigureProvidersFunction:
    """Test the configure_providers function in server.py."""

    def setup_method(self):
        """Clear environment and registry before each test."""
        # Store the original providers to restore them later
        registry = ModelProviderRegistry()
        self._original_providers = registry._providers.copy()
        ModelProviderRegistry.clear_cache()
        for provider_type in ProviderType:
            ModelProviderRegistry.unregister_provider(provider_type)

    def teardown_method(self):
        """Clean up after each test."""
        # Restore the original providers that were registered in conftest.py
        registry = ModelProviderRegistry()
        ModelProviderRegistry.clear_cache()
        registry._providers.clear()
        registry._providers.update(self._original_providers)

    def test_configure_providers_custom_only(self):
        """Test configure_providers with only custom URL set."""
        from server import configure_providers

        with patch.dict(
            os.environ,
            {
                "CUSTOM_API_URL": "http://localhost:11434/v1",
                "CUSTOM_API_KEY": "",
                # Clear other API keys
                "GEMINI_API_KEY": "",
                "OPENAI_API_KEY": "",
                "OPENROUTER_API_KEY": "",
            },
            clear=True,
        ):
            configure_providers()

            # Verify only custom provider is available
            available = ModelProviderRegistry.get_available_providers()
            assert ProviderType.CUSTOM in available
            assert ProviderType.OPENROUTER not in available

    def test_configure_providers_openrouter_only(self):
        """Test configure_providers with only OpenRouter key set."""
        from server import configure_providers

        with patch.dict(
            os.environ,
            {
                "OPENROUTER_API_KEY": "test-key",
                # Clear other API keys
                "GEMINI_API_KEY": "",
                "OPENAI_API_KEY": "",
                "CUSTOM_API_URL": "",
            },
            clear=True,
        ):
            configure_providers()

            # Verify only OpenRouter provider is available
            available = ModelProviderRegistry.get_available_providers()
            assert ProviderType.OPENROUTER in available
            assert ProviderType.CUSTOM not in available

    def test_configure_providers_dual_setup(self):
        """Test configure_providers with both OpenRouter and Custom configured."""
        from server import configure_providers

        with patch.dict(
            os.environ,
            {
                "OPENROUTER_API_KEY": "test-openrouter-key",
                "CUSTOM_API_URL": "http://localhost:11434/v1",
                "CUSTOM_API_KEY": "",
                # Clear other API keys
                "GEMINI_API_KEY": "",
                "OPENAI_API_KEY": "",
            },
            clear=True,
        ):
            configure_providers()

            # Verify both providers are available
            available = ModelProviderRegistry.get_available_providers()
            assert ProviderType.OPENROUTER in available
            assert ProviderType.CUSTOM in available

    def test_configure_providers_no_valid_keys(self):
        """No API key records the condition instead of raising (issue #116).

        Startup must survive so the server can report the missing configuration
        over MCP; ``tests/test_unconfigured_provider_reporting.py`` covers the
        reporting half.
        """
        import server

        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "", "OPENAI_API_KEY": "", "OPENROUTER_API_KEY": "", "CUSTOM_API_URL": ""},
            clear=True,
        ):
            try:
                server.configure_providers()
                message = server.get_provider_configuration_error()
            finally:
                server._provider_configuration_error = None

        assert message is not None
        assert "At least one API configuration is required" in message


@pytest.mark.no_mock_provider
class TestTaggedModelNames:
    """Tagged names through the real startup path; only the API call is stubbed."""

    @pytest.fixture
    def start(self, tmp_path, monkeypatch):
        """Start the server's provider setup with only a custom endpoint; returns ``(provider, sent model names)``."""
        import server

        def _start(models: dict[str, dict], **env):
            manifest = tmp_path / "custom_models.json"
            entries = [{"model_name": name, "context_window": 128000, **extra} for name, extra in models.items()]
            manifest.write_text(json.dumps({"models": entries}))
            for provider_type in ProviderType:
                ModelProviderRegistry.unregister_provider(provider_type)
            for key in ("GEMINI_API_KEY", "OPENAI_API_KEY"):
                monkeypatch.delenv(key, raising=False)
            env = {"CUSTOM_API_URL": "http://localhost:11434/v1", "CUSTOM_MODELS_CONFIG_PATH": str(manifest), **env}
            for key, value in env.items():
                monkeypatch.setenv(key, value)
            monkeypatch.setattr(CustomProvider, "_registry", None)
            monkeypatch.setattr(model_restrictions, "_restriction_service", None)
            server.configure_providers()

            sent: list[str] = []

            async def record(_self, request):
                sent.append(request["model"])
                choice = SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="ok"))
                return SimpleNamespace(model=request["model"], id="x", created=0, usage=None, choices=[choice])

            monkeypatch.setattr(CustomProvider, "_call_api", record)
            return ModelProviderRegistry.get_provider(ProviderType.CUSTOM), sent

        return _start

    @pytest.mark.parametrize("env", [{}, {"CUSTOM_ALLOWED_MODELS": "Acme:Q4_K_M"}])
    async def test_each_request_keeps_its_own_spelling_of_the_tag(self, start, env):
        """Neither an earlier request nor allowlist validation at startup decides the case that is sent."""
        provider, sent = start({"Acme": {}}, **env)

        for name in ("Acme:Q4_K_M", "Acme:q4_k_m"):
            await provider.generate_content(prompt="hi", model_name=name)

        assert sent == ["Acme:Q4_K_M", "Acme:q4_k_m"]

    def test_colon_in_an_alias_does_not_borrow_the_allowlist_entry_of_another_model(self, start):
        """Acme:trial names Enterprise, so allowing Acme must not let it through."""
        provider, _ = start({"Acme": {}, "Enterprise": {"aliases": ["Acme:trial"]}}, CUSTOM_ALLOWED_MODELS="Acme")

        assert provider.validate_model_name("Acme")
        assert provider.validate_model_name("Acme:7b")
        assert not provider.validate_model_name("Enterprise")
        assert not provider.validate_model_name("Acme:trial")
        # Each layer refuses it alone, also when a caller passes only the alias.
        service = model_restrictions.get_restriction_service()
        assert not service.is_allowed(ProviderType.CUSTOM, "Enterprise", "Acme:trial")
        assert not service.is_allowed(ProviderType.CUSTOM, "Acme:trial")
        assert "acme" not in provider._allowlist_names("Enterprise", "Acme:trial")

    @pytest.mark.parametrize("entry", ["custom:llama3.2:latest", "llama3.2:latest"])
    def test_blocking_latest_also_blocks_the_untagged_name(self, start, entry):
        """Ollama serves the same weights for X and X:latest; other tags are other weights."""
        provider, _ = start({"llama3.2": {"aliases": ["fast"]}, "mistral": {}}, DISABLED_MODELS=entry)

        for name in ("llama3.2", "llama3.2:latest", "fast"):
            assert not provider.validate_model_name(name), name
        assert provider.validate_model_name("llama3.2:1b")
        assert list(ModelProviderRegistry.get_available_models()) == ["mistral"]
        assert ModelProviderRegistry.get_preferred_fallback_model() == "mistral"

    async def test_preferred_tagged_model_is_what_auto_mode_sends(self, start, tmp_path):
        _, sent = start({"llama3.2": {}}, PREFERRED_MODELS="llama3.2:1b", CUSTOM_ALLOWED_MODELS="llama3.2:1b")

        assert ModelProviderRegistry.get_available_preferred_models() == ["llama3.2:1b"]
        await call_tool_text(
            "chat", {"prompt": "hi", "model": "auto", "working_directory_absolute_path": str(tmp_path)}
        )
        assert sent == ["llama3.2:1b"]

    @pytest.mark.parametrize("opt_in", ["acme/foo", "acme/foo:q4"])
    def test_opting_in_a_disabled_base_entry_covers_its_tags(self, start, opt_in):
        """Otherwise a lower-priority provider that accepts any vendor/model name would take the tagged request."""
        provider, _ = start({"acme/foo": {"enabled_by_default": False}}, CUSTOM_ALLOWED_MODELS=opt_in)

        capabilities = provider.get_capabilities("acme/foo:q4")
        assert model_restrictions.get_restriction_service().is_enabled(ProviderType.CUSTOM, capabilities)
        # The shared registry entry keeps its own name and flag.
        base_entry = provider._get_registry().resolve("acme/foo")
        assert (base_entry.model_name, base_entry.enabled_by_default) == ("acme/foo", False)

    async def test_auto_mode_picks_a_tagged_model_only_the_allowlist_names(self, start, tmp_path):
        provider, sent = start({"llama3.2": {}}, CUSTOM_ALLOWED_MODELS="llama3.2:1b,unknown:7b")

        assert ModelProviderRegistry._get_allowed_models_for_provider(provider, ProviderType.CUSTOM) == ["llama3.2:1b"]
        await call_tool_text(
            "chat", {"prompt": "hi", "model": "auto", "working_directory_absolute_path": str(tmp_path)}
        )
        assert sent == ["llama3.2:1b"]
        assert not provider.validate_model_name("llama3.2")

    @pytest.mark.parametrize("env", [{}, {"CUSTOM_ALLOWED_MODELS": "llama3.2:1b"}])
    @pytest.mark.parametrize("tool", ["chat", "thinkdeep"])
    async def test_tagged_name_reaches_the_api_through_the_dispatcher(self, start, tmp_path, tool, env):
        _, sent = start({"llama3.2": {}}, **env)

        await call_tool_text(tool, self._arguments(tool, "llama3.2:1b", tmp_path))

        assert sent == ["llama3.2:1b"]

    @pytest.mark.parametrize("tool", ["chat", "thinkdeep"])
    async def test_blocked_tag_is_refused_rather_than_swapped_for_the_base_model(self, start, tmp_path, tool):
        _, sent = start({"llama3.2": {}}, DISABLED_MODELS="custom:llama3.2:1b")

        result = await call_tool(tool, self._arguments(tool, "llama3.2:1b", tmp_path))

        assert result.is_error
        assert "Model 'llama3.2:1b' is not available" in result.content[0].text
        assert sent == []

    @pytest.mark.parametrize("stance", ["for", "Against", "neutral"])
    @pytest.mark.parametrize("tool", ["chat", "thinkdeep"])
    async def test_stance_suffix_is_an_option_not_a_tag(self, start, tmp_path, tool, stance):
        _, sent = start({"llama3.2": {}})

        await call_tool_text(tool, self._arguments(tool, f"llama3.2:{stance}", tmp_path))

        assert sent == ["llama3.2"]

    @pytest.mark.parametrize("tool", ["chat", "thinkdeep"])
    async def test_allowlisted_alias_does_not_cover_a_model_that_shares_its_prefix(self, start, tmp_path, tool):
        """acme names Sandbox, so allowing it says nothing about the separate model acme:premium."""
        provider, sent = start({"Sandbox": {"aliases": ["acme"]}, "acme:premium": {}}, CUSTOM_ALLOWED_MODELS="acme")

        assert (await call_tool(tool, self._arguments(tool, "acme:premium", tmp_path))).is_error
        await call_tool_text(tool, self._arguments(tool, "acme", tmp_path))

        assert sent == ["Sandbox"]
        # Each layer refuses it alone.
        assert not model_restrictions.get_restriction_service().is_allowed(ProviderType.CUSTOM, "acme:premium")
        assert "acme" not in provider._allowlist_names("acme:premium", "acme:premium")

    @pytest.mark.parametrize("base_in_manifest", [True, False])
    async def test_blocking_the_base_model_blocks_the_aliases_of_its_tags(self, start, tmp_path, base_in_manifest):
        """Otherwise auto mode picks the alias and is refused."""
        models = {"gemma4:e4b": {"aliases": ["local-llama"]}, "mistral": {}}
        provider, sent = start(models | ({"gemma4": {}} if base_in_manifest else {}), DISABLED_MODELS="custom:gemma4")

        assert ModelProviderRegistry._get_allowed_models_for_provider(provider, ProviderType.CUSTOM) == ["mistral"]
        await call_tool_text("chat", self._arguments("chat", "auto", tmp_path))
        assert sent == ["mistral"]

    async def test_blocking_a_model_leaves_an_alias_of_another_model_alone(self, start, tmp_path):
        _, sent = start({"Acme": {}, "Enterprise": {"aliases": ["Acme:trial"]}}, DISABLED_MODELS="custom:Acme")

        await call_tool_text("chat", self._arguments("chat", "Acme:trial", tmp_path))
        assert (await call_tool("chat", self._arguments("chat", "Acme:7b", tmp_path))).is_error

        assert sent == ["Enterprise"]

    @pytest.mark.parametrize("env", [{}, {"DISABLED_MODELS": "custom:o3"}])
    async def test_option_on_a_name_a_native_provider_serves_stays_an_option(self, start, tmp_path, monkeypatch, env):
        """OpenAI outranks the custom endpoint for o3, so it does for o3:high too."""
        _, sent = start({"o3": {}, "o3:mini-q4": {}}, OPENAI_API_KEY="sk-test", **env)
        openai_sent: list[str] = []

        async def record(_self, request):
            openai_sent.append(request["model"])
            choice = SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="ok"))
            return SimpleNamespace(
                model=request["model"], id="x", created=0, usage=None, choices=[choice], output_text="ok", output=[]
            )

        monkeypatch.setattr(OpenAIModelProvider, "_call_api", record)

        for name in ("o3", "o3:high", "o3:for"):
            await call_tool_text("thinkdeep", self._arguments("thinkdeep", name, tmp_path))
        # The shipped manifest decides which model o3 names; the suffix must not change it or reach the API.
        assert sent == []
        assert len(openai_sent) == 3
        assert len(set(openai_sent)) == 1
        assert ":" not in openai_sent[0]

        # A tag the manifest spells out is a model of its own.
        if not env:
            await call_tool_text("thinkdeep", self._arguments("thinkdeep", "o3:mini-q4", tmp_path))
            assert sent == ["o3:mini-q4"]

    @pytest.mark.parametrize("name", ["llama3.2: 1b", "llama3.2 : 1b", "llama3.2 :1b"])
    @pytest.mark.parametrize("tool", ["chat", "thinkdeep"])
    async def test_whitespace_around_the_colon_is_dropped(self, start, tmp_path, tool, name):
        _, sent = start({"llama3.2": {}})

        await call_tool_text(tool, self._arguments(tool, name, tmp_path))

        assert sent == ["llama3.2:1b"]

    @pytest.mark.parametrize("variable", ["CUSTOM_ALLOWED_MODELS", "PREFERRED_MODELS"])
    async def test_auto_mode_sends_a_tag_as_the_user_spelled_it(self, start, tmp_path, variable):
        _, sent = start({"Acme": {}}, **{variable: "Acme:Q4_K_M"})

        await call_tool_text("chat", self._arguments("chat", "auto", tmp_path))

        assert sent == ["Acme:Q4_K_M"]

    async def test_listmodels_lists_a_tag_only_the_allowlist_names(self, start):
        start({"llama3.2": {}}, CUSTOM_ALLOWED_MODELS="llama3.2:1b,unknown:7b")

        listing = await call_tool_text("listmodels")

        assert "- `llama3.2:1b` → `llama3.2:1b` (128K context)" in listing
        assert "No models are currently allowed" not in listing
        assert "`llama3.2`" not in listing
        assert "unknown:7b" not in listing

    async def test_allowing_latest_also_allows_the_untagged_name(self, start, tmp_path):
        """Ollama serves the same weights for X and X:latest; other tags are other weights."""
        provider, sent = start({"llama3.2": {}}, CUSTOM_ALLOWED_MODELS="llama3.2:latest")

        await call_tool_text("chat", self._arguments("chat", "llama3.2", tmp_path))

        assert sent == ["llama3.2"]
        assert provider.validate_model_name("llama3.2:latest")
        assert not provider.validate_model_name("llama3.2:1b")

    @pytest.mark.parametrize("variable", ["CUSTOM_ALLOWED_MODELS", "DISABLED_MODELS"])
    def test_latest_that_is_an_alias_of_another_model_is_not_the_untagged_name(self, start, variable):
        provider, _ = start({"Acme": {}, "Enterprise": {"aliases": ["Acme:latest"]}}, **{variable: "Acme:latest"})

        listed = variable == "CUSTOM_ALLOWED_MODELS"
        assert provider.validate_model_name("Enterprise") is listed
        assert provider.validate_model_name("Acme") is not listed

    @staticmethod
    def _arguments(tool: str, model: str, tmp_path) -> dict:
        if tool == "chat":
            return {"prompt": "hi", "model": model, "working_directory_absolute_path": str(tmp_path)}
        return {
            "step": "s",
            "step_number": 1,
            "total_steps": 1,
            "next_step_required": False,
            "findings": "f",
            "confidence": "low",
            "model": model,
        }
