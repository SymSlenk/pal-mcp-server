"""PARITY5_ONLY: Parity5 is the only provider, and startup fails without it."""

import json
import logging
import os
import subprocess
from pathlib import Path

import pytest

import server
from providers.parity5 import Parity5Provider
from providers.registries.parity5 import Parity5ModelRegistry
from providers.registry import REGISTERED_PROVIDER_CLASSES, ModelProviderRegistry, ModelRegistryConfigError
from providers.shared import ProviderType
from tools.chat import ChatTool
from tools.listmodels import ListModelsTool

pytestmark = pytest.mark.no_mock_provider

DIRECT_ENV = {
    "GEMINI_API_KEY": "real-gemini",
    "OPENAI_API_KEY": "real-openai",
    "OPENROUTER_API_KEY": "real-openrouter",
    "OPENCODE_API_KEY": "real-opencode",
    "CUSTOM_API_URL": "http://localhost:11434/v1",
}
PARITY5_ENV = {"PARITY5_API_KEY": "real-parity5", "PARITY5_RULE": "rule-123"}


@pytest.fixture
def empty_registry(monkeypatch):
    registry = ModelProviderRegistry()
    registry._providers.clear()
    registry._initialized_providers.clear()
    for provider_cls in REGISTERED_PROVIDER_CLASSES:
        for var in provider_cls.credential_env_vars():
            monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(server, "_provider_configuration_error", None, raising=False)
    monkeypatch.setenv("DEFAULT_MODEL", "auto")


def _set_env(monkeypatch, *envs: dict[str, str]) -> None:
    for env in envs:
        for name, value in env.items():
            monkeypatch.setenv(name, value)


async def _listmodels() -> str:
    result = await ListModelsTool().execute({})
    return json.loads(result[0].text)["content"]


@pytest.mark.parametrize("flag", ["true", "TRUE", "1", "yes", "on"])
def test_only_parity5_registers_when_every_key_is_set(monkeypatch, empty_registry, caplog, flag):
    _set_env(monkeypatch, DIRECT_ENV, PARITY5_ENV, {"PARITY5_ONLY": flag})

    with caplog.at_level(logging.INFO):
        server.configure_providers()

    assert [pt.value for pt in ModelProviderRegistry.get_available_providers()] == ["parity5"]
    (skip_line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("PARITY5_ONLY=true")]
    for provider_cls in REGISTERED_PROVIDER_CLASSES:
        if provider_cls is not Parity5Provider:
            assert provider_cls.display_label() in skip_line


async def test_listmodels_shows_parity5_alone(monkeypatch, empty_registry):
    _set_env(monkeypatch, DIRECT_ENV, PARITY5_ENV, {"PARITY5_ONLY": "true"})
    server.configure_providers()

    content = await _listmodels()

    assert "## Parity5 ✅" in content
    assert "## OpenRouter ❌" in content
    assert "## Custom/Local API ❌" in content
    assert "**Configured Providers**: 1" in content


async def test_tool_schema_offers_only_parity5_models(monkeypatch, empty_registry):
    _set_env(monkeypatch, DIRECT_ENV, PARITY5_ENV, {"PARITY5_ONLY": "true"})
    server.configure_providers()

    models = ChatTool()._get_available_models()

    registry = Parity5ModelRegistry()
    assert models
    assert [name for name in models if registry.resolve(name) is None] == []


def test_catalog_refresh_is_not_started(monkeypatch, empty_registry):
    _set_env(monkeypatch, DIRECT_ENV, PARITY5_ENV, {"PARITY5_ONLY": "true"})
    calls = []
    monkeypatch.setattr(
        "providers.registries.openrouter.start_openrouter_catalog_refresh", lambda: calls.append(1) or object()
    )

    assert server.start_catalog_refreshes() == []
    assert calls == []


@pytest.mark.parametrize("key", [None, Parity5Provider.API_KEY_PLACEHOLDER])
def test_startup_fails_without_a_usable_parity5_key(monkeypatch, empty_registry, key):
    _set_env(monkeypatch, DIRECT_ENV, {"PARITY5_RULE": "rule-123", "PARITY5_ONLY": "true"})
    if key is None:
        monkeypatch.delenv("PARITY5_API_KEY", raising=False)
    else:
        monkeypatch.setenv("PARITY5_API_KEY", key)

    with pytest.raises(RuntimeError) as excinfo:
        server.configure_providers()

    assert str(excinfo.value) == (
        "PARITY5_ONLY=true but the Parity5 provider could not start: set PARITY5_API_KEY "
        "(not the placeholder) and PARITY5_RULE. Direct providers are not used as a fallback."
    )
    assert ModelProviderRegistry.get_available_providers() == []


def test_startup_fails_without_a_rule(monkeypatch, empty_registry):
    _set_env(monkeypatch, {"PARITY5_API_KEY": "real-parity5", "PARITY5_ONLY": "true"})
    monkeypatch.delenv("PARITY5_RULE", raising=False)

    with pytest.raises(RuntimeError, match="PARITY5_RULE"):
        server.configure_providers()


@pytest.mark.parametrize("flag", [None, "", "false", "0", "no", "off"])
def test_direct_providers_register_beside_parity5_when_only_mode_is_off(monkeypatch, empty_registry, flag):
    _set_env(monkeypatch, DIRECT_ENV, PARITY5_ENV)
    if flag is not None:
        monkeypatch.setenv("PARITY5_ONLY", flag)

    server.configure_providers()

    registered = [pt.value for pt in ModelProviderRegistry.get_available_providers()]
    assert set(registered) == {provider_cls.provider_type().value for provider_cls in REGISTERED_PROVIDER_CLASSES}
    # After OpenAI, so a bare name both serve still goes direct when only-mode is off.
    assert registered.index("parity5") == registered.index("openai") + 1


def test_a_direct_only_model_is_refused_under_only_mode(monkeypatch, empty_registry):
    _set_env(monkeypatch, DIRECT_ENV, PARITY5_ENV, {"PARITY5_ONLY": "true"})
    server.configure_providers()

    assert ModelProviderRegistry.get_provider_for_model("flash") is None
    assert ModelProviderRegistry.get_provider(ProviderType.OPENAI) is None
    assert ModelProviderRegistry.get_provider_for_model("p5-grok").get_provider_type() is ProviderType.PARITY5


def test_a_malformed_catalog_fails_startup_naming_the_file(monkeypatch, empty_registry, tmp_path):
    bad = tmp_path / "parity5_models.json"
    bad.write_text("{ not json")
    _set_env(monkeypatch, PARITY5_ENV, {"PARITY5_MODELS_CONFIG_PATH": str(bad)})
    monkeypatch.setattr(Parity5Provider, "_registry", None)  # restored after the test

    with pytest.raises(ModelRegistryConfigError) as excinfo:
        server.configure_providers()

    assert str(bad) in str(excinfo.value)


def test_only_mode_fails_startup_on_a_missing_catalog(monkeypatch, empty_registry, tmp_path):
    missing = tmp_path / "missing.json"
    _set_env(monkeypatch, PARITY5_ENV, {"PARITY5_ONLY": "true", "PARITY5_MODELS_CONFIG_PATH": str(missing)})
    monkeypatch.setattr(Parity5Provider, "_registry", None)  # both restored after the test
    monkeypatch.setattr(Parity5Provider, "MODEL_CAPABILITIES", {})

    with pytest.raises(RuntimeError, match="PARITY5_ONLY=true but the Parity5 provider could not start") as excinfo:
        server.configure_providers()

    assert str(missing) in str(excinfo.value)
    assert ModelProviderRegistry.get_available_providers() == []


def test_turning_only_mode_on_drops_direct_providers_from_an_earlier_call(monkeypatch, empty_registry):
    _set_env(monkeypatch, {"OPENAI_API_KEY": "real-openai"}, PARITY5_ENV)
    server.configure_providers()
    assert ProviderType.OPENAI in ModelProviderRegistry.get_available_providers()

    monkeypatch.setenv("PARITY5_ONLY", "true")
    server.configure_providers()

    assert ModelProviderRegistry.get_available_providers() == [ProviderType.PARITY5]
    assert ModelProviderRegistry.get_provider(ProviderType.OPENAI) is None


def test_schema_ignores_a_leftover_openai_allowlist(monkeypatch, empty_registry):
    _set_env(monkeypatch, DIRECT_ENV, PARITY5_ENV, {"PARITY5_ONLY": "true", "OPENAI_ALLOWED_MODELS": "gpt-6-luna"})
    server.configure_providers()

    description = ChatTool().get_input_schema()["properties"]["model"]["description"]

    assert "Policy allows only" not in description
    assert "gpt-6-luna" not in description
    assert "gpt-5.5 (score" in description


def test_discovery_gives_a_shared_name_to_the_provider_that_serves_it(monkeypatch, empty_registry):
    _set_env(monkeypatch, {"OPENAI_API_KEY": "real-openai", "OPENAI_ALLOWED_MODELS": "gpt-5.5"}, PARITY5_ENV)
    server.configure_providers()

    models = ModelProviderRegistry.get_available_models()

    assert models["gpt-5.5"] is ProviderType.OPENAI
    assert models["p5-gpt-5.5"] is ProviderType.PARITY5
    for name in ("gpt-5.5", "p5-gpt-5.5"):
        assert ModelProviderRegistry.get_provider_for_model(name).get_provider_type() is models[name]


@pytest.mark.parametrize(
    ("allowlist", "label", "shared"),
    [
        ({"PARITY5_ALLOWED_MODELS": "gpt-5.5", **PARITY5_ENV}, "Parity5", "gpt-5.5"),
        (
            {"OPENCODE_GO_ALLOWED_MODELS": "gpt-6-luna,glm-5.3", "OPENCODE_API_KEY": "real-opencode"},
            "OpenCode Go",
            "gpt-6-luna",
        ),
        ({"OPENAI_ALLOWED_MODELS": "gpt-5.5", **PARITY5_ENV}, "OpenAI", "gpt-5.5"),
    ],
    ids=["parity5", "opencode_go", "openai"],
)
async def test_an_allowlisted_name_two_providers_own_stays_listed(
    monkeypatch, empty_registry, allowlist, label, shared
):
    _set_env(monkeypatch, {"OPENAI_API_KEY": "real-openai"}, allowlist)
    server.configure_providers()

    summaries, _, _ = ChatTool()._get_ranked_model_summaries(limit=1000)
    assert shared in [summary.split(" (")[0] for summary in summaries]
    for name, provider_type in ModelProviderRegistry.get_available_models().items():
        assert ModelProviderRegistry.get_provider_for_model(name).get_provider_type() is provider_type, name

    (section,) = [part for part in (await _listmodels()).split("\n## ") if part.startswith(label)]
    assert "**Models (policy restricted)**" in section
    assert f"- `{shared}`" in section


def test_schema_names_parity5_models_by_the_alias_that_reaches_them(monkeypatch, empty_registry):
    allowlists = {"OPENAI_ALLOWED_MODELS": "gpt-6-luna,gpt-5.5", "PARITY5_ALLOWED_MODELS": "p5-gpt-5.5,p5-grok"}
    _set_env(monkeypatch, {"OPENAI_API_KEY": "real-openai"}, PARITY5_ENV, allowlists)
    server.configure_providers()

    description = ChatTool().get_input_schema()["properties"]["model"]["description"]

    for name in ("gpt-5.5", "gpt-6-luna", "p5-gpt-5.5", "grok-4.6"):
        assert f" {name} (score" in description


@pytest.mark.parametrize(
    ("env", "warns"),
    [
        ({"PARITY5_ONLY": "TRUE"}, True),
        ({"PARITY5_ONLY": "1", "PARITY5_API_KEY": "real-parity5"}, True),
        ({"PARITY5_ONLY": "1", "PARITY5_RULE": "r", "PARITY5_API_KEY": Parity5Provider.API_KEY_PLACEHOLDER}, True),
        ({"PARITY5_ONLY": "true", **PARITY5_ENV}, False),
        ({"PARITY5_ONLY": "n o"}, True),  # on in parity5_only_enabled too, which trims only the ends
        ({"PARITY5_ONLY": " Off "}, False),
        ({}, False),
    ],
)
def test_run_server_warns_when_only_mode_cannot_start(tmp_path, env, warns):
    script = Path(__file__).resolve().parent.parent / "run-server.sh"
    result = subprocess.run(
        ["bash", "-c", 'source "$1"; check_api_keys', "bash", str(script)],
        cwd=tmp_path,  # no .env here
        env={"PATH": os.environ["PATH"], "OPENAI_API_KEY": "real-openai", **env},
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert result.stderr.count("the server will not start") == int(warns)


def test_only_mode_startup_error_names_the_real_cause(monkeypatch, empty_registry):
    _set_env(monkeypatch, PARITY5_ENV, {"PARITY5_ONLY": "true"})

    def broken(cls):
        raise OSError("disk unreadable")

    monkeypatch.setattr(Parity5Provider, "from_env", classmethod(broken))

    with pytest.raises(RuntimeError, match="could not start: disk unreadable") as excinfo:
        server.configure_providers()

    assert isinstance(excinfo.value.__cause__, OSError)


async def test_listmodels_shows_the_catalog_with_only_parity5_configured(monkeypatch, empty_registry):
    _set_env(monkeypatch, PARITY5_ENV)
    server.configure_providers()

    content = await _listmodels()

    assert "## Parity5 ✅" in content
    for name in Parity5ModelRegistry().list_models():
        assert f"- `{name}`" in content
    assert "**Configured Providers**: 1" in content


def test_flag_in_the_process_environment_counts_under_env_override(monkeypatch):
    import utils.env

    monkeypatch.setattr(utils.env, "_DOTENV_VALUES", {"PAL_MCP_FORCE_ENV_OVERRIDE": "true"})
    monkeypatch.setattr(utils.env, "_FORCE_ENV_OVERRIDE", True)
    monkeypatch.setenv("PARITY5_ONLY", "true")

    assert utils.env.get_env("PARITY5_ONLY") is None
    assert utils.env.parity5_only_enabled()
