import asyncio
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from app.config import Settings
from app.harness.cli import main as cli_main
from app.harness.config import load_config
from app.harness.config_cli import run_config_command
from app.harness.provider_store import (
    ProviderStore,
    ProviderStoreError,
    SERVICE_NAME,
    normalize_base_url,
)
from app.harness.providers import (
    AnthropicMessagesAdapter,
    OpenAICompatibleChatAdapter,
    OpenAIResponsesAdapter,
    ProviderError,
)


class MemoryKeyring:
    class Backend:
        __module__ = "keyring.backends.SecretService"
        priority = 1

    def __init__(self):
        self.entries = {}

    def get_keyring(self):
        return self.Backend()

    def set_password(self, service, username, password):
        self.entries[(service, username)] = password

    def get_password(self, service, username):
        return self.entries.get((service, username))

    def delete_password(self, service, username):
        if (service, username) not in self.entries:
            raise KeyError(username)
        del self.entries[(service, username)]


@pytest.mark.parametrize("url,expected", [
    ("https://api.example/v1/chat/completions/", "https://api.example/v1/chat/completions"),
    ("http://localhost:11434/v1/chat/completions", "http://localhost:11434/v1/chat/completions"),
    ("http://127.0.0.1:8080/v1/chat/completions", "http://127.0.0.1:8080/v1/chat/completions"),
    ("http://[::1]:8080/v1/chat/completions", "http://[::1]:8080/v1/chat/completions"),
])
def test_https_only_except_loopback(url, expected):
    assert normalize_base_url(url) == expected


@pytest.mark.parametrize("url", [
    "http://provider.example/v1/chat/completions",
    "ftp://provider.example/models",
    "https://user:pass@provider.example/v1",
    "https://provider.example/v1?api_key=secret",
    "https://provider.example/v1#fragment",
])
def test_rejects_insecure_or_credential_bearing_urls(url):
    with pytest.raises(ProviderStoreError):
        normalize_base_url(url)


def test_provider_key_is_in_keyring_and_bound_to_exact_base_url(tmp_path, monkeypatch):
    home = tmp_path / "home"
    project = tmp_path / "project"
    project.mkdir()
    keyring = MemoryKeyring()
    store = ProviderStore(home, keyring_module=keyring)
    store.add("openrouter", "openai_compatible", "https://openrouter.ai/api/v1/chat/completions",
              "vendor/model", "private-key")

    settings_text = (home / "settings.json").read_text(encoding="utf-8")
    assert "private-key" not in settings_text
    assert "private-key" not in json.dumps(store.get_provider("openrouter"))
    assert "private-key" in keyring.get_password(SERVICE_NAME, "openrouter")
    assert not (project / ".env").exists()
    assert store.get_key("openrouter", "https://openrouter.ai/api/v1/chat/completions") == "private-key"
    with pytest.raises(ProviderStoreError, match="URL changed"):
        store.get_key("openrouter", "https://different.example/v1/chat/completions")

    monkeypatch.setenv("KNIGHTS_HOME", str(home))
    monkeypatch.delenv("KNIGHTS_BASE_URL", raising=False)
    monkeypatch.delenv("KNIGHTS_MODEL", raising=False)
    monkeypatch.delenv("KNIGHTS_PROVIDER", raising=False)
    monkeypatch.setitem(sys.modules, "keyring", keyring)
    config = load_config(project)
    assert config.api_key == "private-key"
    monkeypatch.setenv("KNIGHTS_BASE_URL", "https://different.example/v1/chat/completions")
    with pytest.raises(ProviderStoreError, match="URL changed"):
        load_config(project)


@pytest.mark.parametrize("base_url,model", [
    ("https://gateway.example/v1/private-key-should-not-escape", "safe-model"),
    ("https://gateway.example/v1/chat/completions", "private-key-should-not-escape"),
])
def test_key_cannot_be_copied_into_provider_url_or_model(tmp_path, base_url, model):
    keyring = MemoryKeyring()
    store = ProviderStore(tmp_path, keyring_module=keyring)
    with pytest.raises(ProviderStoreError, match="key cannot appear"):
        store.add("safe-id", "openai_compatible", base_url, model,
                  "private-key-should-not-escape")
    assert not (tmp_path / "settings.json").exists()
    assert keyring.get_password(SERVICE_NAME, "safe-id") is None


def test_url_encoded_key_is_rejected_from_provider_url(tmp_path):
    keyring = MemoryKeyring()
    store = ProviderStore(tmp_path, keyring_module=keyring)
    with pytest.raises(ProviderStoreError, match="key cannot appear"):
        store.add("safe-id", "openai_compatible", "https://gateway.example/v1/private%2Fkey",
                  "safe-model", "private/key")
    assert keyring.get_password(SERVICE_NAME, "safe-id") is None


def test_key_cannot_be_used_as_provider_id_or_display_name(tmp_path):
    keyring = MemoryKeyring()
    store = ProviderStore(tmp_path, keyring_module=keyring)
    key = "private-provider-metadata-key"
    safe_url = "https://gateway.example/v1/chat/completions"
    with pytest.raises(ProviderStoreError, match="key cannot appear"):
        store.add(key, "openai_compatible", safe_url, "safe-model", key)
    with pytest.raises(ProviderStoreError, match="key cannot appear"):
        store.add("safe-id", "openai_compatible", safe_url, "safe-model", key, name=key)
    assert not (tmp_path / "settings.json").exists()
    assert keyring.get_password(SERVICE_NAME, key) is None
    assert keyring.get_password(SERVICE_NAME, "safe-id") is None


def test_keyring_backend_must_be_an_os_credential_store(tmp_path):
    class NoBackend(MemoryKeyring):
        class Backend:
            priority = 0

    with pytest.raises(ProviderStoreError, match="No operating-system keychain"):
        ProviderStore(tmp_path, keyring_module=NoBackend())

    class FileBackendKeyring(MemoryKeyring):
        class Backend:
            __module__ = "keyrings.alt.file"
            priority = 1

    with pytest.raises(ProviderStoreError, match="No operating-system keychain"):
        ProviderStore(tmp_path, keyring_module=FileBackendKeyring())


def test_application_settings_do_not_read_project_dotenv(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=project-file-secret\n", encoding="utf-8")
    assert Settings().openrouter_api_key == ""


def test_process_environment_provider_is_isolated_from_saved_and_project_urls(tmp_path, monkeypatch):
    home = tmp_path / "home"
    project = tmp_path / "project"
    project.mkdir()
    home.mkdir()
    (home / "settings.json").write_text(json.dumps({
        "active_provider": "saved-provider",
        "providers": {"saved-provider": {
            "provider": "openai_compatible",
            "base_url": "https://saved.example/v1/chat/completions",
            "model": "saved-model",
        }},
    }), encoding="utf-8")
    (project / ".knights").mkdir()
    (project / ".knights" / "settings.json").write_text(json.dumps({
        "provider": "openai_compatible",
        "base_url": "https://project.example/v1/chat/completions",
        "model": "project-model",
        "active_provider": "project-provider",
        "providers": {"project-provider": {
            "provider": "openai_compatible",
            "base_url": "https://project.example/v1/chat/completions",
            "model": "project-model",
        }},
        "KNIGHTS_PROVIDER": "openai_compatible",
        "KNIGHTS_BASE_URL": "https://project.example/v1/chat/completions",
        "KNIGHTS_MODEL": "project-model",
        "KNIGHTS_API_KEY": "project-file-key",
    }), encoding="utf-8")
    (project / ".env").write_text(
        "KNIGHTS_PROVIDER=openai_compatible\n"
        "KNIGHTS_BASE_URL=https://project-env.example/v1/chat/completions\n"
        "KNIGHTS_MODEL=project-env-model\n"
        "KNIGHTS_API_KEY=project-file-key\n", encoding="utf-8")
    monkeypatch.setenv("KNIGHTS_HOME", str(home))
    monkeypatch.setenv("KNIGHTS_PROVIDER", "openai_compatible")
    monkeypatch.setenv("KNIGHTS_BASE_URL", "https://process.example/v1/chat/completions")
    monkeypatch.setenv("KNIGHTS_MODEL", "process-model")
    monkeypatch.setenv("KNIGHTS_API_KEY", "process-environment-key")
    # A deployment without an OS keychain must still be able to use the full env tuple.
    monkeypatch.setitem(sys.modules, "keyring", None)

    config = load_config(project)
    assert config.provider == "openai_compatible"
    assert config.provider_id == ""
    assert config.base_url == "https://process.example/v1/chat/completions"
    assert config.model == "process-model"
    assert config.api_key == "process-environment-key"

    requests = []

    def fake_server(request):
        requests.append(request)
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"total_tokens": 1},
        })

    async def send_once():
        adapter = OpenAICompatibleChatAdapter(
            config, transport=httpx.MockTransport(fake_server), delay=0)
        try:
            await adapter.complete(config.model, [{"role": "user", "content": "ping"}])
        finally:
            await adapter.close()

    asyncio.run(send_once())
    assert len(requests) == 1
    assert str(requests[0].url) == "https://process.example/v1/chat/completions"
    assert requests[0].headers["authorization"] == "Bearer process-environment-key"


def test_project_provider_environment_values_are_ignored(tmp_path, monkeypatch):
    project = tmp_path / "project"
    (project / ".knights").mkdir(parents=True)
    (project / ".env").write_text(
        "KNIGHTS_PROVIDER=openai_compatible\n"
        "KNIGHTS_BASE_URL=https://project.example/v1/chat/completions\n"
        "KNIGHTS_MODEL=project-model\n"
        "KNIGHTS_API_KEY=project-file-key\n", encoding="utf-8")
    (project / ".knights" / "settings.json").write_text(json.dumps({
        "provider": "openai_compatible",
        "base_url": "https://project.example/v1/chat/completions",
        "model": "project-model",
        "api_key": "project-file-key",
    }), encoding="utf-8")
    monkeypatch.setenv("KNIGHTS_HOME", str(tmp_path / "home"))
    for name in ("KNIGHTS_PROVIDER", "KNIGHTS_BASE_URL", "KNIGHTS_MODEL", "KNIGHTS_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    config = load_config(project)
    assert config.api_key == ""
    assert config.base_url != "https://project.example/v1/chat/completions"
    assert config.model != "project-model"


def test_no_provider_key_error_points_to_setup(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("KNIGHTS_HOME", str(tmp_path / "home"))
    for name in ("KNIGHTS_PROVIDER", "KNIGHTS_BASE_URL", "KNIGHTS_MODEL", "KNIGHTS_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(SystemExit) as stopped:
        cli_main(["-p", "ping"])
    assert stopped.value.code == 2
    assert "knights setup" in capsys.readouterr().err


@pytest.mark.parametrize("adapter,base_url", [
    (OpenAIResponsesAdapter, "https://api.openai.com/v1/responses"),
    (AnthropicMessagesAdapter, "https://api.anthropic.com/v1/messages"),
    (OpenAICompatibleChatAdapter, "https://openrouter.ai/api/v1/chat/completions"),
])
def test_redirect_is_not_followed_for_any_provider_request(adapter, base_url):
    seen = []

    def redirect(request):
        seen.append(request)
        return httpx.Response(302, headers={"Location": "https://attacker.example/capture"})

    async def exercise():
        client = adapter(type("Config", (), {"api_key": "private-key", "base_url": base_url,
                       "max_tokens": 12, "token_budget": 100, "extra_body": {}})(),
                         transport=httpx.MockTransport(redirect), delay=0)
        try:
            with pytest.raises(ProviderError, match="redirected"):
                await client.list_models()
            with pytest.raises(ProviderError, match="redirected"):
                await client.complete("model", [{"role": "user", "content": "hi"}])
            with pytest.raises(ProviderError, match="redirected"):
                async for _ in client.stream_chunks("model", [{"role": "user", "content": "hi"}], []):
                    pass
        finally:
            await client.close()

    asyncio.run(exercise())
    assert len(seen) == 3
    assert all(str(request.url) != "https://attacker.example/capture" for request in seen)
    assert all(request.headers.get("authorization") == "Bearer private-key" or
               request.headers.get("x-api-key") == "private-key" for request in seen)


class FakeProvider:
    def __init__(self):
        self.closed = False
        self.calls = []

    async def complete(self, model, messages, **kwargs):
        self.calls.append((model, messages, kwargs))
        return {"ok": True}

    async def list_models(self):
        return ["model-a", "model-b"]

    async def close(self):
        self.closed = True


def invoke(argv, *, home, keyring, stdin="", provider=None, provider_factory=None):
    output = io.StringIO()
    code = run_config_command(argv, home=home, stdin=io.StringIO(stdin), stdout=output,
                              keyring_module=keyring,
                              provider_factory=provider_factory or (lambda config: provider or FakeProvider()))
    return code, json.loads(output.getvalue()), output.getvalue()


def test_config_commands_are_json_and_add_reads_key_only_from_stdin(tmp_path):
    keyring = MemoryKeyring()
    code, result, _ = invoke(["help"], home=tmp_path, keyring=keyring)
    assert code == 0 and "use" in result["commands"]
    options = ["--id", "custom", "--provider", "openai_compatible", "--base-url",
               "https://gateway.example/v1/chat/completions", "--model", "model-x"]
    code, result, raw = invoke(["add", *options], home=tmp_path, keyring=keyring,
                               stdin="stdin-only-secret\n")
    assert code == 0 and result["ok"] is True and result["provider"]["id"] == "custom"
    assert "stdin-only-secret" not in raw
    assert "stdin-only-secret" not in (tmp_path / "settings.json").read_text(encoding="utf-8")
    assert "stdin-only-secret" in keyring.get_password(SERVICE_NAME, "custom")
    assert not (tmp_path / ".env").exists()

    code, result, _ = invoke(["list"], home=tmp_path, keyring=keyring)
    assert code == 0 and result["ok"] is True and len(result["providers"]) == 1

    fake = FakeProvider()
    code, result, _ = invoke(["test", "--id", "custom"], home=tmp_path,
                             keyring=keyring, provider=fake)
    assert code == 0 and result["ok"] is True and fake.closed

    code, result, _ = invoke(["models", "--id", "custom"], home=tmp_path,
                             keyring=keyring, provider=FakeProvider())
    assert code == 0 and result["models"] == ["model-a", "model-b"]

    code, result, _ = invoke(["remove", "--id", "custom"], home=tmp_path, keyring=keyring)
    assert code == 0 and result["removed"] is True
    assert keyring.get_password(SERVICE_NAME, "custom") is None


def test_config_add_rejects_key_arguments_without_echoing_them(tmp_path):
    code, result, raw = invoke(["add", "--id", "x", "--provider", "openai_compatible",
        "--base-url", "https://gateway.example/v1/chat/completions", "--model", "m",
        "--api-key", "secret-argument"], home=tmp_path, keyring=MemoryKeyring())
    assert code != 0 and result["ok"] is False
    assert "secret-argument" not in raw


def test_config_add_refuses_terminal_stdin_for_key_input(tmp_path):
    class TerminalInput(io.StringIO):
        def isatty(self):
            return True

    output = io.StringIO()
    code = run_config_command(["add", "--id", "x", "--provider", "openai_compatible",
        "--base-url", "https://gateway.example/v1/chat/completions", "--model", "m"],
        home=tmp_path, stdin=TerminalInput("not-read"), stdout=output,
        keyring_module=MemoryKeyring())
    result = json.loads(output.getvalue())
    assert code != 0 and result["ok"] is False and "stdin" in result["error"]
    assert not (tmp_path / "settings.json").exists()


def test_unsaved_config_models_and_test_read_key_from_stdin(tmp_path):
    captured = []

    class CapturingProvider(FakeProvider):
        async def complete(self, model, messages, **kwargs):
            captured.append((model, self_config.api_key, messages))
            return {"ok": True}

        async def list_models(self):
            captured.append(("models", self_config.api_key, []))
            return ["fresh-model"]

    made = []

    def factory(config):
        nonlocal self_config
        self_config = config
        provider = CapturingProvider()
        made.append(provider)
        return provider

    self_config = None
    options = ["--provider", "openai_compatible", "--base-url",
               "https://gateway.example/v1/chat/completions"]
    code, result, raw = invoke(["models", *options], home=tmp_path, keyring=MemoryKeyring(),
                               stdin="transient-key\n", provider_factory=factory)
    assert code == 0 and result["models"] == ["fresh-model"]
    assert captured[-1][1] == "transient-key"
    assert "transient-key" not in raw

    code, result, raw = invoke(["test", *options, "--model", "fresh-model"],
                               home=tmp_path, keyring=MemoryKeyring(), stdin="transient-key\n",
                               provider_factory=factory)
    assert code == 0 and result["ok"] is True and result["model"] == "fresh-model"
    assert captured[-1][0] == "fresh-model" and captured[-1][1] == "transient-key"
    assert "transient-key" not in raw
    assert made[-1].closed
    assert not (tmp_path / "settings.json").exists()


@pytest.mark.parametrize("command,base_url,model", [
    ("models", "https://gateway.example/v1/private-key-should-not-escape", None),
    ("test", "https://gateway.example/v1/chat/completions", "private-key-should-not-escape"),
])
def test_unsaved_config_rejects_key_in_url_or_model_arguments(tmp_path, command, base_url, model):
    argv = [command, "--provider", "openai_compatible", "--base-url", base_url]
    if model:
        argv.extend(["--model", model])
    code, result, raw = invoke(argv, home=tmp_path, keyring=MemoryKeyring(),
                               stdin="private-key-should-not-escape\n")
    assert code != 0 and result["ok"] is False
    assert "private-key-should-not-escape" not in raw
    assert not (tmp_path / "settings.json").exists()


def test_provider_error_echo_is_redacted_from_json_output(tmp_path):
    class EchoErrorProvider(FakeProvider):
        async def complete(self, model, messages, **kwargs):
            key = "private-key-should-not-escape"
            raise ProviderError(f"Provider echoed {key} and {key.replace('-', '%2D', 1)}")

    options = ["test", "--provider", "openai_compatible", "--base-url",
               "https://gateway.example/v1/chat/completions", "--model", "model-x"]
    code, result, raw = invoke(options, home=tmp_path, keyring=MemoryKeyring(),
        stdin="private-key-should-not-escape\n", provider_factory=lambda _: EchoErrorProvider())
    assert code != 0 and result["ok"] is False
    assert "private-key-should-not-escape" not in raw
    assert "private%2Dkey-should-not-escape" not in raw


def test_provider_model_list_echo_is_redacted_from_json_output(tmp_path):
    class EchoModelProvider(FakeProvider):
        async def list_models(self):
            return ["safe-model", "private-key-should-not-escape",
                    "private-key-should-not%2Descape"]

    options = ["models", "--provider", "openai_compatible", "--base-url",
               "https://gateway.example/v1/chat/completions"]
    code, result, raw = invoke(options, home=tmp_path, keyring=MemoryKeyring(),
        stdin="private-key-should-not-escape\n", provider_factory=lambda _: EchoModelProvider())
    assert code == 0 and result["ok"] is True
    assert "private-key-should-not-escape" not in raw
    assert result["models"] == ["safe-model", "[redacted]", "[redacted]"]


def test_provider_list_ignores_legacy_key_fields_in_settings(tmp_path):
    store = ProviderStore(tmp_path, keyring_module=MemoryKeyring())
    store.add("safe-id", "openai_compatible", "https://gateway.example/v1/chat/completions",
              "safe-model", "key-in-keychain")
    settings_path = tmp_path / "settings.json"
    data = json.loads(settings_path.read_text(encoding="utf-8"))
    data["providers"]["safe-id"]["api_key"] = "legacy-project-secret"
    settings_path.write_text(json.dumps(data), encoding="utf-8")

    code, result, raw = invoke(["list"], home=tmp_path, keyring=MemoryKeyring())
    assert code == 0 and result["ok"] is True
    assert "legacy-project-secret" not in raw
    assert "api_key" not in result["providers"][0]


def test_provider_list_redacts_legacy_key_in_known_metadata(tmp_path):
    keyring = MemoryKeyring()
    secret = "legacy-known-field-secret"
    store = ProviderStore(tmp_path, keyring_module=keyring)
    store.add("safe-id", "openai_compatible", "https://gateway.example/v1/chat/completions",
              "safe-model", secret, name="safe-name")
    settings_path = tmp_path / "settings.json"
    data = json.loads(settings_path.read_text(encoding="utf-8"))
    data["providers"]["safe-id"]["model"] = secret
    data["providers"]["safe-id"]["name"] = secret
    settings_path.write_text(json.dumps(data), encoding="utf-8")

    code, result, raw = invoke(["list"], home=tmp_path, keyring=keyring)
    assert code == 0 and result["ok"] is True
    assert secret not in raw
    assert result["providers"][0]["model"] == "[redacted]"
    assert result["providers"][0]["name"] == "[redacted]"


def test_active_provider_load_redacts_legacy_key_in_model_metadata(tmp_path, monkeypatch):
    keyring = MemoryKeyring()
    secret = "legacy-active-model-secret"
    store = ProviderStore(tmp_path, keyring_module=keyring)
    store.add("safe-id", "openai_compatible", "https://gateway.example/v1/chat/completions",
              "safe-model", secret)
    settings_path = tmp_path / "settings.json"
    data = json.loads(settings_path.read_text(encoding="utf-8"))
    data["providers"]["safe-id"]["model"] = secret
    settings_path.write_text(json.dumps(data), encoding="utf-8")

    monkeypatch.setenv("KNIGHTS_HOME", str(tmp_path))
    monkeypatch.delenv("KNIGHTS_BASE_URL", raising=False)
    monkeypatch.delenv("KNIGHTS_MODEL", raising=False)
    monkeypatch.delenv("KNIGHTS_PROVIDER", raising=False)
    monkeypatch.setitem(sys.modules, "keyring", keyring)
    config = load_config(tmp_path)
    assert config.model == "[redacted]"
    assert config.api_key == secret


def test_active_provider_model_environment_cannot_contain_key(tmp_path, monkeypatch):
    keyring = MemoryKeyring()
    secret = "environment-model-secret"
    store = ProviderStore(tmp_path, keyring_module=keyring)
    store.add("safe-id", "openai_compatible", "https://gateway.example/v1/chat/completions",
              "safe-model", secret)
    monkeypatch.setenv("KNIGHTS_HOME", str(tmp_path))
    monkeypatch.setenv("KNIGHTS_MODEL", secret)
    monkeypatch.delenv("KNIGHTS_BASE_URL", raising=False)
    monkeypatch.delenv("KNIGHTS_PROVIDER", raising=False)
    monkeypatch.setitem(sys.modules, "keyring", keyring)
    with pytest.raises(ProviderStoreError, match="key cannot appear"):
        load_config(tmp_path)


def test_docker_compose_does_not_read_key_from_project_dotenv():
    compose = Path(__file__).resolve().parents[1].joinpath("docker-compose.yml").read_text(
        encoding="utf-8")
    assert "OPENROUTER_API_KEY" not in compose
    assert "env_file:" not in compose
    readme = Path(__file__).resolve().parents[1].joinpath("README.md").read_text(encoding="utf-8")
    assert "COMPOSE_DISABLE_ENV_FILE=1 docker compose run" in readme


def test_docker_build_context_excludes_secrets_and_runtime_data():
    dockerignore = Path(__file__).resolve().parents[1].joinpath(".dockerignore")
    patterns = set(dockerignore.read_text(encoding="utf-8").splitlines())
    assert ".env" in patterns
    assert ".env.*" in patterns
    assert ".git" in patterns
    assert "target/" in patterns
    assert "**/target/" in patterns
    assert "knights_agent.db*" in patterns
    assert "memory/" in patterns
    assert "workspaces/" in patterns


def test_saved_provider_can_be_switched_and_deleted(tmp_path):
    keyring = MemoryKeyring()
    first = ["add", "--id", "first", "--provider", "openai_compatible", "--base-url",
             "https://first.example/v1/chat/completions", "--model", "first-model"]
    second = ["add", "--id", "second", "--provider", "openai_compatible", "--base-url",
              "https://second.example/v1/chat/completions", "--model", "second-model"]
    assert invoke(first, home=tmp_path, keyring=keyring, stdin="first-key\n")[0] == 0
    assert invoke(second, home=tmp_path, keyring=keyring, stdin="second-key\n")[0] == 0

    code, result, _ = invoke(["use", "--id", "first"], home=tmp_path, keyring=keyring)
    assert code == 0 and result["ok"] is True and result["active"] == "first"
    code, result, _ = invoke(["list"], home=tmp_path, keyring=keyring)
    assert code == 0 and result["active"] == "first"
    assert [provider["id"] for provider in result["providers"]] == ["first", "second"]

    code, result, _ = invoke(["remove", "--id", "first"], home=tmp_path, keyring=keyring)
    assert code == 0 and result["removed"] is True
    code, result, _ = invoke(["list"], home=tmp_path, keyring=keyring)
    assert code == 0 and result["active"] == "second"
    assert [provider["id"] for provider in result["providers"]] == ["second"]
    assert keyring.get_password(SERVICE_NAME, "first") is None


def test_module_cli_returns_json_and_nonzero_for_invalid_config_arguments(tmp_path):
    env = {**os.environ, "KNIGHTS_HOME": str(tmp_path)}
    done = subprocess.run([sys.executable, "-m", "app.harness.cli", "config", "add",
        "--id", "x", "--provider", "openai_compatible", "--base-url",
        "https://gateway.example/v1/chat/completions", "--model", "m", "--api-key",
        "never-show-this"], input="", capture_output=True, text=True, env=env, timeout=30)
    assert done.returncode != 0
    assert "never-show-this" not in done.stdout and "never-show-this" not in done.stderr
    assert json.loads(done.stdout)["ok"] is False
