"""Provider metadata and URL-bound credentials stored in the OS keychain."""
from __future__ import annotations

import ipaddress
import json
import os
import re
import tempfile
from pathlib import Path
from urllib.parse import quote, quote_plus, unquote, urlsplit, urlunsplit

SERVICE_NAME = "knights-agent/provider"
PROVIDER_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
PROVIDER_KINDS = {"openai_responses", "anthropic_messages", "openai_compatible"}


class ProviderStoreError(RuntimeError):
    """Safe provider configuration or keychain error."""


def normalize_base_url(value: str) -> str:
    """Validate endpoint transport and return a stable URL for key binding."""
    if not isinstance(value, str) or not value:
        raise ProviderStoreError("A provider base URL is required.")
    try:
        parsed = urlsplit(value)
        host = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        raise ProviderStoreError("The provider base URL is invalid.") from exc
    if parsed.scheme.lower() not in {"http", "https"} or not host:
        raise ProviderStoreError("The provider URL must use HTTPS, except for localhost.")
    if parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment:
        raise ProviderStoreError("The provider URL cannot contain credentials, a query, or a fragment.")
    local = host.lower() == "localhost"
    try:
        local = local or ipaddress.ip_address(host).is_loopback
    except ValueError:
        pass
    if parsed.scheme.lower() != "https" and not (parsed.scheme.lower() == "http" and local):
        raise ProviderStoreError("Provider URLs must use HTTPS; HTTP is allowed only for localhost.")
    if port is not None and not (1 <= port <= 65535):
        raise ProviderStoreError("The provider URL port is invalid.")
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/") or "/"
    return urlunsplit((parsed.scheme.lower(), netloc, path, "", ""))


def validate_provider_id(value: str) -> str:
    if not isinstance(value, str) or not PROVIDER_ID.fullmatch(value):
        raise ProviderStoreError("Provider ID must use 1-64 letters, numbers, dots, underscores, or hyphens.")
    return value


def validate_key_separation(api_key: str, *metadata_values: str) -> None:
    """Prevent a credential from entering URL, model, or provider metadata."""
    if not api_key:
        return
    variants = secret_variants(api_key)
    for value in metadata_values:
        if not isinstance(value, str):
            continue
        if any(secret in value or secret in unquote(value) for secret in variants):
            raise ProviderStoreError("The API key cannot appear in the URL or provider metadata.")


def secret_variants(api_key: str) -> tuple[str, ...]:
    return tuple(sorted({api_key, quote(api_key, safe=""), quote_plus(api_key, safe="")},
                        key=len, reverse=True))


def redact_secret(value: str, api_key: str) -> str:
    variants = secret_variants(api_key) if api_key else ()
    for secret in variants:
        value = value.replace(secret, "[redacted]")
    decoded = unquote(value)
    if any(secret in decoded for secret in variants):
        for secret in variants:
            decoded = decoded.replace(secret, "[redacted]")
        return decoded
    return value


def _read_settings(home: Path) -> dict:
    path = home / "settings.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProviderStoreError("Could not read user settings.") from exc
    if not isinstance(data, dict):
        raise ProviderStoreError("User settings must contain a JSON object.")
    return data


def _write_settings(home: Path, data: dict) -> None:
    path = home / "settings.json"
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, temporary = tempfile.mkstemp(prefix=".settings-", dir=path.parent)
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as file:
            json.dump(data, file, indent=2, ensure_ascii=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
        try:
            path.chmod(0o600)
        except OSError:
            pass
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class ProviderStore:
    """Metadata stays in user settings; API keys stay in the OS keychain."""

    def __init__(self, home: Path, keyring_module=None):
        self.home = Path(home)
        if keyring_module is None:
            try:
                import keyring as keyring_module
            except ImportError as exc:
                raise ProviderStoreError("Install the Python keyring package to manage provider keys.") from exc
        self.keyring = keyring_module
        try:
            backend = self.keyring.get_keyring()
            priority = getattr(backend, "priority", 1)
            module = type(backend).__module__
            os_backends = ("keyring.backends.Windows", "keyring.backends.macOS",
                           "keyring.backends.SecretService", "keyring.backends.kwallet")
            is_os_backend = any(module == name or module.startswith(name + ".")
                                for name in os_backends)
            if priority is None or priority <= 0 or not is_os_backend:
                raise ProviderStoreError("No operating-system keychain is available for provider keys.")
        except ProviderStoreError:
            raise
        except Exception as exc:
            raise ProviderStoreError("Could not access the operating-system keychain.") from exc

    def providers(self) -> tuple[dict, str | None]:
        data = _read_settings(self.home)
        providers = data.get("providers", {})
        if not isinstance(providers, dict):
            raise ProviderStoreError("Provider settings are invalid.")
        active = data.get("active_provider")
        return providers, active if isinstance(active, str) else None

    def add(self, provider_id: str, provider: str, base_url: str, model: str,
            api_key: str, *, name: str | None = None) -> dict:
        provider_id = validate_provider_id(provider_id)
        if provider not in PROVIDER_KINDS:
            raise ProviderStoreError("Choose a supported provider adapter.")
        base_url = normalize_base_url(base_url)
        if not isinstance(model, str) or not model.strip() or "\n" in model or "\r" in model:
            raise ProviderStoreError("A single-line model ID is required.")
        if not isinstance(api_key, str) or "\n" in api_key or "\r" in api_key:
            raise ProviderStoreError("The key input must be one line.")
        metadata = {"provider": provider, "base_url": base_url, "model": model.strip(),
                    "name": (name or provider_id).strip()}
        if not metadata["name"] or "\n" in metadata["name"] or "\r" in metadata["name"]:
            raise ProviderStoreError("Provider display name must be a single line.")
        validate_key_separation(api_key, provider_id, metadata["base_url"], metadata["model"],
                                metadata["name"])
        credential = json.dumps({"base_url": base_url, "api_key": api_key}, ensure_ascii=False)
        try:
            self.keyring.set_password(SERVICE_NAME, provider_id, credential)
        except Exception as exc:
            raise ProviderStoreError("Could not save the provider key in the operating-system keychain.") from exc
        try:
            data = _read_settings(self.home)
            providers = data.setdefault("providers", {})
            if not isinstance(providers, dict):
                raise ProviderStoreError("Provider settings are invalid.")
            providers[provider_id] = metadata
            data["active_provider"] = provider_id
            data["provider"] = provider
            data["base_url"] = base_url
            data["model"] = metadata["model"]
            _write_settings(self.home, data)
        except Exception:
            try:
                self.keyring.delete_password(SERVICE_NAME, provider_id)
            except Exception:
                pass
            raise
        return metadata

    def _read_credential(self, provider_id: str) -> tuple[str, str] | None:
        try:
            encoded = self.keyring.get_password(SERVICE_NAME, provider_id)
        except Exception as exc:
            raise ProviderStoreError("Could not read the provider key from the operating-system keychain.") from exc
        if encoded is None:
            return None
        try:
            credential = json.loads(encoded)
            stored_url = normalize_base_url(credential["base_url"])
            api_key = credential["api_key"]
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ProviderStoreError("The provider keychain entry is invalid; enter the key again.") from exc
        if not isinstance(api_key, str):
            raise ProviderStoreError("The provider keychain entry is invalid; enter the key again.")
        return stored_url, api_key

    def get_key(self, provider_id: str, base_url: str) -> str | None:
        provider_id = validate_provider_id(provider_id)
        expected_url = normalize_base_url(base_url)
        credential = self._read_credential(provider_id)
        if credential is None:
            return None
        stored_url, api_key = credential
        if stored_url != expected_url:
            raise ProviderStoreError("The provider URL changed. Enter the API key again with `knights config add`.")
        return api_key

    def get_provider(self, provider_id: str) -> dict:
        provider_id = validate_provider_id(provider_id)
        providers, _ = self.providers()
        metadata = providers.get(provider_id)
        if not isinstance(metadata, dict):
            raise ProviderStoreError("Provider was not found.")
        required = ("provider", "base_url", "model")
        if any(not isinstance(metadata.get(k), str) or not metadata[k] for k in required):
            raise ProviderStoreError("Provider settings are invalid.")
        credential = self._read_credential(provider_id)
        api_key = credential[1] if credential else ""
        if api_key:
            validate_key_separation(api_key, provider_id)
        public = {key: metadata[key] for key in required}
        if isinstance(metadata.get("name"), str):
            public["name"] = metadata["name"]
        public = {key: redact_secret(value, api_key) if isinstance(value, str) else value
                  for key, value in public.items()}
        public["base_url"] = redact_secret(normalize_base_url(metadata["base_url"]), api_key)
        return public

    def activate(self, provider_id: str) -> dict:
        """Make a saved provider active without changing its key or endpoint."""
        provider_id = validate_provider_id(provider_id)
        public = self.get_provider(provider_id)
        data = _read_settings(self.home)
        providers = data.get("providers", {})
        metadata = providers.get(provider_id) if isinstance(providers, dict) else None
        if not isinstance(metadata, dict):
            raise ProviderStoreError("Provider was not found.")
        self.get_key(provider_id, metadata["base_url"])
        data["active_provider"] = provider_id
        data["provider"] = metadata["provider"]
        data["base_url"] = metadata["base_url"]
        data["model"] = metadata["model"]
        _write_settings(self.home, data)
        return {"id": provider_id, **public}

    def remove(self, provider_id: str) -> bool:
        provider_id = validate_provider_id(provider_id)
        data = _read_settings(self.home)
        providers = data.get("providers", {})
        if not isinstance(providers, dict) or provider_id not in providers:
            return False
        try:
            if self.keyring.get_password(SERVICE_NAME, provider_id) is not None:
                self.keyring.delete_password(SERVICE_NAME, provider_id)
        except Exception as exc:
            raise ProviderStoreError("Could not remove the provider key from the operating-system keychain.") from exc
        del providers[provider_id]
        if data.get("active_provider") == provider_id:
            replacement = next(iter(providers), None)
            if replacement:
                chosen = providers[replacement]
                data["active_provider"] = replacement
                data["provider"] = chosen["provider"]
                data["base_url"] = chosen["base_url"]
                data["model"] = chosen["model"]
            else:
                data.pop("active_provider", None)
                data.pop("providers", None)
                data.pop("provider", None)
                data.pop("base_url", None)
                data.pop("model", None)
        _write_settings(self.home, data)
        return True
