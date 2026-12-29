"""Machine-readable provider management commands for ``knights config``."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import TextIO

from app.harness.config import Config
from app.harness.provider_store import (
    PROVIDER_KINDS,
    ProviderStore,
    ProviderStoreError,
    normalize_base_url,
    redact_secret,
    validate_key_separation,
)
from app.harness.providers import ProviderError, create_provider


class _JsonParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError("Invalid config command arguments.")

    def exit(self, status=0, message=None):
        if status:
            raise ValueError("Invalid config command arguments.")
        raise SystemExit(0)


def _emit(stream: TextIO, value: dict) -> None:
    stream.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")
    stream.flush()


def _parser() -> argparse.ArgumentParser:
    parser = _JsonParser(prog="knights config", add_help=False)
    commands = parser.add_subparsers(dest="command", required=True, parser_class=_JsonParser)
    add = commands.add_parser("add", add_help=False)
    add.add_argument("--id", required=True)
    add.add_argument("--provider", required=True,
                     choices=("openai_responses", "anthropic_messages", "openai_compatible"))
    add.add_argument("--base-url", required=True)
    add.add_argument("--model", required=True)
    add.add_argument("--name")
    test = commands.add_parser("test", add_help=False)
    test.add_argument("--id")
    test.add_argument("--provider", choices=tuple(sorted(PROVIDER_KINDS)))
    test.add_argument("--base-url")
    test.add_argument("--model")
    listing = commands.add_parser("list", add_help=False)
    listing.add_argument("--id")
    remove = commands.add_parser("remove", add_help=False)
    remove.add_argument("--id", required=True)
    use = commands.add_parser("use", add_help=False)
    use.add_argument("--id", required=True)
    models = commands.add_parser("models", add_help=False)
    models.add_argument("--id")
    models.add_argument("--provider", choices=tuple(sorted(PROVIDER_KINDS)))
    models.add_argument("--base-url")
    commands.add_parser("help", add_help=False)
    return parser


def _provider_config(store: ProviderStore, provider_id: str) -> Config:
    metadata = store.get_provider(provider_id)
    api_key = store.get_key(provider_id, metadata["base_url"]) or ""
    return Config(provider=metadata["provider"], provider_id=provider_id,
                  base_url=metadata["base_url"], model=metadata["model"], api_key=api_key)


def _read_key(stdin: TextIO) -> str:
    if getattr(stdin, "isatty", lambda: False)():
        raise ProviderStoreError("Pipe one API key line to stdin; key arguments are not accepted.")
    raw = stdin.read()
    api_key = raw.removesuffix("\n").removesuffix("\r")
    if "\n" in api_key or "\r" in api_key:
        raise ProviderStoreError("Provider key input must contain one line.")
    return api_key


def _ephemeral_config(args, stdin: TextIO, *, needs_model: bool) -> Config:
    if not args.provider or not args.base_url:
        raise ProviderStoreError("Use --id or provide --provider and --base-url.")
    model = getattr(args, "model", None)
    if needs_model and not model:
        raise ProviderStoreError("A model ID is required for a connection test.")
    if not needs_model and model:
        raise ProviderStoreError("Do not pass --model when listing models.")
    base_url = normalize_base_url(args.base_url)
    api_key = _read_key(stdin)
    validate_key_separation(api_key, base_url, model or "")
    return Config(provider=args.provider, base_url=base_url, model=model or "", api_key=api_key)


async def _test_provider(config: Config, provider_factory) -> None:
    client = provider_factory(config)
    try:
        await client.complete(config.model, [{"role": "user", "content": "Reply with OK."}],
                              max_tokens=16)
    finally:
        await client.close()


async def _list_models(config: Config, provider_factory) -> list[str]:
    client = provider_factory(config)
    try:
        return [redact_secret(model, config.api_key) for model in await client.list_models()]
    finally:
        await client.close()


def run_config_command(argv: list[str], *, home: Path, stdin: TextIO | None = None,
                       stdout: TextIO | None = None, keyring_module=None,
                       provider_factory=create_provider) -> int:
    """Run one config subcommand and emit exactly one JSON result on stdout."""
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    api_key = ""
    try:
        args = _parser().parse_args(argv)
        if args.command == "help":
            _emit(stdout, {"ok": True, "commands": ["add", "test", "list", "use", "remove", "models"]})
            return 0
        if args.command == "add":
            store = ProviderStore(home, keyring_module=keyring_module)
            api_key = _read_key(stdin)
            metadata = store.add(args.id, args.provider, args.base_url, args.model, api_key,
                                 name=args.name)
            _emit(stdout, {"ok": True, "command": "add", "provider": {"id": args.id, **metadata}})
            return 0
        if args.command == "list":
            store = ProviderStore(home, keyring_module=keyring_module)
            providers, active = store.providers()
            if active not in providers:
                active = None
            if args.id:
                provider = store.get_provider(args.id)
                items = [{"id": args.id, **provider}]
            else:
                items = [{"id": key, **store.get_provider(key)} for key in providers]
            _emit(stdout, {"ok": True, "command": "list", "active": active, "providers": items})
            return 0
        if args.command == "remove":
            store = ProviderStore(home, keyring_module=keyring_module)
            removed = store.remove(args.id)
            _emit(stdout, {"ok": removed, "command": "remove", "removed": removed})
            return 0 if removed else 1
        if args.command == "use":
            store = ProviderStore(home, keyring_module=keyring_module)
            provider = store.activate(args.id)
            _emit(stdout, {"ok": True, "command": "use", "active": args.id,
                           "provider": provider})
            return 0
        if args.command == "models":
            if args.id:
                if args.provider or args.base_url:
                    raise ProviderStoreError("Use either --id or an unsaved provider configuration.")
                config = _provider_config(ProviderStore(home, keyring_module=keyring_module), args.id)
            else:
                config = _ephemeral_config(args, stdin, needs_model=False)
            api_key = config.api_key
            models = asyncio.run(_list_models(config, provider_factory))
            _emit(stdout, {"ok": True, "command": "models", "id": args.id, "models": models})
            return 0
        if args.command == "test":
            if args.id:
                if args.provider or args.base_url or args.model:
                    raise ProviderStoreError("Use either --id or an unsaved provider configuration.")
                config = _provider_config(ProviderStore(home, keyring_module=keyring_module), args.id)
            else:
                config = _ephemeral_config(args, stdin, needs_model=True)
            api_key = config.api_key
            asyncio.run(_test_provider(config, provider_factory))
            _emit(stdout, {"ok": True, "command": "test", "id": args.id, "model": config.model})
            return 0
        raise ProviderStoreError("Unsupported config command.")
    except SystemExit:
        _emit(stdout, {"ok": True, "commands": ["add", "test", "list", "use", "remove", "models"]})
        return 0
    except (ProviderStoreError, ProviderError, ValueError, OSError) as exc:
        _emit(stdout, {"ok": False, "error": redact_secret(str(exc), api_key)})
        return 2
    except Exception:
        # Keep OS keychain/backend exception text and response bodies out of JSON.
        _emit(stdout, {"ok": False, "error": "Provider command failed."})
        return 2
