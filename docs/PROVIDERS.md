# Providers

Run `knights setup` to configure the interactive harness without editing files. Choose OpenAI Responses, Anthropic Messages, or OpenAI-compatible chat. The compatible option includes presets for Google Gemini, OpenRouter, and Ollama, plus a custom endpoint.

Setup asks for the endpoint URL and a hidden API key, lists model IDs when the provider supports discovery, and lets you enter an exact model ID when discovery is unavailable. The optional connection check sends a short prompt and may use provider credits.

The active adapter, endpoint, and model are saved in `~/.knights/settings.json`. The API key is stored in the OS keychain and bound to that exact base URL; changing the URL requires entering the key again. Provider keys are never saved in project files. Start the harness with `knights`, or run `knights models` to refresh the configured provider's model list. `knights --model <model-id>` overrides the selected model for one run.

Machine-readable commands emit one JSON object on stdout:

```text
knights config add --id work --provider openai_compatible --base-url https://gateway.example/v1/chat/completions --model provider/model
knights config test --id work
knights config list
knights config models --id work
knights config remove --id work
```

The add command reads one API-key line from stdin. It does not accept a key argument.
For an unsaved setup, `knights config models --provider <adapter> --base-url <url>` and
`knights config test --provider <adapter> --base-url <url> --model <id>` also read the key
from stdin. These commands use it for the request without saving it.

The egui desktop setup is in `ui/`. Start it with `cargo run --manifest-path ui/Cargo.toml`;
it requires the `knights` command to be installed and available on `PATH`.

All three adapters stream responses, support function tools, and list models. The Anthropic adapter replays signed thinking blocks unchanged with tool results. The compatible chat adapter preserves provider-specific tool-call fields, including Gemini thought signatures, in the conversation sent back to the provider.
