# Knights Provider Setup

This native egui app configures a provider using the `knights config` command. It has no
HTTP client and does not write settings itself. Model listing and connection tests pass the
unsaved key to the command over stdin; saving uses `knights config add`, which stores the key
in the OS keychain.

Install the Python package that provides the `knights` command, then start the app from the
repository root:

```bash
python -m pip install -e .
cargo run --manifest-path ui/Cargo.toml
```

The app runs each command on a worker thread, displays progress and errors, and stops waiting
after 90 seconds. Run its unit tests with:

```bash
cargo test --manifest-path ui/Cargo.toml
```
