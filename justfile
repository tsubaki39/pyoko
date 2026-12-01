[windows]
set shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-Command"]

wasm_manifest := "bindings/wasm/Cargo.toml"
wasm_out := "bindings/wasm/target/wasm32-unknown-unknown/release/pyoko.wasm"
web_wasm := "bindings/web/pyoko.wasm"

[private]
default:
    @just --list --unsorted

# ─── Setup ───────────────────────────────────────────────────

[group('setup')]
setup *args="--extra cpu": && (sync args)
    rustup target add wasm32-unknown-unknown
    cargo binstall -y cbindgen dprint deno

# ─── Verify ──────────────────────────────────────────────────

[group('verify')]
fmt:
    cargo fmt --all
    cargo fmt --manifest-path {{ wasm_manifest }} --all
    dprint fmt
    uv run --directory training --no-sync ruff format .

[group('verify')]
fmt-check:
    cargo fmt --all -- --check
    cargo fmt --manifest-path {{ wasm_manifest }} --all -- --check
    dprint check
    uv run --directory training --no-sync ruff format --check .

[group('verify')]
lint:
    cargo clippy --workspace --all-targets --all-features -- -D warnings
    cargo clippy --manifest-path {{ wasm_manifest }} --target wasm32-unknown-unknown --all-targets -- -D warnings
    cbindgen --config bindings/c/cbindgen.toml --crate pyoko-c --output bindings/c/pyoko.h --verify
    cargo doc --workspace --no-deps --all-features
    uv run --directory training --no-sync ruff check .
    deno check --config bindings/web/deno.json bindings/web

[group('verify')]
check: fmt-check lint test

# ─── Test ────────────────────────────────────────────────────

[group('test')]
test: test-rust test-web test-py

[group('test')]
test-rust:
    cargo test --workspace --all-features
    cargo test --manifest-path {{ wasm_manifest }}

[group('test')]
test-web: build-wasm
    deno test --config bindings/web/deno.json --allow-read=bindings,assets,tests bindings/web/profile.test.mjs

[group('test')]
test-py:
    uv run --project training --no-sync python -m unittest discover -s training/tests -t training

[group('test')]
bench:
    cargo run --release --example benchmark

# ─── Build ───────────────────────────────────────────────────

[group('build')]
build-cli:
    cargo build --release --features offline --bin pyoko

[group('build')]
build-c:
    cargo build -p pyoko-c --release

[group('build')]
build-c-training:
    cargo build -p pyoko-c --release --features training --target-dir target/training

[group('build')]
build-wasm:
    cargo build --manifest-path {{ wasm_manifest }} --target wasm32-unknown-unknown --release
    cp {{ wasm_out }} {{ web_wasm }}

[group('build')]
build-wasm-slim:
    cargo build --manifest-path {{ wasm_manifest }} --target wasm32-unknown-unknown --release --no-default-features
    cp {{ wasm_out }} {{ web_wasm }}

[group('build')]
cbindgen:
    cbindgen --config bindings/c/cbindgen.toml --crate pyoko-c --output bindings/c/pyoko.h

# ─── Train & CLI ─────────────────────────────────────────────

[group('train')]
cli *args="":
    cargo run --release --features offline --bin pyoko -- {{ args }}

[group('train')]
sync *args="--extra cpu":
    uv sync --project training --locked {{ args }}

[group('train')]
fetch *args="":
    uv run --project training --no-sync training/hub.py fetch {{ args }}

[group('train')]
align *args="":
    uv run --project training --no-sync training/align.py {{ args }}

[group('train')]
train *args="":
    uv run --project training --no-sync training/train.py {{ args }}

[group('train')]
publish *args="":
    uv run --project training --no-sync training/hub.py publish {{ args }}
