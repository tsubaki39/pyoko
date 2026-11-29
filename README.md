# pyoko

[![CI](https://github.com/tsubaki39/pyoko/actions/workflows/ci.yml/badge.svg)](https://github.com/tsubaki39/pyoko/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/pyoko.svg)](https://crates.io/crates/pyoko)
[![Docs.rs](https://docs.rs/pyoko/badge.svg)](https://docs.rs/pyoko)
[![npm](https://img.shields.io/npm/v/pyoko-web.svg)](https://www.npmjs.com/package/pyoko-web)
[![Hugging Face](https://img.shields.io/badge/huggingface-pyoko--acoustic-orange.svg)](https://huggingface.co/tsubaki39/pyoko-acoustic)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)

Pure-Rust, CPU-only PCM-driven lip-sync and character performance engine for Mandarin, Japanese, and English.

Pyoko converts mono audio into real-time facial parameters, head motion, and discrete mouth, blink, and dialogue states with no ML runtime dependencies. It ships with a bundled ~1.17 MiB neural model (`Micro`) and a zero-weight `Dsp` baseline, plus built-in Live2D and VRM retargeting.

## Rust Quick Start

Requires Rust 1.95+.

```sh
cargo add pyoko
```

The default `bundled-weights` feature embeds the acoustic model. Enable `profiles` for JSON rig profiles or `offline` for file export.

```rust
use pyoko::{Engine, Parameter};

let mut engine = Engine::new(48_000)?;
engine.push(&pcm, |frame| {
    let jaw = frame.get(Parameter::JawOpen);
});

// Sample slightly behind the audio clock for smooth rendering.
let pair = engine.frames();
let frame = pair.sample(pair.current.seconds() - 0.005);
```

`push` accepts mono `f32` PCM at 8–192 kHz in any chunk size without allocating, and `flush` drains the remaining 30 ms of lookahead frames at the end of a stream. Keep feeding silent PCM while idle so blinking and breathing continue.

Use `Engine::with_frontend` to switch to `Dsp` or load external weights via `Micro::from_bytes`. Retarget frames with `Profile::live2d()`, `Profile::vrm0()`, or `Profile::vrm1()`.

## Offline CLI

Download `pyoko-cli` from [GitHub Releases](https://github.com/tsubaki39/pyoko/releases) or install it with Cargo:

```sh
cargo install pyoko --features offline
```

Compile WAV audio to Live2D `.motion3.json`, `.vrma`, or JSON IR:

```sh
pyoko compile voice.wav take.vrma
```

Run `pyoko compile --help` for options such as `--alignment`, `--profile`, and `--tracks`.

When passing `--alignment`, supply timed viseme cues or dialogue events as JSON:

```json
{
  "transcript": "あ",
  "cues": [{ "start": 0.12, "end": 0.45, "text": "あ", "viseme": "a" }],
  "events": [
    { "at": 0.0, "event": "speak" },
    { "at": 0.48, "event": "interrupt" }
  ]
}
```

## Bindings

### Web / WASM

```sh
npm install pyoko-web
```

```js
import { createFrame, createLipSync, Profile } from "pyoko-web";

const lipSync = await createLipSync(audioCtx);
source.connect(audioCtx.destination);
lipSync.attach(source);
const profile = Profile.live2d();
const frame = createFrame();

function render() {
  profile.apply(lipSync.read(frame), setParam);
  requestAnimationFrame(render);
}
requestAnimationFrame(render);
```

Uses `SharedArrayBuffer` when cross-origin isolated, falling back to `MessagePort` automatically. Batch `AudioBuffer` analysis is also available via `analyzeAudio`.

### Bevy

For Bevy 0.20 via `bevy_pyoko`:

```sh
cargo add bevy_pyoko
```

```rust
use bevy_pyoko::prelude::*;

let (mut audio, frames) = connect(Engine::new(48_000)?, 64);
app.insert_resource(frames).add_plugins(PyokoPlugin);
```

Move `audio` into your PCM callback and feed mono `f32` samples with `audio.push(&pcm)`. Read `Res<PerformanceFrames>` in `Update`, or schedule a `PreUpdate` reader with `.after(ReceivePerformance)`.

### C / C++

Download `pyoko-c` from [GitHub Releases](https://github.com/tsubaki39/pyoko/releases) and include `pyoko.h` from `include/`.

- On Linux and macOS, link the shared library with `-Llib -lpyoko_c` and add `lib/` to the runtime search path.
- On Windows, link `lib/pyoko_c.dll.lib` and place `bin/pyoko_c.dll` beside your executable.
- For static linking, use `libpyoko_c.a` on Linux or macOS and `pyoko_c.lib` on Windows. Append the flags from `native-static-libs.txt` and use `/MD` with MSVC.

To build from source, run `cargo build -p pyoko-c --release` and use [pyoko.h](bindings/c/pyoko.h).

## Development & Training

Workspace tasks require [rustup](https://www.rust-lang.org/tools/install), [just](https://github.com/casey/just), [cargo-binstall](https://github.com/cargo-bins/cargo-binstall), and [uv](https://github.com/astral-sh/uv). Common tasks (run `just --list` for all):

```sh
just setup        # install wasm32 target, dev tools, and Python deps
just build-wasm   # build bindings/web/pyoko.wasm (or build-wasm-slim)
just fetch        # download training datasets and alignment teachers
just align        # generate --alignment JSON from a transcript
just train        # train acoustic.pyk -> training/runs/acoustic/
```

Training recipes live in [training/recipes/](training/recipes/). See [assets/README.md](assets/README.md) and [assets/metrics.json](assets/metrics.json) for model details and evaluation metrics.

The locked `uv` environment targets CPU/XPU rather than CUDA out of the box. To train on an NVIDIA GPU, update the PyTorch index in [training/pyproject.toml](training/pyproject.toml) and re-lock with `uv`.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.
