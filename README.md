# pyoko

[![CI](https://github.com/tsubaki39/pyoko/actions/workflows/ci.yml/badge.svg)](https://github.com/tsubaki39/pyoko/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/pyoko.svg)](https://crates.io/crates/pyoko)
[![Docs.rs](https://docs.rs/pyoko/badge.svg)](https://docs.rs/pyoko)
[![npm](https://img.shields.io/npm/v/pyoko-web.svg)](https://www.npmjs.com/package/pyoko-web)
[![Hugging Face](https://img.shields.io/badge/huggingface-pyoko--acoustic-orange.svg)](https://huggingface.co/tsubaki39/pyoko-acoustic)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)

Pure-Rust, CPU-only PCM-driven lip-sync and character performance engine for Mandarin, Japanese, and English.

Pyoko converts mono audio into real-time facial parameters, head motion, and discrete mouth, blink, and dialogue states with no ML runtime dependencies. It ships with a bundled ~1.17 MiB neural model (`Micro`) and a zero-weight `Dsp` baseline, plus built-in Live2D and VRM retargeting.

```mermaid
flowchart LR
  PCM["Mono PCM"] --> Analyzer["Feature Extractor"]
  Analyzer --> Frontend["Micro / Dsp"]
  Frontend --> Perf["Performance Rig"]
  Perf --> Out["Live2D / VRM / Frames"]
```

## Quick Start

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

`push` accepts mono f32 PCM at 8–192 kHz in any chunk size without allocating, and `flush` drains the remaining 30 ms lookahead frames at stream end. Keep feeding silent PCM when idle so blinking and breathing keep moving.

Use `Engine::with_frontend` to switch to `Dsp` or load external weights via `Micro::from_bytes`. Retarget frames with `Profile::live2d()` or `Profile::vrm()`.

## Bindings

### Web / WASM

```sh
npm install pyoko-web
```

```js
import { createPyoko } from "pyoko-web";

const pyoko = await createPyoko(audioCtx, { profile: "live2d" });
pyoko.connect(source, audioCtx.destination);

function render() {
  pyoko.applyProfile((id, value) => setParam(id, value));
  requestAnimationFrame(render);
}
requestAnimationFrame(render);
```

Uses `SharedArrayBuffer` when cross-origin isolated and falls back to `MessagePort` automatically. Batch `AudioBuffer` analysis is also available via `createOfflineAnalyzer`.

### Bevy

For Bevy 0.20 via `bevy_pyoko`:

```sh
cargo add bevy_pyoko
```

```rust
use bevy_pyoko::prelude::*;

let (audio, frames) = connect(Engine::new(48_000)?, 64);
app.insert_resource(frames).add_plugins(PyokoPlugin);
```

Move `audio` into your PCM callback and bind it as mutable to push mono `f32` samples with `audio.push(&pcm)`. Read `Res<PerformanceFrames>` in `Update`. For a `PreUpdate` reader, schedule it with `.after(ReceivePerformance)`.

### C / C++

Build `pyoko-c` from source (`cargo build -p pyoko-c --release`) and include [bindings/c/pyoko.h](bindings/c/pyoko.h).

## Offline CLI

```sh
cargo install pyoko --features offline
pyoko compile voice.wav take.vrma
```

Exports WAV audio to Live2D `.motion3.json`, `.vrma`, or JSON IR. See `pyoko compile --help` for options like `--alignment`, `--profile`, and `--tracks`.

When passing `--alignment`, supply timed viseme cues or dialogue events as JSON:

```json
{
  "transcript": "あ",
  "cues": [{ "start": 0.12, "end": 0.45, "text": "あ", "viseme": "a" }],
  "events": [{ "at": 0.0, "event": "speak" }, { "at": 0.48, "event": "interrupt" }]
}
```

## Development & Training

Building WASM from source, regenerating `pyoko.h`, running full checks, or training models uses [just](https://github.com/casey/just), [cargo-binstall](https://github.com/cargo-bins/cargo-binstall), and [uv](https://github.com/astral-sh/uv):

```sh
cargo install just cargo-binstall
just setup
```

Common workspace tasks (run `just --list` for all):

```sh
just build-wasm   # build bindings/web/pyoko.wasm (or build-wasm-slim)
just build-c      # build pyoko-c shared/static libraries
just cbindgen     # regenerate bindings/c/pyoko.h
just fetch        # download training datasets and alignment teachers
just align        # generate --alignment JSON from a transcript
just train        # train acoustic.pyk -> training/runs/acoustic/
just check        # run formatters, linters, and all tests
just bench        # run CPU latency benchmark
```

Training recipes live in [training/recipes/](training/recipes/). See [assets/README.md](assets/README.md) and [assets/metrics.json](assets/metrics.json) for model details and evaluation metrics.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.
