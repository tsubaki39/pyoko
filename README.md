# pyoko

[![CI](https://github.com/tsubaki39/pyoko/actions/workflows/ci.yml/badge.svg)](https://github.com/tsubaki39/pyoko/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/pyoko.svg)](https://crates.io/crates/pyoko)
[![Docs.rs](https://docs.rs/pyoko/badge.svg)](https://docs.rs/pyoko)
[![npm](https://img.shields.io/npm/v/pyoko-web.svg)](https://www.npmjs.com/package/pyoko-web)
[![PyPI](https://img.shields.io/pypi/v/pyoko-py.svg)](https://pypi.org/project/pyoko-py/)
[![Hugging Face](https://img.shields.io/badge/huggingface-pyoko--acoustic-orange.svg)](https://huggingface.co/tsubaki39/pyoko-acoustic)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)

Pure-Rust, CPU-only PCM-driven lip-sync and character performance engine for Mandarin, Japanese, and English.

Pyoko converts mono audio into real-time facial parameters, head motion, and discrete mouth, blink, and dialogue states with no ML runtime dependencies. It ships with a bundled ~1.17 MiB neural model (`Micro`) and a weight-free `Dsp` baseline, plus built-in Live2D and VRM retargeting.

## Rust Quick Start

Requires Rust 1.95+.

```sh
cargo add pyoko
```

The default `bundled-weights` feature embeds the acoustic model. Enable `profiles` for JSON rig profiles or `offline` for file export.

```rust
use pyoko::{
    Engine, PartialTick,
    profile::{Profile, TrackMask},
};

let mut engine = Engine::new(48_000)?;
let profile = Profile::live2d();
let mut values = vec![0.0; profile.mappings().len()];
let mut apply = |frame| {
    profile.apply(frame, TrackMask::ALL, &mut values);
    // Send the values to your rig in profile.mappings() order.
};

engine.push(&pcm, &mut apply)?;
engine.finish(PartialTick::Pad, apply);
```

`push` accepts mono `f32` PCM at 8–192 kHz. Call `finish` to emit the remaining frames. For VRM, use `Profile::vrm0()` or `Profile::vrm1()`.

## Offline CLI

Download `pyoko-cli` from [GitHub Releases](https://github.com/tsubaki39/pyoko/releases) or install it with Cargo:

```sh
cargo install pyoko --features offline
```

Compile WAV audio to Live2D `.motion3.json`, `.vrma`, or JSON IR:

```sh
pyoko compile voice.wav take.vrma
```

Run `pyoko compile --help` for options, including `--alignment` for timed cues. To generate cues from a transcript, see [Development & Training](#development--training).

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
  profile.apply(lipSync.read(frame), (id, value) => {
    // Apply value to the parameter named id on your model.
  });
  requestAnimationFrame(render);
}
requestAnimationFrame(render);
```

Use `analyzeAudio` for batch analysis.

### Python

Requires CPython 3.11+.

```sh
pip install pyoko-py
```

```python
import pyoko

engine = pyoko.Engine(48_000)
profile = pyoko.Profile.live2d()
for frame in engine.push(pcm) + engine.finish():
    values = profile.map(frame)
    # Apply the values to your rig.
```

Pass a list of samples, an `array('f')`, or a one-dimensional NumPy `float32` array to `push`.

### Bevy

For Bevy 0.20 via `bevy_pyoko`:

```sh
cargo add bevy_pyoko
```

```rust
use bevy_pyoko::prelude::*;

let (mut audio, frames) = connect(Engine::new(48_000)?);
app.insert_resource(frames).add_plugins(PyokoPlugin);
```

Feed PCM with `audio.push(&pcm)?` and read `Res<PerformanceFrames>` in `Update`.

### C / C++

Download `pyoko-c` from [GitHub Releases](https://github.com/tsubaki39/pyoko/releases) and include `pyoko.h` from `include/`.

- On Linux and macOS, link the shared library with `-Llib -lpyoko_c` and add `lib/` to the runtime search path.
- On Windows, link `lib/pyoko_c.dll.lib` and place `bin/pyoko_c.dll` beside your executable.
- For static linking, use `libpyoko_c.a` on Linux or macOS and `pyoko_c.lib` on Windows. Append the flags from `native-static-libs.txt` and use `/MD` with MSVC.

To build from source, run `cargo build -p pyoko-c --release` and use [pyoko.h](bindings/c/pyoko.h).

## Development & Training

Workspace tasks require [rustup](https://www.rust-lang.org/tools/install), [just](https://github.com/casey/just), [cargo-binstall](https://github.com/cargo-bins/cargo-binstall), and [uv](https://github.com/astral-sh/uv). Choose one setup command.

```sh
just setup                 # CPU / macOS MPS
just setup --extra cuda    # NVIDIA CUDA 13.2 (Linux/Windows)
just setup --extra xpu     # Intel GPU (Linux/Windows)
```

Use `just sync` with the same flags to switch backends, or `just --list` to see all tasks.

```sh
just build-wasm   # build bindings/web/pyoko.wasm (or build-wasm-slim)
just fetch        # download training datasets and alignment teachers
just align        # generate --alignment JSON from a transcript
just train        # train acoustic.pyk -> training/runs/acoustic/
```

Training recipes live in [training/recipes/](training/recipes/). See [assets/README.md](assets/README.md) and [assets/metrics.json](assets/metrics.json) for model details and evaluation metrics.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.
