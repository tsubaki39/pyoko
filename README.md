# pyoko

[![CI](https://github.com/tsubaki39/pyoko/actions/workflows/ci.yml/badge.svg)](https://github.com/tsubaki39/pyoko/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/pyoko.svg)](https://crates.io/crates/pyoko)
[![Docs.rs](https://docs.rs/pyoko/badge.svg)](https://docs.rs/pyoko)
[![npm](https://img.shields.io/npm/v/pyoko-web.svg)](https://www.npmjs.com/package/pyoko-web)
[![PyPI](https://img.shields.io/pypi/v/pyoko-py.svg)](https://pypi.org/project/pyoko-py/)
[![Hugging Face](https://img.shields.io/badge/huggingface-pyoko--acoustic-orange.svg)](https://huggingface.co/tsubaki39/pyoko-acoustic)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)

Pure-Rust, CPU-only PCM-driven lip-sync and character performance engine for Mandarin, Japanese, and English.

Pyoko runs in real time from mono speech audio using a bundled ~1.17 MiB neural model or a weight-free DSP baseline — with no ML runtime dependencies.

## Architecture

- **Lip sync** (`LipSync`): estimates real-time mouth and vowel shapes from speech audio.
- **Character animation** (`Character` / `Animator`): adds blinking, expressions, dialogue states, and head motion, driven from audio or external lip-sync frames.
- **Rig retargeting** (`Profile`): maps outputs to Live2D, VRM 0.x, VRM 1.0, or custom JSON rigs.

## Rust Quick Start

Requires Rust 1.95+.

```sh
cargo add pyoko
```

The default `bundled-weights` feature embeds the acoustic model; `LipSync::dsp` provides a weight-free fallback. Enable `profiles` to load custom JSON profiles, or `offline` for file export.

```rust
use pyoko::{
    LipSync, PartialTick,
    profile::{Profile, Track, TrackMask},
};

let mut lip_sync = LipSync::new(48_000)?;
let profile = Profile::live2d();
let mut values = vec![0.0; profile.mappings().len()];
let mut apply = |frame| {
    profile.apply_lip_sync(frame, TrackMask::ALL, &mut values);
    for (mapping, &value) in profile.mappings().iter().zip(&values) {
        if mapping.track == Track::Mouth {
            // Apply value to rig parameter mapping.id.
        }
    }
};

lip_sync.push(&pcm, &mut apply);
lip_sync.flush(PartialTick::Pad, apply);
```

Accepts mono audio at 8–192 kHz. Call `flush` at the end of an utterance to drain remaining frames, or `reset` to clear buffered state. Use `Character` (with `profile.apply`) for full facial and head animation, and `Profile::vrm0()` or `Profile::vrm1()` for VRM.

## Offline CLI

Download `pyoko-cli` from [GitHub Releases](https://github.com/tsubaki39/pyoko/releases) (contains the `pyoko` binary) or install it with Cargo:

```sh
cargo install pyoko --features offline
```

Compile WAV audio to Live2D `.motion3.json`, `.vrma`, or JSON IR:

```sh
pyoko compile voice.wav take.vrma
```

Run `pyoko compile --help` for options, including custom weights, profiles, and timed cues (`--alignment`). See [Development & Training](#development--training) to generate alignment files from transcripts.

## Bindings

### Web / WASM

```sh
npm install pyoko-web
```

```js
import { createLipSyncFrame, createLipSyncWorklet, Profile } from "pyoko-web";

const lipSync = await createLipSyncWorklet(audioCtx);
source.connect(audioCtx.destination);
lipSync.attach(source);
const profile = Profile.live2d();
const frame = createLipSyncFrame();

function render() {
  profile.apply(lipSync.read(frame), (id, value) => {
    // Apply value to the parameter named id on your model.
  });
  requestAnimationFrame(render);
}
requestAnimationFrame(render);
```

Use `createCharacterWorklet` for full facial and head animation, `analyzeLipSync` or `analyzeCharacter` for `AudioBuffer` analysis, or `pyoko-web/core` in custom workers and non-worklet streams.

### Python

Requires CPython 3.11+.

```sh
pip install pyoko-py
```

```python
import pyoko

lip_sync = pyoko.LipSync(48_000)
profile = pyoko.Profile.live2d()
for frame in lip_sync.push(pcm) + lip_sync.flush(partial_tick="pad"):
    values = profile.map(frame)
    # Apply the values to your rig.
```

Pass a list of samples, an `array('f')`, or a 1D NumPy `float32` array to `push`. Use `pyoko.Character` for full facial and head animation, or `pyoko.Animator` to drive expressions from existing lip-sync frames.

### Bevy

For Bevy 0.20 via `bevy_pyoko`:

```sh
cargo add bevy_pyoko
```

```rust
use bevy_pyoko::prelude::*;

let (mut audio, frames) = connect_lip_sync(LipSync::new(48_000)?);
app.insert_resource(frames).add_plugins(PyokoPlugin);
```

Feed PCM via `audio.push` / `audio.flush` and read `Res<LipSyncFrames>` in `Update`, or use `connect_character` with `Res<CharacterFrames>` for full facial and head animation.

### C / C++

Download `pyoko-c` from [GitHub Releases](https://github.com/tsubaki39/pyoko/releases) and include `pyoko.h` from `include/`:

```c
#include "pyoko.h"

PyokoStatus status;
PyokoLipSync *ls = pyoko_lip_sync_create(48000, PYOKO_MICRO, &status);
pyoko_lip_sync_push(ls, pcm, pcm_len, on_frame, user);
pyoko_lip_sync_flush(ls, PYOKO_PAD, on_frame, user);
pyoko_lip_sync_destroy(ls);
```

Also provides `PyokoCharacter`, `PyokoAnimator`, and `PyokoProfile`.

- On Linux and macOS, link the shared library with `-Llib -lpyoko_c` and add `lib/` to the runtime search path.
- On Windows, link `lib/pyoko_c.dll.lib` and place `bin/pyoko_c.dll` beside your executable.
- For static linking, use `libpyoko_c.a` on Linux or macOS and `pyoko_c.lib` on Windows. Append the flags from `native-static-libs.txt` and use `/MD` with MSVC.

To build from source, run `cargo build -p pyoko-c --release` and include [pyoko.h](bindings/c/pyoko.h).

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
