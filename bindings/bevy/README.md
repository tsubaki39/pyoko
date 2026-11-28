# bevy_pyoko

[![Crates.io](https://img.shields.io/crates/v/bevy_pyoko.svg)](https://crates.io/crates/bevy_pyoko)
[![Docs.rs](https://docs.rs/bevy_pyoko/badge.svg)](https://docs.rs/bevy_pyoko)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)

Bevy plugin for [pyoko](https://github.com/tsubaki39/pyoko) — CPU-only PCM-driven lip-sync and character performance for Mandarin, Japanese, and English.

## Usage

```sh
cargo add bevy_pyoko
```

```rust
use bevy_pyoko::prelude::*;

let (audio, frames) = connect(Engine::new(48_000)?, 64);
app.insert_resource(frames).add_plugins(PyokoPlugin);
```

Move `audio` into your PCM callback and bind it as mutable to push mono `f32` samples with `audio.push(&pcm)`. Read `Res<PerformanceFrames>` in `Update`. For a `PreUpdate` reader, schedule it with `.after(ReceivePerformance)`.

The full engine API is available through `bevy_pyoko::pyoko`. See the [pyoko repository](https://github.com/tsubaki39/pyoko) for engine configuration, retargeting profiles (`Live2D` / `VRM`), and custom weights.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.
