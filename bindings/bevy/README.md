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

let (mut audio, frames) = connect_lip_sync(LipSync::new(48_000)?);
app.insert_resource(frames).add_plugins(PyokoPlugin);
```

Feed PCM via `audio.push` / `audio.flush` and read `Res<LipSyncFrames>` in `Update`, or use `connect_character` with `Res<CharacterFrames>` for full facial and head animation.

The full engine API is available through `bevy_pyoko::pyoko`. See the [pyoko repository](https://github.com/tsubaki39/pyoko) for configuration, retargeting profiles (`Live2D` / `VRM`), and custom weights.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.
