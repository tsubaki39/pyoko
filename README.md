# pyoko

[![Crates.io](https://img.shields.io/crates/v/pyoko.svg)](https://crates.io/crates/pyoko)
[![Docs.rs](https://docs.rs/pyoko/badge.svg)](https://docs.rs/pyoko)
[![MSRV](https://img.shields.io/crates/msrv/pyoko.svg)](https://crates.io/crates/pyoko)
[![npm](https://img.shields.io/npm/v/pyoko-web.svg)](https://www.npmjs.com/package/pyoko-web)
[![TonePrism](https://img.shields.io/badge/huggingface-TonePrism-orange.svg)](https://huggingface.co/tsubaki39/TonePrism)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)

Real-time lip sync for Live2D and VRM from streaming TTS or microphone audio. Supports Mandarin, Japanese, and English with no transcript or speaker calibration, powered by [TonePrism](https://huggingface.co/tsubaki39/TonePrism) and [paperhako](https://github.com/tsubaki39/paperhako).

## Web

```sh
npm install pyoko-web
```

```js
import { createLipSync } from "pyoko-web";

const lipSync = await createLipSync(audioCtx);
source.connect(lipSync.node).connect(audioCtx.destination);

function animate() {
  const { vowels, open, form } = lipSync.latest;
  // VRM:    vowels -> [aa, ih, ou, ee, oh] (do not normalize)
  // Live2D: open -> ParamMouthOpenY, form -> ParamMouthForm
  requestAnimationFrame(animate);
}
requestAnimationFrame(animate);
```

For microphones, route `lipSync.node` through a muted `GainNode` instead of directly to `destination`. For raw PCM outside `AudioWorklet` (Web Workers), use `loadModel()`.

## Rust

```sh
cargo add pyoko
```

```rust
let model = pyoko::Model::bundled();
let mut stream = model.stream(48_000)?;

for chunk in audio.chunks(128) {
    stream.push(chunk, |frame| { /* render frame */ });
}
stream.flush(|frame| { /* drain lookahead */ });
```

## C

Build with `cargo build --release -p pyoko-c` and include [c/pyoko.h](c/pyoko.h).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.
