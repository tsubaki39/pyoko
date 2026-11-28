# pyoko

[![npm](https://img.shields.io/npm/v/pyoko.svg)](https://www.npmjs.com/package/pyoko)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)

WebAssembly AudioWorklet and CPU-only PCM-driven lip-sync and character performance engine for Mandarin, Japanese, and English.

## Installation

```sh
npm install pyoko
```

## Quick Start

```js
import { createPyoko } from "pyoko";

const pyoko = await createPyoko(audioCtx, { profile: "live2d" });
pyoko.connect(source, audioCtx.destination);

function render() {
  pyoko.applyProfile((id, value) => setParam(id, value));
  requestAnimationFrame(render);
}
requestAnimationFrame(render);
```

Uses `SharedArrayBuffer` when cross-origin isolated (`COOP`/`COEP`) and falls back to `MessagePort` automatically. Batch `AudioBuffer` analysis is also available via `createOfflineAnalyzer`.

See the [pyoko repository](https://github.com/tsubaki39/pyoko) for Live2D / VRM profile details, custom weights, and Rust/Bevy/C bindings.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.
