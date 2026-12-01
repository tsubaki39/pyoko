# pyoko-web

[![npm](https://img.shields.io/npm/v/pyoko-web.svg)](https://www.npmjs.com/package/pyoko-web)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)

WebAssembly AudioWorklet and CPU-only PCM-driven lip-sync and character performance engine for Mandarin, Japanese, and English.

## Installation

```sh
npm install pyoko-web
```

## Quick Start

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

See the [pyoko repository](https://github.com/tsubaki39/pyoko) for Live2D / VRM profile details, custom weights, and Rust/Bevy/C bindings.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.
