# pyoko-py

[![PyPI](https://img.shields.io/pypi/v/pyoko-py.svg)](https://pypi.org/project/pyoko-py/)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://github.com/tsubaki39/pyoko/blob/main/LICENSE-MIT)

Python bindings for [pyoko](https://github.com/tsubaki39/pyoko) — CPU-only PCM-driven lip-sync and character performance for Mandarin, Japanese, and English.

## Usage

Requires CPython 3.11+. Wheels target Ubuntu 24.04 (x86-64), Windows x86-64, and macOS ARM64.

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

See the [pyoko repository](https://github.com/tsubaki39/pyoko#readme) for model details and other bindings.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tsubaki39/pyoko/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tsubaki39/pyoko/blob/main/LICENSE-MIT) at your option.
