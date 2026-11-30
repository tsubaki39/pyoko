# pyoko-py

[![PyPI](https://img.shields.io/pypi/v/pyoko-py.svg)](https://pypi.org/project/pyoko-py/)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://github.com/tsubaki39/pyoko/blob/main/LICENSE-MIT)

Python bindings for [pyoko](https://github.com/tsubaki39/pyoko) — CPU-only PCM-driven lip-sync and character performance for Mandarin, Japanese, and English.

## Usage

Requires CPython 3.11+. Wheels target Linux x86-64 (glibc 2.28+), Windows x86-64, and macOS ARM64.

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

See the [pyoko repository](https://github.com/tsubaki39/pyoko#readme) for model details and other bindings.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/tsubaki39/pyoko/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/tsubaki39/pyoko/blob/main/LICENSE-MIT) at your option.
