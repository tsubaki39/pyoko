"""Audio loading, C ABI parity frontend, and training target label generation."""

import ctypes
import io
import math
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import maximum_filter1d, uniform_filter1d

RATE = 16_000
BANDS = 32
CEPSTRAL = 16
DELTA_CEPSTRAL = CEPSTRAL
SCALARS = 6
SCALAR_START = BANDS + CEPSTRAL + DELTA_CEPSTRAL
FEATURES = SCALAR_START + SCALARS
VOWELS = "aiueo"


def default_library_path() -> Path:
    if os.name == "nt":
        name = "pyoko_c.dll"
    elif sys.platform == "darwin":
        name = "libpyoko_c.dylib"
    else:
        name = "libpyoko_c.so"
    return Path("target/training/release") / name


class _PyokoConfig(ctypes.Structure):
    _fields_ = [
        ("sample_rate", ctypes.c_uint32),
        ("frontend", ctypes.c_uint32),
        ("weights", ctypes.c_void_p),
        ("weights_len", ctypes.c_size_t),
        ("input_gain", ctypes.c_float),
        ("has_input_gain", ctypes.c_bool),
    ]


class RustFrontend:
    """Calls pyoko-c directly via ctypes as the single source of truth for DSP and PYKO checks."""

    def __init__(self, library_path: str | Path):
        resolved = Path(library_path).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"missing {resolved}; run the build-c-training recipe first")
        self.lib = ctypes.CDLL(str(resolved))
        self.lib.pyoko_abi_version.argtypes = []
        self.lib.pyoko_abi_version.restype = ctypes.c_uint32
        if self.lib.pyoko_abi_version() != 7:
            raise RuntimeError(f"{resolved} must use Pyoko C ABI 7")
        try:
            extract_features = self.lib.pyoko_extract_features
        except AttributeError as exc:
            raise RuntimeError(
                f"{resolved} must be built with the pyoko-c training feature"
            ) from exc
        extract_features.argtypes = [
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        extract_features.restype = ctypes.c_ssize_t
        self.lib.pyoko_dsp_vowels.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8),
        ]
        self.lib.pyoko_dsp_vowels.restype = ctypes.c_uint32
        self.lib.pyoko_create.argtypes = [
            ctypes.POINTER(_PyokoConfig),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        self.lib.pyoko_create.restype = ctypes.c_void_p
        self.lib.pyoko_destroy.argtypes = [ctypes.c_void_p]
        self.lib.pyoko_destroy.restype = None

    def extract_features(self, audio: np.ndarray, sample_rate: int = RATE) -> np.ndarray:
        pcm = np.ascontiguousarray(audio, dtype=np.float32)
        rows = len(pcm) // (sample_rate // 100)
        if rows == 0:
            return np.empty((0, FEATURES), dtype=np.float32)
        out = np.empty((rows, FEATURES), dtype=np.float32)
        written = self.lib.pyoko_extract_features(
            sample_rate,
            pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(pcm),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            rows,
        )
        if written < 0:
            raise RuntimeError("pyoko_extract_features failed")
        return out[:written]

    def dsp_vowels(self, raw_x: np.ndarray) -> np.ndarray:
        if len(raw_x) == 0:
            return np.empty((0,), dtype=np.uint8)
        arr = np.ascontiguousarray(raw_x, dtype=np.float32)
        out = np.empty((len(arr),), dtype=np.uint8)
        rc = self.lib.pyoko_dsp_vowels(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(arr),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        if rc != 0:
            raise RuntimeError("pyoko_dsp_vowels failed")
        return out

    def verify_weights(self, payload: bytes) -> None:
        buf = (ctypes.c_uint8 * len(payload)).from_buffer_copy(payload)
        status = ctypes.c_uint32()
        config = _PyokoConfig(
            sample_rate=RATE, weights=ctypes.addressof(buf), weights_len=len(payload)
        )
        handle = self.lib.pyoko_create(ctypes.byref(config), ctypes.byref(status))
        if not handle:
            raise RuntimeError(f"pyoko_create rejected trained PYKO payload ({status.value})")
        self.lib.pyoko_destroy(handle)


def read_audio(raw: dict | str | Path) -> np.ndarray:
    """Decode audio bytes or a media path to mono 16 kHz float32 PCM."""
    src = io.BytesIO(raw["bytes"]) if isinstance(raw, dict) else raw
    audio, rate = sf.read(src, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != RATE:
        divisor = math.gcd(rate, RATE)
        audio = _resample(audio, RATE // divisor, rate // divisor)
    return audio


def _resample(audio: np.ndarray, up: int, down: int) -> np.ndarray:
    from scipy.signal import resample_poly

    return resample_poly(audio, up, down)


def labels(features: np.ndarray, aligned, label_features: np.ndarray | None = None):
    """Build frame-level vowel targets, soft teacher probabilities, and control signals."""
    if isinstance(aligned, tuple) and len(aligned) == 2:
        spans, posteriors = aligned
    else:
        spans, posteriors = aligned, None

    src = features if label_features is None else label_features
    level, crossings, periodic, delta, high, drop = src[:, SCALAR_START:].T
    activity = np.clip((level - 0.14) * 2.4, 0, 1)
    local = uniform_filter1d(level, size=31, mode="nearest")
    closure = np.zeros(len(features), dtype=np.float32)
    closure_mask = np.where((activity > 0.15) | (drop > 0.20), 1.0, 0.25).astype(np.float32)
    accent = np.clip((level - local) * 4 + np.maximum(delta, 0) * 2 + periodic * 0.20, 0, 1)
    noise = (crossings + high * 3) * (1 - periodic)
    breath = np.clip((noise - 0.05) * 3, 0, 1) * np.clip(1.5 - activity * 1.75, 0, 1)
    target = np.full(len(features), -1, dtype=np.int64)
    confidence = np.zeros(len(features), dtype=np.float32)
    soft = np.full((len(features), 5), 0.20, dtype=np.float32)
    in_speech = np.zeros(len(features), dtype=bool)
    # A trailing Hann spectrum centers 12.5 ms behind the tick endpoint.
    seconds = (np.arange(len(features)) + 1) * 0.01 - 0.0125

    for start, end, shape in spans:
        duration = end - start
        if duration < 0.025:
            continue
        in_speech |= (seconds >= start - 0.015) & (seconds <= end + 0.015)
        center = (start + end) / 2
        distance = np.abs(seconds - center) / duration
        if shape == "closed":
            closed_hit = distance < 0.50
            closure[closed_hit] = 1.0
            closure_mask[closed_hit] = 1.0
        else:
            valid = (distance < 0.38) & (activity > 0.22) & (periodic > 0.36)
            score = (1.0 - np.minimum(1.0, distance * 2)) * np.maximum(periodic, 0.36)
            take = valid & (score > confidence)
            v_idx = VOWELS.index(shape)
            target[take] = v_idx
            confidence[take] = score[take]
            soft[take] = 0.02
            soft[take, v_idx] = 0.92

    if posteriors is not None and len(posteriors[0]) >= 2:
        ctc_times, ctc_probs, ctc_mass = posteriors
        interp_mass = np.interp(seconds, ctc_times, ctc_mass, left=0.0, right=0.0)
        interp_probs = np.stack(
            [np.interp(seconds, ctc_times, ctc_probs[:, c], left=0.2, right=0.2) for c in range(5)],
            axis=1,
        ).astype(np.float32)
        interp_probs /= np.maximum(interp_probs.sum(axis=1, keepdims=True), 1e-6)
        has_vowel = target >= 0
        blend = np.clip((interp_mass - 0.12) * 0.65, 0.0, 0.45)[:, None].astype(np.float32)
        soft = np.where(has_vowel[:, None], (1.0 - blend) * soft + blend * interp_probs, soft)

    near_speech = maximum_filter1d(in_speech.astype(np.float32), size=7) > 0.5
    voice = np.where(
        (near_speech & (level > 0.15)) | ((activity > 0.28) & (periodic > 0.42)),
        1.0,
        0.0,
    ).astype(np.float32)
    control = np.stack((closure, voice, accent, breath), axis=1).astype(np.float32)
    return features.astype(np.float32, copy=False), target, soft, confidence, control, closure_mask


def noise_negative_labels(features: np.ndarray):
    """Build non-speech negative targets (voice=0, closure=0, vowel=-1) for pure noise clips."""
    n = len(features)
    target = np.full(n, -1, dtype=np.int64)
    soft = np.full((n, 5), 0.20, dtype=np.float32)
    confidence = np.zeros(n, dtype=np.float32)
    control = np.zeros((n, 4), dtype=np.float32)
    closure_mask = np.ones(n, dtype=np.float32)
    return features.astype(np.float32, copy=False), target, soft, confidence, control, closure_mask
