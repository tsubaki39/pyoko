---
license: mit
language: [zh, ja, en]
datasets:
  - google/fleurs
  - changelinglab/thchs30-segment
  - AISHELL/AISHELL-3
  - ATH-MaaS/CSEMOTIONS
  - masuidrive/cv-corpus-17.0-zh-CN-client_id-grouped
  - japanese-asr/ja_asr.common_voice_8_0
  - masuidrive/cv-corpus-17.0-ja-client_id-grouped
  - kizuna-intelligence/AItuber-Persona-Voices-JA
  - openslr/librispeech_asr
  - masuidrive/cv-corpus-1.0-en-client_id-grouped
  - saeedzou/vctk-16khz
  - laion/character-voices
  - bilguun/musan-noise
tags: [rust, viseme, audio, vrm, live2d]
---

# Pyoko Acoustic Frontend (PYKO v1)

`acoustic.pyk` is a ~1.17 MiB causal dilated SwiGLU-TCN for real-time lip-sync in Mandarin, Japanese, and English. It runs on CPU via the Pyoko Rust and WebAssembly runtimes with 30 ms lookahead and no ML framework dependencies.

| Property     | Value                                                            |
| ------------ | ---------------------------------------------------------------- |
| Architecture | 5-block causal SwiGLU-TCN (192 channels, 630 ms receptive field) |
| Outputs      | 5 vowels (A, I, U, E, O), closure, voice, accent, breath         |
| Format       | PYKO v1, group-32 int8 quantized (1.17 MiB)                      |
| License      | MIT OR Apache-2.0                                                |

## Usage

Bundled automatically in default Rust and WASM builds, or loaded from bytes at runtime:

```rust
let lip_sync = pyoko::LipSync::with_weights(48_000, include_bytes!("acoustic.pyk"))?;
// Or with animation and persona controls:
let character = pyoko::Character::with_weights(
    48_000,
    include_bytes!("acoustic.pyk"),
    pyoko::Persona::Balanced,
)?;
```

Also supported via the offline CLI (`--weights`), C ABI (`pyoko_lip_sync_create_with_weights` / `pyoko_character_create_with_weights`), and Web SDK (`{ weights }`).

## Evaluation

Evaluated on speaker/persona-disjoint validation splits and zero-training `google/fleurs` holdouts against weak CTC-teacher and phone-span targets (`Dsp` is the zero-weight baseline):

| Benchmark Track                                         | Vowel Acc (Micro / Dsp) | Macro F1   | Voice Acc        |
| ------------------------------------------------------- | ----------------------- | ---------- | ---------------- |
| Mandarin (thchs30, aishell3_zh, csemotions_zh, cv17_zh) | 80.2–91.9% / 46.4–54.1% | 78.2–91.1% | 95.0–96.9%       |
| Japanese (cv17_ja, aituber_ja)                          | 86.3–89.5% / 40.2–51.7% | 84.9–88.7% | 97.6–97.9%       |
| English (librispeech, cv1, vctk, character)             | 69.8–82.8% / 43.5–48.8% | 68.1–81.8% | 95.2–96.4%       |
| FLEURS Zero-Shot (zh, ja, en)                           | 67.2–80.9% / 45.1–54.8% | 64.8–79.4% | 78.2–96.4%       |
| Noise Negatives (musan_noise_neg)                       | —                       | —          | 95.7% (4.3% FVR) |

Full per-corpus results, confusion matrices, and pinned dataset revisions are in [metrics.json](metrics.json).

## Training Data

Trained with CTC forced alignment, teacher distillation, and `musan-noise` mixing, using `pyoko-c` for Rust feature parity:

- Mandarin: [thchs30-segment](https://huggingface.co/datasets/changelinglab/thchs30-segment), [AISHELL-3](https://huggingface.co/datasets/AISHELL/AISHELL-3), [CSEMOTIONS](https://huggingface.co/datasets/ATH-MaaS/CSEMOTIONS) (Apache-2.0), [CV 17.0 zh-CN](https://huggingface.co/datasets/masuidrive/cv-corpus-17.0-zh-CN-client_id-grouped) (CC0-1.0), aligned with [wav2vec2-lv-60-espeak-cv-ft](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft) and [g2pW](https://huggingface.co/YC-Chen/g2pW)
- Japanese: [CV 8.0 JA](https://huggingface.co/datasets/japanese-asr/ja_asr.common_voice_8_0), [CV 17.0 JA](https://huggingface.co/datasets/masuidrive/cv-corpus-17.0-ja-client_id-grouped) (CC0-1.0), [AItuber-Persona-Voices-JA](https://huggingface.co/datasets/kizuna-intelligence/AItuber-Persona-Voices-JA) (CC-BY-4.0), aligned with [japanese-hubert-base-phoneme-ctc-v2](https://huggingface.co/prj-beatrice/japanese-hubert-base-phoneme-ctc-v2) and `pyopenjtalk-plus`
- English: [LibriSpeech](https://huggingface.co/datasets/openslr/librispeech_asr), [VCTK](https://huggingface.co/datasets/saeedzou/vctk-16khz), [LAION Character Voices](https://huggingface.co/datasets/laion/character-voices) (CC-BY-4.0), [CV 1.0 EN](https://huggingface.co/datasets/masuidrive/cv-corpus-1.0-en-client_id-grouped) (CC0-1.0), aligned with [hubert-base-phoneme-en](https://huggingface.co/Peacockery/hubert-base-phoneme-en) and [cmudict-espeak-ipa](https://huggingface.co/datasets/acojaco/cmudict-espeak-ipa) (BSD-2-Clause)
- Noise & Holdouts: [musan-noise](https://huggingface.co/datasets/bilguun/musan-noise) (Public Domain / CC-BY-3.0), [Google FLEURS](https://huggingface.co/datasets/google/fleurs) (CC-BY-4.0)

## Limitations & License

`acoustic.pyk` is designed for single-speaker mono speech, not multi-speaker mixes or transcription. The weights are licensed under MIT OR Apache-2.0; upstream datasets and alignment teachers retain their respective licenses.
