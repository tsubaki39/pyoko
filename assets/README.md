---
license: mit
language: [zh, ja, en]
datasets:
  - google/fleurs
  - changelinglab/thchs30-segment
  - ATH-MaaS/CSEMOTIONS
  - masuidrive/cv-corpus-17.0-zh-CN-client_id-grouped
  - japanese-asr/ja_asr.common_voice_8_0
  - masuidrive/cv-corpus-17.0-ja-client_id-grouped
  - kizuna-intelligence/AItuber-Persona-Voices-JA
  - openslr/librispeech_asr
  - masuidrive/cv-corpus-1.0-en-client_id-grouped
  - saeedzou/vctk-16khz
  - laion/character-voices
tags: [rust, viseme, audio, vrm, live2d]
---

# Pyoko acoustic frontend (`PYKO`)

A 70-D spectral/cepstral+velocity causal dilated SwiGLU-TCN with final LayerNorm
(`PYKO` v1: `70 → 160`, 5 dilated causal SwiGLU residual blocks `[d = 1, 2, 4, 8, 16]`,
`kernel = 3`, `630 ms` receptive field, `9` logits, 3-tick / `30 ms` lookahead) for
the Pyoko Rust engine. Its little-endian `acoustic.pyk` (`PYKO` v1) file embeds ~783k
weights stored with symmetric group-32 `int8` quantization (`f16` scales, `838,034`
bytes / `818.4 KB`) with zero runtime ML framework, zero per-tick heap allocations,
and native WebAssembly (`pyoko.wasm`) support.

The shared `PcmAnalyzer` computes 32-band speech-gated EMA-CMVN Log-Mel shapes
(`60–7600 Hz`, 1024-pt zero-padded FFT), 16 orthonormal DCT-II vocal-tract cepstral
coefficients (`c1..c16`), 16 causal cepstral velocity deltas (`0.5 * (c[t] - c[t-2])`),
and 6 dynamic scalars (`level`, `zcr`, `periodicity` up to `800 Hz`, `delta_level`,
`high_ratio`, `drop`). The 9 outputs emit 5 vowel logits (A/I/U/E/O) plus learned
`closure` (calibrated via Weighted BCE), `voice` (whisper/breathy speech aware),
`accent`, and `breath`.

The PyTorch recipe trains for 60 epochs with trailing-20-epoch Model EMA on
commercially licensed trilingual corpora with teacher soft distillation,
trilingual CTC span purification, calibrated Weighted BCE on `closure`,
zero-phase training-only telephony/HPF audio augmentation, and online VTLP
(`±5.5%` Mel warp) + vectorized SpecAugment + low-band mic rolloff / spectral
tilt / noise augmentation:

- **Mandarin**: [THCHS-30 Segment](https://huggingface.co/datasets/changelinglab/thchs30-segment)
  (`Apache-2.0`), expressive 7-emotion voice acting from
  [ATH-MaaS/CSEMOTIONS](https://huggingface.co/datasets/ATH-MaaS/CSEMOTIONS) (`Apache-2.0`,
  speaker-disjoint holdout), and 30 shards of multi-speaker Mandarin from
  [CV 17.0 zh-CN](https://huggingface.co/datasets/masuidrive/cv-corpus-17.0-zh-CN-client_id-grouped)
  (`CC0-1.0`, speaker-disjoint validation), aligned and distilled with
  [facebook/wav2vec2-lv-60-espeak-cv-ft](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft)
  (`Apache-2.0`) + `cn2an` + `pypinyin-g2pW`.
- **Japanese**: [Common Voice 8.0 JA](https://huggingface.co/datasets/japanese-asr/ja_asr.common_voice_8_0)
  (`CC0-1.0`), 24 shards of speaker-disjoint [Common Voice 17.0 JA](https://huggingface.co/datasets/masuidrive/cv-corpus-17.0-ja-client_id-grouped)
  (`CC0-1.0`), plus 15 shards of
  [AItuber-Persona-Voices-JA](https://huggingface.co/datasets/kizuna-intelligence/AItuber-Persona-Voices-JA)
  (`CC-BY-4.0`, persona-disjoint holdout) aligned and distilled with
  [japanese-hubert-base-phoneme-ctc-v2](https://huggingface.co/prj-beatrice/japanese-hubert-base-phoneme-ctc-v2)
  (`Apache-2.0`) + `pyopenjtalk-plus`.
- **English**: [LibriSpeech ASR](https://huggingface.co/datasets/openslr/librispeech_asr)
  (`CC-BY-4.0`, `train.clean.100` + `train.other.500`, `validation.clean/other` holdout),
  66 shards of speaker-disjoint [Common Voice 1.0 EN](https://huggingface.co/datasets/masuidrive/cv-corpus-1.0-en-client_id-grouped)
  (`CC0-1.0`), 109 multi-accent speakers from
  [VCTK 16kHz](https://huggingface.co/datasets/saeedzou/vctk-16khz) (`CC-BY-4.0`,
  speaker-disjoint validation), and stylized character voice acting from
  [LAION Character Voices](https://huggingface.co/datasets/laion/character-voices)
  (`CC-BY-4.0`, archetype-disjoint holdout), aligned and distilled with
  [Peacockery/hubert-base-phoneme-en](https://huggingface.co/Peacockery/hubert-base-phoneme-en)
  (`Apache-2.0`) + [cmudict-espeak-ipa](https://huggingface.co/datasets/acojaco/cmudict-espeak-ipa)
  (`BSD-2-Clause`, `AH1/AH2 -> a`, `AH0 -> e`).
- **Cross-domain benchmarks**: `validation` splits from
  [Google FLEURS](https://huggingface.co/datasets/google/fleurs) (`CC-BY-4.0`)
  are preserved strictly as zero-training held-out evaluation sets in `metrics.json`.

The model is offered under MIT OR Apache-2.0. Audio data and alignment teachers
are distributed by their respective authors.
