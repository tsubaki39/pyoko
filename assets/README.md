---
license: mit
language: [zh, ja]
datasets:
  - google/fleurs
  - changelinglab/thchs30-segment
  - ATH-MaaS/CSEMOTIONS
  - masuidrive/cv-corpus-17.0-zh-CN-client_id-grouped
  - japanese-asr/ja_asr.common_voice_8_0
  - kizuna-intelligence/AItuber-Persona-Voices-JA
tags: [rust, viseme, audio, vrm, live2d]
---

# Pyoko acoustic frontend (`PYK4`)

A 54-D spectral/cepstral causal dilated residual TCN with final LayerNorm (`PYK4`: `54 → 160`,
5 dilated causal residual blocks `[d = 1, 2, 4, 8, 16]`, `kernel = 3`, `630 ms` receptive field, `9` logits,
2-tick / `20 ms` lookahead) for the Pyoko Rust engine. Its little-endian
`acoustic.pyk` (`PYK4`) file embeds ~395k float32 weights with zero runtime ML
framework, zero per-tick heap allocations, and native WebAssembly support.

The shared `PcmAnalyzer` computes 32-band speech-gated EMA-CMVN Log-Mel shapes
(`60–7600 Hz`, 1024-pt zero-padded FFT), 16 orthonormal DCT-II vocal-tract cepstral
coefficients (`c1..c16`), and 6 dynamic scalars (`level`, `zcr`, `periodicity` up to
`800 Hz`, `delta_level`, `high_ratio`, `drop`). The 9 outputs emit 5 vowel logits
(A/I/U/E/O) plus learned `closure` (calibrated via Weighted BCE), `voice`
(whisper/breathy speech aware), `accent`, and `breath`.

The PyTorch recipe trains for 55 epochs on commercially licensed corpora with
teacher soft distillation, Mandarin CTC span purification, calibrated Weighted BCE
on `closure`, and online VTLP (`±5.5%` Mel warp) + low-band mic rolloff /
spectral tilt / noise augmentation:
- **Mandarin**: [THCHS-30 Segment](https://huggingface.co/datasets/changelinglab/thchs30-segment)
  (`Apache-2.0`), expressive 7-emotion voice acting from
  [ATH-MaaS/CSEMOTIONS](https://huggingface.co/datasets/ATH-MaaS/CSEMOTIONS) (`Apache-2.0`,
  speaker-disjoint holdout), and 30 shards of multi-speaker Mandarin from
  [CV 17.0 zh-CN](https://huggingface.co/datasets/masuidrive/cv-corpus-17.0-zh-CN-client_id-grouped)
  (`CC0-1.0`, speaker-disjoint validation), aligned and distilled with
  [facebook/wav2vec2-lv-60-espeak-cv-ft](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft)
  (`Apache-2.0`) + `cn2an` + `pypinyin-g2pW`.
- **Japanese**: [Common Voice 8.0 JA](https://huggingface.co/datasets/japanese-asr/ja_asr.common_voice_8_0)
  (`CC0-1.0`) plus 15 shards of
  [AItuber-Persona-Voices-JA](https://huggingface.co/datasets/kizuna-intelligence/AItuber-Persona-Voices-JA)
  (`CC-BY-4.0`, persona-disjoint holdout) aligned and distilled with
  [japanese-hubert-base-phoneme-ctc-v2](https://huggingface.co/prj-beatrice/japanese-hubert-base-phoneme-ctc-v2)
  (`Apache-2.0`) + `pyopenjtalk-plus`.
- **Cross-domain benchmarks**: `validation` splits from
  [Google FLEURS](https://huggingface.co/datasets/google/fleurs) (`CC-BY-4.0`)
  are preserved strictly as zero-training held-out evaluation sets in `metrics.json`.

The model is offered under MIT OR Apache-2.0. Audio data and alignment teachers
are distributed by their respective authors.
