---
license: mit
language: [zh, ja]
datasets:
  - google/fleurs
  - changelinglab/thchs30-segment
  - japanese-asr/ja_asr.common_voice_8_0
  - kizuna-intelligence/AItuber-Persona-Voices-JA
  - ATH-MaaS/CSEMOTIONS
tags: [rust, viseme, audio, vrm, live2d]
---

# Pyoko acoustic frontend

A 150 → 96 → 48 → 8 causal EMA-CMVN MLP for the Pyoko Rust engine. Its
little-endian `acoustic.pyk` (`PYK2`) file contains column-broadcast float32
weights, with no Python, ML framework or GPU needed at inference. The input applies
causal speech-weighted exponential moving average cepstral mean and variance
normalization (EMA-CMVN) over the 24 spectral bands and packs five strided frames
(`[t-6, t-4, t-2, t-1, t]`). The outputs are five vowel logits (A/I/U/E/O)
and closure, accent and breath logits.

The PyTorch recipe trains strictly on commercially licensed phone-aligned corpora:
- **Mandarin**: [THCHS-30 Segment](https://huggingface.co/datasets/changelinglab/thchs30-segment)
  (`Apache-2.0`, based on [CSLT's THCHS-30](https://www.openslr.org/18)) gold IPA intervals, plus
  expressive multi-emotion acting speech from
  [ATH-MaaS/CSEMOTIONS](https://huggingface.co/datasets/ATH-MaaS/CSEMOTIONS) (`Apache-2.0`, 10 voice
  actors across 7 emotions, speaker-disjoint holdout) forced-aligned via
  [facebook/wav2vec2-lv-60-espeak-cv-ft](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft)
  (`Apache-2.0`) with `cn2an` + `pypinyin-g2pW` and cross-tone log-probability folding.
- **Japanese**: multi-speaker read speech from
  [Common Voice 8.0 JA](https://huggingface.co/datasets/japanese-asr/ja_asr.common_voice_8_0) (`CC0-1.0`)
  plus anime persona speech from
  [AItuber-Persona-Voices-JA](https://huggingface.co/datasets/kizuna-intelligence/AItuber-Persona-Voices-JA)
  (`CC-BY-4.0`, persona-disjoint holdout) forced-aligned via the `Apache-2.0`
  [Japanese HuBERT phoneme CTC model](https://huggingface.co/prj-beatrice/japanese-hubert-base-phoneme-ctc-v2)
  and `pyopenjtalk-plus`, preserving internal pause anchors and symmetric peak midpoint spans.
- **Cross-domain benchmarks**: `validation` splits from
  [Google FLEURS](https://huggingface.co/datasets/google/fleurs) (`CC BY 4.0`, by Conneau et al.)
  with [Whisper tiny](https://huggingface.co/openai/whisper-tiny) and Japanese CTC forced alignment
  are retained as zero-training held-out benchmarks in `metrics.json`.

Pinyin, kana readings, and phoneme classes map to the five visemes. Closure, prosodic
accent and breath targets combine aligned bilabial intervals and signal-based estimates.

`metrics.json` records which data sources were used, the revisions and
checksum, and results on held-out speech for each of the label sources
(including `Dsp` baseline comparisons and closure F1).
The reference labels are generated from alignments or phoneme forced alignment.
Visual performance on a character and agreement with human-annotated visemes are unmeasured.

The model is offered under MIT OR Apache-2.0. Audio data and the
alignment teachers are distributed by their respective authors.
