---
license: mit
language: [zh, ja]
datasets: [google/fleurs]
tags: [rust, viseme, audio, vrm, live2d]
---

# Pyoko acoustic frontend

A 90 → 32 → 8 causal MLP for the Pyoko Rust engine. Its little-endian
`acoustic.pyk` file contains row-major float32 weights, with no Python,
ML framework or GPU needed at inference. The input consists of three
consecutive Pyoko feature rows, oldest first. The outputs are five
vowel logits (A/I/U/E/O) and closure, accent and breath logits.

The PyTorch recipe uses Japanese and Mandarin `train` utterances from
[Google FLEURS](https://huggingface.co/datasets/google/fleurs), CC BY 4.0,
by Conneau et al. [FLEURS paper](https://arxiv.org/abs/2205.12446).
[Whisper tiny](https://huggingface.co/openai/whisper-tiny) estimates
timestamps for reference text. The full recipe adds Mandarin IPA intervals
from [THCHS-30 Segment](https://huggingface.co/datasets/changelinglab/thchs30-segment),
Apache-2.0, based on [CSLT's THCHS-30](https://www.openslr.org/18) and
the anyspeech alignments. The Apache-2.0
[Japanese HuBERT phoneme CTC model](https://huggingface.co/prj-beatrice/japanese-hubert-base-phoneme-ctc-v2)
provides confident phoneme emissions on Japanese FLEURS speech.
The Japanese vowel labels use a fixed time correction recorded in the metrics.
Pinyin, kana readings, and phoneme classes map to the five visemes. Closure, prosodic
accent and breath targets include signal-based estimates.

`metrics.json` records which data sources were used, the revisions and
checksum, and results on held-out speech for each of the label sources.
The reference labels are generated from alignments or phoneme emissions. Visual performance
on a character and agreement with human-annotated visemes are unmeasured.

The model is offered under MIT OR Apache-2.0. Audio data and the
alignment teacher are distributed by their respective authors.
