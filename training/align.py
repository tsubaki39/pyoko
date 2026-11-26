#!/usr/bin/env python3
"""Align a reference transcript to a short clip and write Pyoko cue JSON."""
import argparse
import json
from pathlib import Path

import torch
import soundfile as sf

from phones import EnglishPhoneTeacher, JapanesePhoneTeacher, MandarinPhoneTeacher, select_device
from train import RATE, Aligner, read_audio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("transcript", type=Path, help="UTF-8 text file")
    parser.add_argument("output", type=Path)
    parser.add_argument("--lang", choices=("zh", "ja", "en"), required=True)
    parser.add_argument("--teacher", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    torch.set_num_threads(6)
    device = select_device(args.device)
    duration = sf.info(args.audio).duration
    audio = read_audio({"bytes": args.audio.read_bytes()})
    if not RATE * 0.3 <= len(audio) <= RATE * 24:
        parser.error("audio must be 0.3–24 seconds long")
    transcript = args.transcript.read_text(encoding="utf-8-sig").strip()
    if not transcript:
        parser.error("the transcript is empty")
    language = {"zh": "cmn_hans_cn", "ja": "ja_jp", "en": "en_us"}[args.lang]
    default_dir, teacher_cls = {
        "ja": ("japanese-hubert-v2", JapanesePhoneTeacher),
        "zh": ("phone-teacher", MandarinPhoneTeacher),
        "en": ("hubert-en", EnglishPhoneTeacher),
    }[args.lang]
    data_dir = args.teacher.parent if args.teacher is not None else Path("training/data")
    teacher_dir = args.teacher or (
        data_dir / default_dir if (data_dir / default_dir).exists() else data_dir / "whisper-tiny"
    )
    if (teacher_dir / "vocab.json").exists():
        raw_spans = teacher_cls(teacher_dir, device=device).align(audio, transcript)
    else:
        raw_spans = Aligner(teacher_dir, device=device, data_dir=data_dir)(
            audio, transcript, language
        )
    cues = []
    end = 0.0
    for start, finish, viseme in sorted(raw_spans):
        start = max(start, end)
        finish = min(finish, duration)
        if finish - start >= 0.02:
            cues.append({"start": start, "end": finish, "viseme": viseme, "strength": 0.65})
            end = finish
    if not cues:
        parser.error("alignment produced no usable cues")
    args.output.write_text(json.dumps({"transcript": transcript, "cues": cues},
                                      ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
