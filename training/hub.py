#!/usr/bin/env python3
"""Fetch pinned inputs or publish trained artifacts to an explicit HF repo."""

import argparse
import shutil
import subprocess
import time
import zipfile
from pathlib import Path, PurePosixPath

FLEURS = "168de341b3db6859a9bac1c50a2ef5e3b47647e0"
LANGUAGES = ("ja_jp", "en_us")
THCHS = "c8b881592bd339e9cf0483e9d686c832d4e60361"
JAPANESE_TEACHER = "f38383fcd1871577f8bb26d7007452916bd2db9d"
PHONE_TEACHER = "ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4"
ENGLISH_TEACHER = "132c3327b3150dc081f14035e1d31adb6db5074a"
CV8_JA = "bf8819e8d9a5feb51b0c718686bd20ea67a3c729"
CV17_JA = "54e34c20140d041958ef0cbc1f75930eba3f55d8"
AITUBER_JA = "f2221e7044df45647f279bc4d5bbc54370547372"
CSEMOTIONS_ZH = "19498e62e6745cf9ec9b69a44b826caa467eac31"
CV17_ZH = "61f9e8718b832db5fb1aecf80650f84fa90f8b2c"
LIBRISPEECH = "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
CV1_EN = "bc2f84765bf15402a285af6777db29a86ba32560"
VCTK = "a60c148269aca03338719a42db1e795f497ca23c"
EN_CHARACTER_VOICES = "0aa657aea4c3031a0ebb38227563fc8993e86ab4"
CMUDICT_IPA = "e02a11b1546f60b66456df15489e9d114baf94a2"
G2PW = "fb4784f7dce8466a53dd4f3552f5a4c5b657b90c"
BERT_CHINESE = "8f23c25b06e129b6c986331a13d8d025a92cf0ea"
THCHS_TRAIN = "data/train-00000-of-00005.parquet"
THCHS_VALIDATION = "data/val-00000-of-00001.parquet"
AITUBER_SHARDS = (0, 2, 3, 5, 7, 9, 10, 12, 14, 15, 17, 19, 20, 22, 24)
CSEMOTIONS_SHARDS = 8
CV17_TRAIN_SHARDS = 30
CV17_VAL_SHARDS = 2
CV17_JA_SHARDS = 24
LIBRISPEECH_CLEAN_SHARDS = 6
LIBRISPEECH_OTHER_SHARDS = 6
CV1_EN_SHARDS = tuple(sorted({*range(0, 150, 6), *range(3, 162, 6), *range(1, 162, 12)}))
VCTK_SHARDS = 12


def hf(*args):
    cmd = ["hf", *map(str, args)]
    for attempt in range(4):
        try:
            subprocess.run(cmd, check=True)
            return
        except subprocess.CalledProcessError:
            if attempt == 3 or (args and args[0] != "download"):
                raise
            time.sleep(3)


def unpack_g2pw(archive, target):
    """Extract G2PWModel-v2-onnx.zip into target without nesting the top folder."""
    if (target / "version").is_file():
        return
    staging = target.with_name(f"{target.name}.tmp")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            parts = PurePosixPath(info.filename).parts
            rel = PurePosixPath(*parts[1:]) if len(parts) > 1 else PurePosixPath(*parts)
            dest = staging / Path(*rel.parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    shutil.rmtree(target, ignore_errors=True)
    staging.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser("fetch")
    fetch.add_argument("--data", type=Path, default=Path("training/data"))
    fetch.add_argument("--fleurs-revision", default=FLEURS)
    publish = sub.add_parser("publish")
    publish.add_argument("repo", help="namespace/model")
    publish.add_argument("directory", type=Path, help="generated model and model card directory")
    publish.add_argument("--create-private", action="store_true")
    args = parser.parse_args()
    if args.command == "fetch":
        hf(
            "download",
            "google/fleurs",
            "--type",
            "dataset",
            "--revision",
            args.fleurs_revision,
            "--local-dir",
            args.data / "fleurs",
            *(f"{lang}/validation/0000.parquet" for lang in LANGUAGES),
        )
        hf(
            "download",
            "changelinglab/thchs30-segment",
            "--type",
            "dataset",
            "--revision",
            THCHS,
            "--local-dir",
            args.data / "thchs30",
            THCHS_TRAIN,
            THCHS_VALIDATION,
        )
        hf(
            "download",
            "prj-beatrice/japanese-hubert-base-phoneme-ctc-v2",
            "--revision",
            JAPANESE_TEACHER,
            "--local-dir",
            args.data / "japanese-hubert-v2",
            "config.json",
            "preprocessor_config.json",
            "vocab.json",
            "model.safetensors",
            "README.md",
        )
        if not (args.data / "phone-teacher" / "pytorch_model.bin").is_file():
            hf(
                "download",
                "facebook/wav2vec2-lv-60-espeak-cv-ft",
                "--revision",
                PHONE_TEACHER,
                "--local-dir",
                args.data / "phone-teacher",
                "config.json",
                "preprocessor_config.json",
                "vocab.json",
                "pytorch_model.bin",
                "README.md",
            )
        hf(
            "download",
            "Peacockery/hubert-base-phoneme-en",
            "--revision",
            ENGLISH_TEACHER,
            "--local-dir",
            args.data / "hubert-en",
            "config.json",
            "preprocessor_config.json",
            "processor_config.json",
            "vocab.json",
            "model.safetensors",
            "tokenizer_config.json",
            "added_tokens.json",
            "README.md",
        )
        hf(
            "download",
            "japanese-asr/ja_asr.common_voice_8_0",
            "--type",
            "dataset",
            "--revision",
            CV8_JA,
            "--local-dir",
            args.data / "cv8_ja",
            "data/test-00000-of-00001.parquet",
        )
        hf(
            "download",
            "masuidrive/cv-corpus-17.0-ja-client_id-grouped",
            "--type",
            "dataset",
            "--revision",
            CV17_JA,
            "--local-dir",
            args.data / "cv17_ja",
            *(f"train_{i}.parquet" for i in range(CV17_JA_SHARDS)),
        )
        hf(
            "download",
            "kizuna-intelligence/AItuber-Persona-Voices-JA",
            "--type",
            "dataset",
            "--revision",
            AITUBER_JA,
            "--local-dir",
            args.data / "aituber_ja",
            *(f"data/train-{shard:05d}-of-00025.parquet" for shard in AITUBER_SHARDS),
        )
        hf(
            "download",
            "ATH-MaaS/CSEMOTIONS",
            "--type",
            "dataset",
            "--revision",
            CSEMOTIONS_ZH,
            "--local-dir",
            args.data / "csemotions",
            *(f"data/train-{shard:05d}-of-00008.parquet" for shard in range(CSEMOTIONS_SHARDS)),
        )
        hf(
            "download",
            "masuidrive/cv-corpus-17.0-zh-CN-client_id-grouped",
            "--type",
            "dataset",
            "--revision",
            CV17_ZH,
            "--local-dir",
            args.data / "cv17_zh",
            *(f"train_{i}.parquet" for i in range(CV17_TRAIN_SHARDS)),
            *(f"validation_{i}.parquet" for i in range(CV17_VAL_SHARDS)),
        )
        hf(
            "download",
            "openslr/librispeech_asr",
            "--type",
            "dataset",
            "--revision",
            LIBRISPEECH,
            "--local-dir",
            args.data / "librispeech",
            *(f"all/train.clean.100/{i:04d}.parquet" for i in range(LIBRISPEECH_CLEAN_SHARDS)),
            *(f"all/train.other.500/{i:04d}.parquet" for i in range(LIBRISPEECH_OTHER_SHARDS)),
            "all/validation.clean/0000.parquet",
            "all/validation.other/0000.parquet",
        )
        hf(
            "download",
            "masuidrive/cv-corpus-1.0-en-client_id-grouped",
            "--type",
            "dataset",
            "--revision",
            CV1_EN,
            "--local-dir",
            args.data / "cv1_en",
            *(f"train_{shard}.parquet" for shard in CV1_EN_SHARDS),
        )
        hf(
            "download",
            "saeedzou/vctk-16khz",
            "--type",
            "dataset",
            "--revision",
            VCTK,
            "--local-dir",
            args.data / "vctk",
            *(
                f"data/train-{shard:05d}-of-{VCTK_SHARDS:05d}.parquet"
                for shard in range(VCTK_SHARDS)
            ),
        )
        hf(
            "download",
            "laion/character-voices",
            "--type",
            "dataset",
            "--revision",
            EN_CHARACTER_VOICES,
            "--local-dir",
            args.data / "character_voices",
            "--max-workers",
            "2",
            "--include",
            "*.mp3",
            "--include",
            "*.json",
            "--exclude",
            "code/*",
        )
        hf(
            "download",
            "acojaco/cmudict-espeak-ipa",
            "--type",
            "dataset",
            "--revision",
            CMUDICT_IPA,
            "--local-dir",
            args.data / "cmudict-espeak-ipa",
            "data/train.parquet",
        )
        g2pw_archive = args.data / "g2pw-archive"
        hf(
            "download",
            "YC-Chen/g2pW",
            "--revision",
            G2PW,
            "--local-dir",
            g2pw_archive,
            "G2PWModel-v2-onnx.zip",
        )
        unpack_g2pw(g2pw_archive / "G2PWModel-v2-onnx.zip", args.data / "g2pw")
        hf(
            "download",
            "google-bert/bert-base-chinese",
            "--revision",
            BERT_CHINESE,
            "--local-dir",
            args.data / "bert-base-chinese",
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.txt",
        )
    else:
        files = ("acoustic.pyk", "metrics.json", "README.md", "LICENSE-MIT", "LICENSE-APACHE")
        for name in files:
            if not (args.directory / name).is_file():
                parser.error(f"missing {name} in {args.directory}")
        if args.create_private:
            hf("repos", "create", args.repo, "--type", "model", "--private", "--exist-ok")
        hf(
            "upload",
            args.repo,
            args.directory,
            ".",
            *(value for name in files for value in ("--include", name)),
        )


if __name__ == "__main__":
    main()
