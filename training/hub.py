#!/usr/bin/env python3
"""Fetch pinned inputs or publish trained artifacts to an explicit HF repo."""
import argparse
import shutil
import subprocess
import zipfile
from pathlib import Path, PurePosixPath

WHISPER = "169d4a4341b33bc18d8881c4b69c2e104e1cc0af"
FLEURS = "168de341b3db6859a9bac1c50a2ef5e3b47647e0"
LANGUAGES = ("cmn_hans_cn", "ja_jp")
THCHS = "c8b881592bd339e9cf0483e9d686c832d4e60361"
JAPANESE_TEACHER = "f38383fcd1871577f8bb26d7007452916bd2db9d"
PHONE_TEACHER = "ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4"
CV8_JA = "bf8819e8d9a5feb51b0c718686bd20ea67a3c729"
AITUBER_JA = "f2221e7044df45647f279bc4d5bbc54370547372"
CSEMOTIONS_ZH = "19498e62e6745cf9ec9b69a44b826caa467eac31"
CV17_ZH = "61f9e8718b832db5fb1aecf80650f84fa90f8b2c"
G2PW = "fb4784f7dce8466a53dd4f3552f5a4c5b657b90c"
BERT_CHINESE = "8f23c25b06e129b6c986331a13d8d025a92cf0ea"
THCHS_TRAIN = "data/train-00000-of-00005.parquet"
THCHS_VALIDATION = "data/val-00000-of-00001.parquet"
AITUBER_SHARDS = (0, 2, 3, 5, 7, 9, 10, 12, 14, 15, 17, 19, 20, 22, 24)
CSEMOTIONS_SHARDS = 8
CV17_TRAIN_SHARDS = 12
CV17_VAL_SHARDS = 2
WHISPER_FILES = [
    "config.json", "generation_config.json", "model.safetensors",
    "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "README.md",
]


def hf(*args):
    subprocess.run(["hf", *map(str, args)], check=True)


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
        hf("download", "google/fleurs", "--type", "dataset", "--revision", args.fleurs_revision,
           "--local-dir", args.data / "fleurs",
           *(f"{lang}/{split}/0000.parquet" for lang in LANGUAGES for split in ("train", "validation")))
        hf("download", "openai/whisper-tiny", "--revision", WHISPER,
           "--local-dir", args.data / "whisper-tiny", *WHISPER_FILES)
        hf("download", "changelinglab/thchs30-segment", "--type", "dataset", "--revision", THCHS,
           "--local-dir", args.data / "thchs30", THCHS_TRAIN, THCHS_VALIDATION)
        hf("download", "prj-beatrice/japanese-hubert-base-phoneme-ctc-v2", "--revision", JAPANESE_TEACHER,
           "--local-dir", args.data / "japanese-hubert-v2", "config.json", "preprocessor_config.json",
           "vocab.json", "model.safetensors", "README.md")
        if not (args.data / "phone-teacher" / "pytorch_model.bin").is_file():
            hf("download", "facebook/wav2vec2-lv-60-espeak-cv-ft", "--revision", PHONE_TEACHER,
               "--local-dir", args.data / "phone-teacher", "config.json", "preprocessor_config.json",
               "vocab.json", "pytorch_model.bin", "README.md")
        hf("download", "japanese-asr/ja_asr.common_voice_8_0", "--type", "dataset", "--revision", CV8_JA,
           "--local-dir", args.data / "cv8_ja", "data/test-00000-of-00001.parquet")
        hf("download", "kizuna-intelligence/AItuber-Persona-Voices-JA", "--type", "dataset", "--revision", AITUBER_JA,
           "--local-dir", args.data / "aituber_ja",
           *(f"data/train-{shard:05d}-of-00025.parquet" for shard in AITUBER_SHARDS))
        hf("download", "ATH-MaaS/CSEMOTIONS", "--type", "dataset", "--revision", CSEMOTIONS_ZH,
           "--local-dir", args.data / "csemotions",
           *(f"data/train-{shard:05d}-of-00008.parquet" for shard in range(CSEMOTIONS_SHARDS)))
        hf("download", "masuidrive/cv-corpus-17.0-zh-CN-client_id-grouped", "--type", "dataset",
           "--revision", CV17_ZH, "--local-dir", args.data / "cv17_zh",
           *(f"train_{i}.parquet" for i in range(CV17_TRAIN_SHARDS)),
           *(f"validation_{i}.parquet" for i in range(CV17_VAL_SHARDS)))
        g2pw_archive = args.data / "g2pw-archive"
        hf("download", "YC-Chen/g2pW", "--revision", G2PW,
           "--local-dir", g2pw_archive, "G2PWModel-v2-onnx.zip")
        unpack_g2pw(g2pw_archive / "G2PWModel-v2-onnx.zip", args.data / "g2pw")
        hf("download", "google-bert/bert-base-chinese", "--revision", BERT_CHINESE,
           "--local-dir", args.data / "bert-base-chinese",
           "config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt")
    else:
        files = ("acoustic.pyk", "metrics.json", "README.md", "LICENSE-MIT", "LICENSE-APACHE")
        for name in files:
            if not (args.directory / name).is_file():
                parser.error(f"missing {name} in {args.directory}")
        if args.create_private:
            hf("repos", "create", args.repo, "--type", "model", "--private", "--exist-ok")
        hf("upload", args.repo, args.directory, ".", *(value for name in files for value in ("--include", name)))


if __name__ == "__main__":
    main()
