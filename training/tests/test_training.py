"""Lightweight pure-CPU unit tests for training recipes, dataset rules, model codec, and labels."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pyoko.audio import FEATURES, RATE, SCALAR_START, labels, noise_negative_labels
from pyoko.augment import augment_batch, dct_matrix, mix_noise_audio, vtlp_constants
from pyoko.datasets import (
    NoiseBank,
    _noise_neg_split_paths,
    corpus_cache_version,
    make_row_keep,
    parse_aishell3_syllables,
    row_matches_filters,
    speaker_in_mod_split,
)
from pyoko.hub_ops import resolve_publish_files
from pyoko.model import (
    LOOKAHEAD,
    TCN_CHANNELS,
    CausalTcn,
    fake_quantize_group,
    load_pyk,
    pack_pyk,
    quantize_group_matrix,
)
from pyoko.recipes import _parse_corpus, load_recipe
from pyoko.teachers.base import spans_from_ctc_peaks
from pyoko.trainer import compute_validation_metrics


class TrainingModularTests(unittest.TestCase):
    def test_acoustic_and_nc_recipes_are_valid_and_isolated(self):
        base = load_recipe("acoustic")
        self.assertEqual(base.name, "acoustic")
        self.assertEqual(base.model_card.name, "README.md")
        self.assertEqual([p.name for p in base.license_files], ["LICENSE-MIT", "LICENSE-APACHE"])
        self.assertEqual(base.noise_asset, "musan_noise")
        self.assertEqual(len(base.train_corpora), 12)
        self.assertEqual(len(base.eval_corpora), 14)
        self.assertNotIn("cv8_ja", {c.name for c in base.eval_corpora})
        self.assertIn("aishell3_zh", {c.name for c in base.train_corpora})
        self.assertIn("musan_noise_neg", {c.name for c in base.train_corpora})
        self.assertIn("cmn_phone_ctc", {c.name for c in base.eval_corpora})
        self.assertEqual(len(base.assets["aituber_ja"].resolved_files()), 15)
        self.assertEqual(len(base.assets["cv17_zh"].resolved_files()), 17)
        self.assertEqual(len(base.assets["cv1_en"].resolved_files()), 32)
        self.assertIn("thchs30_revision", base.revision_metadata())
        self.assertIn("aishell3_revision", base.revision_metadata())
        self.assertIn("musan_noise_revision", base.revision_metadata())
        self.assertEqual(
            base.publish_filenames(),
            ("acoustic.pyk", "metrics.json", "README.md", "LICENSE-MIT", "LICENSE-APACHE"),
        )

        nc = load_recipe("nc", count_overrides=["thchs30=12", "aituber_ja.val=34"])
        self.assertEqual(nc.name, "nc")
        self.assertEqual(nc.default_output.name, "acoustic-nc")
        self.assertEqual(nc.model_card.name, "nc-README.md")
        self.assertEqual(nc.license_files, ())
        self.assertEqual(nc.publish_filenames(), ("acoustic-nc.pyk", "metrics.json", "README.md"))
        by_name = {c.name: c for c in nc.corpora}
        self.assertEqual(by_name["thchs30"].train_count, 12)
        self.assertEqual(by_name["aituber_ja"].val_count, 34)

    def test_invalid_count_override_raises(self):
        with self.assertRaises(ValueError):
            load_recipe("acoustic", count_overrides=["unknown_corpus=10"])
        with self.assertRaises(ValueError):
            load_recipe("acoustic", count_overrides=["thchs30=-1"])

    def test_publish_resolution_prefers_metrics_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            nc = load_recipe("nc")
            self.assertEqual(
                resolve_publish_files(out, recipe=nc),
                ("acoustic-nc.pyk", "metrics.json", "README.md"),
            )
            (out / "metrics.json").write_text(
                json.dumps(
                    {"publish_files": ["acoustic.pyk", "metrics.json", "README.md", "NC.txt"]}
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                resolve_publish_files(out),
                ("acoustic.pyk", "metrics.json", "README.md", "NC.txt"),
            )

    def test_row_filters_and_split_rules(self):
        corpora = {c.name: c for c in load_recipe("acoustic").corpora}
        keep_aituber_val = make_row_keep(corpora["aituber_ja"], "validation")
        self.assertTrue(
            keep_aituber_val(
                {"utterance_text": "hi", "utterance_category": "happy", "persona_index": 6}
            )
        )
        self.assertFalse(
            keep_aituber_val(
                {"utterance_text": "hi", "utterance_category": "reference", "persona_index": 6}
            )
        )
        self.assertFalse(
            keep_aituber_val(
                {"utterance_text": "hi", "utterance_category": "happy", "persona_index": 7}
            )
        )
        self.assertTrue(
            row_matches_filters({"sentence": "abc", "down_votes": 1}, corpora["cv17_zh"].filters)
        )
        self.assertFalse(
            row_matches_filters({"sentence": "abc", "down_votes": 2}, corpora["cv17_zh"].filters)
        )
        self.assertIsInstance(speaker_in_mod_split("spk_01", 10, 0), bool)

    def test_pyk_pack_and_load_roundtrip(self):
        torch.manual_seed(0)
        net = CausalTcn().eval()
        blob = pack_pyk(net)
        with tempfile.TemporaryDirectory() as tmp:
            pyk = Path(tmp) / "test.pyk"
            pyk.write_bytes(blob)
            restored = load_pyk(pyk).eval()
        x = torch.randn(2, 24 + LOOKAHEAD, FEATURES)
        with torch.no_grad():
            diff = (net(x) - restored(x)).abs().max().item()
        self.assertLess(diff, 1e-5)

        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.pyk"
            bad.write_bytes(b"PYK6" + b"\x00" * 64)
            with self.assertRaises(ValueError):
                load_pyk(bad)

    def test_labels_and_augment_shapes(self):
        feats = np.zeros((40, FEATURES), dtype=np.float32)
        feats[:, SCALAR_START] = 0.5
        feats[:, SCALAR_START + 2] = 0.7
        x, y, soft, conf, ctrl, cmask = labels(feats, [(0.05, 0.25, "a"), (0.28, 0.34, "closed")])
        self.assertEqual(x.shape, (40, FEATURES))
        self.assertEqual(soft.shape, (40, 5))
        self.assertEqual(ctrl.shape, (40, 4))
        self.assertTrue((y >= 0).any())
        self.assertGreater(float(ctrl[:, 0].max()), 0.5)
        self.assertEqual(cmask.shape, (40,))

        ms = torch.zeros((2, 16, 38), dtype=torch.float32)
        dct_t = torch.from_numpy(dct_matrix().T)
        mel_ramp = torch.linspace(-1.0, 1.0, 32).view(1, 1, 32)
        v_hz, v_c0, v_step, low_taper = vtlp_constants(torch.device("cpu"))
        out = augment_batch(
            ms,
            dct_t,
            mel_ramp,
            v_hz,
            v_c0,
            v_step,
            low_taper,
            torch.arange(32).view(1, 1, 32),
            torch.arange(16).view(1, 16, 1),
        )
        self.assertEqual(out.shape, (2, 16, FEATURES))

    def test_clean_label_features_and_noise_negative_labels(self):
        clean_feats = np.zeros((32, FEATURES), dtype=np.float32)
        clean_feats[:, SCALAR_START] = 0.65
        clean_feats[:, SCALAR_START + 2] = 0.85
        noisy_feats = np.full((32, FEATURES), 9.0, dtype=np.float32)
        x, y, soft, conf, ctrl, _ = labels(
            noisy_feats, [(0.04, 0.22, "i"), (0.24, 0.30, "closed")], label_features=clean_feats
        )
        np.testing.assert_allclose(x, noisy_feats)
        self.assertTrue((y >= 0).any())
        self.assertLess(float(ctrl[:, 0].max()), 1.01)
        self.assertGreater(float(ctrl[:, 1].max()), 0.5)

        neg = noise_negative_labels(noisy_feats)
        self.assertEqual(neg[0].shape, (32, FEATURES))
        self.assertTrue((neg[1] == -1).all())
        np.testing.assert_allclose(neg[2], 0.20)
        self.assertTrue((neg[3] == 0.0).all())
        self.assertTrue((neg[4] == 0.0).all())
        self.assertTrue((neg[5] == 1.0).all())

    def test_mix_noise_snr_and_aishell3_pinyin_parser(self):
        t = np.arange(RATE, dtype=np.float32) / RATE
        speech = 0.2 * np.sin(2.0 * np.pi * 220.0 * t)
        noise = 0.2 * np.cos(2.0 * np.pi * 470.0 * t)
        mixed = mix_noise_audio(speech, noise, snr_db=10.0)
        delta = mixed - speech
        measured_snr = 10.0 * np.log10(
            np.mean(speech * speech) / max(1e-12, float(np.mean(delta * delta)))
        )
        self.assertAlmostEqual(float(measured_snr), 10.0, delta=0.2)
        np.testing.assert_allclose(mix_noise_audio(speech, np.zeros_like(speech), 12.0), speech)

        syls = parse_aishell3_syllables("广 guang3 州 zhou1 女 nv3 花 huar4 % $ 儿 er2")
        self.assertEqual(syls, ["guang3", "zhou1", "nv3", "huar4", "er2"])

    def test_noise_bank_excludes_validation_paths(self):
        import soundfile as sf

        recipe = load_recipe("acoustic")
        neg_corpus = next(c for c in recipe.corpora if c.name == "musan_noise_neg")
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            noise_root = data_dir / "musan_noise" / "noise"
            (noise_root / "free-sound").mkdir(parents=True)
            (noise_root / "sound-bible").mkdir(parents=True)
            pcm = 0.05 * np.sin(np.linspace(0.0, 20.0, RATE, dtype=np.float32))
            for idx in range(25):
                sub = "free-sound" if idx < 20 else "sound-bible"
                sf.write(noise_root / sub / f"clip-{idx:02d}.wav", pcm, RATE)

            bank = NoiseBank.from_recipe(recipe, data_dir)
            val_paths = set(_noise_neg_split_paths(neg_corpus, data_dir, "validation"))
            train_paths = set(_noise_neg_split_paths(neg_corpus, data_dir, "train"))
            self.assertTrue(val_paths)
            self.assertEqual(set(bank.paths), train_paths)
            self.assertTrue(set(bank.paths).isdisjoint(val_paths))
            chunk = bank.sample(RATE // 2, np.random.default_rng(7))
            self.assertEqual(chunk.shape, (RATE // 2,))

    def test_validation_metrics_handle_vowel_and_empty_vowel_corpora(self):
        pred = np.full((6, 9), -4.0, dtype=np.float32)
        pred[:, 0] = 4.0
        pred[2:4, 1] = 8.0
        pred[0, 6] = 3.0
        pred[5, 6] = 3.0
        y_val = np.array([0, 0, 1, 1, -1, -1], dtype=np.int64)
        ctrl_val = np.array(
            [
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        lvl_val = np.full(6, 0.4, dtype=np.float32)
        speech_metrics = compute_validation_metrics(pred, y_val, ctrl_val, lvl_val)
        self.assertEqual(speech_metrics["accuracy"], 1.0)
        self.assertEqual(speech_metrics["macro_vowel_f1"], 1.0)
        self.assertAlmostEqual(speech_metrics["false_voice_rate"], 0.5)
        self.assertAlmostEqual(speech_metrics["voiced_vowel_recall"], 0.25)

        empty_y = np.full(6, -1, dtype=np.int64)
        empty_ctrl = np.zeros((6, 4), dtype=np.float32)
        noise_metrics = compute_validation_metrics(pred, empty_y, empty_ctrl, lvl_val)
        self.assertEqual(noise_metrics["vowel_frames"], 0)
        self.assertIsNone(noise_metrics["accuracy"])
        self.assertIsNone(noise_metrics["macro_vowel_f1"])
        self.assertIsNone(noise_metrics["dsp_baseline_accuracy"])
        self.assertIsNone(noise_metrics["voiced_vowel_recall"])
        self.assertAlmostEqual(noise_metrics["false_voice_rate"], 2.0 / 6.0)

    def test_noise_schedule_config_and_validation(self):
        corpora = {c.name: c for c in load_recipe("acoustic").corpora}
        self.assertEqual(corpora["thchs30"].noise_prob, 0.25)
        self.assertEqual(corpora["thchs30"].noise_snr, (12.0, 26.0))
        self.assertEqual(corpora["cv17_zh"].noise_prob, 0.12)
        self.assertEqual(corpora["cv1_en"].noise_snr, (16.0, 28.0))
        self.assertEqual(corpora["thchs30"].train_count, 3800)
        self.assertEqual(corpora["aishell3_zh"].train_count, 9500)
        self.assertEqual(corpora["cv17_zh"].train_count, 12000)
        self.assertEqual(corpora["librispeech_en"].train_count, 5500)
        self.assertEqual(corpora["cv1_en"].train_count, 12000)
        self.assertEqual(corpora["vctk_en"].train_count, 11000)
        self.assertAlmostEqual(corpora["librispeech_en"].vowel_scales[3], 0.94)

        with self.assertRaises(ValueError):
            _parse_corpus("bad_prob", {"asset": "thchs30", "noise_prob": 1.2}, {"thchs30"})
        with self.assertRaises(ValueError):
            _parse_corpus("bad_snr", {"asset": "thchs30", "noise_snr": [24.0, 12.0]}, {"thchs30"})

    def test_closing_diphthongs_cache_versions_and_ste_qat(self):
        self.assertEqual(TCN_CHANNELS, 192)
        recipe = load_recipe("acoustic")
        by_name = {c.name: c for c in recipe.corpora}
        self.assertEqual(corpus_cache_version(by_name["thchs30"]), 10)
        self.assertEqual(corpus_cache_version(by_name["librispeech_en"]), 11)
        self.assertEqual(corpus_cache_version(by_name["musan_noise_neg"]), 11)
        self.assertEqual(by_name["musan_noise_neg"].train_count, 1500)

        wide = spans_from_ctc_peaks(
            [(10, 12, "EY"), (25, 27, "T")],
            duration=2.0,
            stride=0.02,
            offset=1.0,
            vowel_map={"EY": "e"},
            labial_phones=frozenset(),
            max_left=0.045,
            max_right=0.105,
        )
        tight = spans_from_ctc_peaks(
            [(10, 12, "EY"), (25, 27, "T")],
            duration=2.0,
            stride=0.02,
            offset=1.0,
            vowel_map={"EY": "e"},
            labial_phones=frozenset(),
            max_left=0.045,
            max_right=0.105,
            closing_diphthongs=frozenset({"EY"}),
            closing_right=0.020,
        )
        self.assertEqual(len(wide), 1)
        self.assertEqual(len(tight), 1)
        self.assertLess(tight[0][1], wide[0][1])

        torch.manual_seed(1)
        net = CausalTcn().train()
        net.qat = True
        x = torch.randn(2, 16 + LOOKAHEAD, FEATURES)
        y = net(x)
        y.sum().backward()
        self.assertIsNotNone(net.proj.weight.grad)
        self.assertIsNotNone(net.blocks[0].conv.weight.grad)

        perm_w = net.proj.weight.t().contiguous()
        fq = fake_quantize_group(
            net.proj.weight,
            export_perm=lambda t: t.t().contiguous(),
            inverse_perm=lambda t: t.t(),
        )
        _, ref_deq = quantize_group_matrix(perm_w.detach().numpy())
        np.testing.assert_allclose(fq.detach().numpy(), ref_deq.T, atol=1e-6)
