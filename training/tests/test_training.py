"""Lightweight pure-CPU unit tests for training recipes, dataset rules, model codec, and labels."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pyoko.audio import FEATURES, SCALAR_START, labels
from pyoko.augment import augment_batch, dct_matrix, vtlp_constants
from pyoko.datasets import make_row_keep, row_matches_filters, speaker_in_mod_split
from pyoko.hub_ops import resolve_publish_files
from pyoko.model import LOOKAHEAD, CausalTcn, load_pyk, pack_pyk
from pyoko.recipes import load_recipe


class TrainingModularTests(unittest.TestCase):
    def test_acoustic_and_nc_recipes_are_valid_and_isolated(self):
        base = load_recipe("acoustic")
        self.assertEqual(base.name, "acoustic")
        self.assertEqual(base.model_card.name, "README.md")
        self.assertEqual([p.name for p in base.license_files], ["LICENSE-MIT", "LICENSE-APACHE"])
        self.assertEqual(len(base.train_corpora), 10)
        self.assertEqual(len(base.eval_corpora), 12)
        self.assertEqual(len(base.assets["aituber_ja"].resolved_files()), 15)
        self.assertEqual(len(base.assets["cv1_en"].resolved_files()), 66)
        self.assertIn("thchs30_revision", base.revision_metadata())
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
