import json
import math
import unittest
from array import array
from pathlib import Path

import pyoko


class EngineTests(unittest.TestCase):
    def test_frames_match_across_chunks_and_pcm_formats(self):
        pcm = array("f", (0.4 * math.sin(i * math.tau * 220 / 16_000) for i in range(1_680)))
        for frontend in ("micro", "dsp"):
            with self.subTest(frontend=frontend):
                whole = pyoko.Engine(16_000, frontend=frontend)
                expected = whole.push(list(pcm)) + whole.finish()
                chunked = pyoko.Engine(16_000, frontend=frontend)
                view = memoryview(pcm)
                interleaved = array("f", [0.0]) * (2 * len(pcm))
                interleaved[::2] = pcm
                frames = chunked.push(view[:329])
                frames += chunked.push(memoryview(interleaved)[658::2])
                frames += chunked.finish()

                self.assertEqual([frame.tick for frame in frames], list(range(1, 12)))
                for actual, reference in zip(frames, expected, strict=True):
                    self.assertIsInstance(actual, pyoko.Frame)
                    self.assertAlmostEqual(actual.seconds, actual.tick / 100)
                    self.assertEqual(actual.weights, reference.weights)
                    self.assertEqual(actual.mouth, reference.mouth)
                    self.assertEqual(actual.eyes_closed, reference.eyes_closed)
                    self.assertEqual(actual.dialogue, reference.dialogue)

    def test_flush_keeps_the_partial_tick_and_finish_ends_the_stream(self):
        engine = pyoko.Engine(16_000)
        self.assertEqual(engine.push([0.0] * 240), [])
        self.assertEqual([frame.tick for frame in engine.flush()], [1])
        self.assertEqual([frame.tick for frame in engine.finish()], [2])
        self.assertEqual(engine.finish(), [])
        with self.assertRaisesRegex(RuntimeError, "the PCM stream has finished"):
            engine.push([])

        engine = pyoko.Engine(16_000)
        engine.push([0.0] * 240)
        self.assertEqual([frame.tick for frame in engine.finish(partial_tick="discard")], [1])

    def test_controls_take_effect_at_the_scheduled_tick(self):
        engine = pyoko.Engine(16_000, frontend="dsp", persona="lively")
        engine.set_dialogue("think", tick=2)
        engine.set_emotion(surprise=1.0, tick=2)
        engine.set_partner_speaking(True, tick=2)
        first, second = engine.push([0.0] * 320)
        self.assertEqual((first.dialogue, second.dialogue), ("listening", "thinking"))
        self.assertGreater(second.weights["eye_wide"], first.weights["eye_wide"])
        self.assertGreater(second.weights["smile"], first.weights["smile"])

        sampled = engine.sample(0.015)
        self.assertEqual(sampled.dialogue, first.dialogue)
        self.assertAlmostEqual(sampled.weights["eye_wide"], second.weights["eye_wide"] / 2)
        with self.assertRaisesRegex(RuntimeError, "the control tick has already been emitted"):
            engine.set_dialogue("listen", tick=2)
        engine.set_dialogue("listen")
        (third,) = engine.push([0.0] * 160)
        self.assertEqual((third.tick, third.dialogue), (3, "listening"))

    def test_custom_micro_weights(self):
        weights = Path(__file__).resolve().parents[3] / "assets" / "acoustic.pyk"
        engine = pyoko.Engine(16_000, weights=weights.read_bytes())
        frames = engine.push([0.0] * 160) + engine.finish()
        self.assertEqual([frame.tick for frame in frames], [1])


class ProfileTests(unittest.TestCase):
    def test_builtin_profiles_select_tracks_in_mapping_order(self):
        frame = pyoko.Engine(16_000, frontend="dsp").sample(0.0)
        self.assertEqual(
            list(pyoko.Profile.live2d(tracks=("mouth",)).map(frame)),
            ["ParamMouthOpenY", "ParamMouthForm"],
        )
        self.assertEqual(list(pyoko.Profile.vrm0(tracks=("face",)).map(frame)), ["blink", "joy"])
        self.assertEqual(
            list(pyoko.Profile.vrm1(tracks=("body", "mouth")).map(frame)),
            ["aa", "ih", "ou", "ee", "oh", "head.pitch", "head.yaw"],
        )

    def test_custom_json_uses_canonical_weights(self):
        engine = pyoko.Engine(16_000, frontend="dsp")
        (frame,) = engine.push([0.0] * 160)
        profile = pyoko.Profile.from_json(
            json.dumps(
                {
                    "mappings": [
                        {
                            "id": "seal",
                            "track": "mouth",
                            "terms": [{"source": "lip_seal", "scale": 0.5}],
                            "offset": 0.25,
                            "min": 0.0,
                            "max": 1.0,
                        }
                    ]
                }
            )
        )
        self.assertAlmostEqual(profile.map(frame)["seal"], 0.25 + 0.5 * frame.weights["lip_seal"])
