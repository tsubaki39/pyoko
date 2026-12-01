import json
import math
import unittest
from array import array
from pathlib import Path

import pyoko


class CharacterTests(unittest.TestCase):
    def test_frames_match_across_chunks_and_pcm_formats(self):
        pcm = array(
            "f", (0.4 * math.sin(i * math.tau * 220 / 16_000) for i in range(1_680))
        )
        for frontend in ("micro", "dsp"):
            with self.subTest(frontend=frontend):
                whole = pyoko.Character(16_000, frontend=frontend)
                expected = whole.push(list(pcm)) + whole.flush(partial_tick="pad")
                chunked = pyoko.Character(16_000, frontend=frontend)
                view = memoryview(pcm)
                interleaved = array("f", [0.0]) * (2 * len(pcm))
                interleaved[::2] = pcm
                frames = chunked.push(view[:329])
                frames += chunked.push(memoryview(interleaved)[658::2])
                frames += chunked.flush(partial_tick="pad")

                self.assertEqual([frame.tick for frame in frames], list(range(1, 12)))
                for actual, reference in zip(frames, expected, strict=True):
                    self.assertIsInstance(actual, pyoko.Frame)
                    self.assertAlmostEqual(actual.seconds, actual.tick / 100)
                    self.assertEqual(actual.weights, reference.weights)
                    self.assertEqual(actual.mouth, reference.mouth)
                    self.assertEqual(actual.eyes_closed, reference.eyes_closed)
                    self.assertEqual(actual.dialogue, reference.dialogue)

    def test_flush_keeps_or_closes_the_partial_tick_and_reset_restarts_the_clock(self):
        engine = pyoko.Character(16_000)
        self.assertEqual(engine.push([0.0] * 240), [])
        self.assertEqual([frame.tick for frame in engine.flush()], [1])
        self.assertEqual(
            [frame.tick for frame in engine.flush(partial_tick="pad")], [2]
        )
        self.assertEqual(engine.flush(), [])
        self.assertEqual(engine.push([0.0] * 160), [])
        self.assertEqual([frame.tick for frame in engine.flush()], [3])
        engine.reset(preserve_cmvn=True)
        self.assertEqual(engine.sample(1.0).tick, 0)

        engine = pyoko.Character(16_000)
        engine.push([0.0] * 240)
        self.assertEqual(
            [frame.tick for frame in engine.flush(partial_tick="discard")], [1]
        )

    def test_controls_take_effect_at_the_scheduled_tick(self):
        engine = pyoko.Character(16_000, frontend="dsp", persona="lively")
        engine.set_dialogue("think", tick=2)
        engine.set_emotion(surprise=1.0, tick=2)
        engine.set_partner_speaking(True, tick=2)
        first, second = engine.push([0.0] * 320)
        self.assertEqual((first.dialogue, second.dialogue), ("listening", "thinking"))
        self.assertGreater(second.weights["eye_wide"], first.weights["eye_wide"])
        self.assertGreater(second.weights["smile"], first.weights["smile"])

        sampled = engine.sample(0.015)
        self.assertEqual(sampled.dialogue, first.dialogue)
        self.assertAlmostEqual(
            sampled.weights["eye_wide"], second.weights["eye_wide"] / 2
        )
        with self.assertRaisesRegex(
            RuntimeError, "the control tick has already been emitted"
        ):
            engine.set_dialogue("listen", tick=2)
        engine.set_dialogue("listen")
        (third,) = engine.push([0.0] * 160)
        self.assertEqual((third.tick, third.dialogue), (3, "listening"))

    def test_custom_micro_weights(self):
        weights = Path(__file__).resolve().parents[3] / "assets" / "acoustic.pyk"
        engine = pyoko.Character(16_000, weights=weights.read_bytes())
        frames = engine.push([0.0] * 160) + engine.flush()
        self.assertEqual([frame.tick for frame in frames], [1])

    def test_lip_sync_and_animator_can_run_separately(self):
        weights = Path(__file__).resolve().parents[3] / "assets" / "acoustic.pyk"
        stream = pyoko.LipSync(16_000, weights=weights.read_bytes())
        performance = pyoko.Animator()
        performance.set_dialogue("think")
        pcm = array(
            "f", (0.4 * math.sin(i * math.tau * 220 / 16_000) for i in range(800))
        )
        self.assertEqual(stream.lookahead_ticks, 3)
        raw = stream.push(pcm) + stream.flush()
        self.assertEqual([frame.tick for frame in raw], list(range(1, 6)))
        self.assertTrue(
            all(len(frame.vowels) == 5 and frame.level > 0 for frame in raw)
        )
        for frame in raw:
            rendered = performance.step(frame)
            self.assertEqual(rendered.tick, frame.tick)
            self.assertEqual(rendered.level, frame.level)
            self.assertEqual(rendered.dialogue, "thinking")
        performance.reset()
        self.assertEqual(
            performance.step(pyoko.LipSyncFrame(vowels=(1, 0, 0, 0, 0))).tick, 1
        )
        stream.reset()
        stream.push(pcm)
        self.assertEqual(stream.flush()[-1].tick, 5)


class ProfileTests(unittest.TestCase):
    def test_lip_sync_sampling_timed_animation_and_mouth_retargeting(self):
        lip_sync = pyoko.LipSync(16_000, frontend="dsp")
        pcm = array("f", [0.0] * 160 + [0.25] * 160)
        a, b = lip_sync.push(pcm)
        middle = lip_sync.sample(0.015)
        self.assertEqual(middle.tick, a.tick)
        self.assertAlmostEqual(middle.level, (a.level + b.level) / 2)
        animator = pyoko.Animator()
        frame = pyoko.LipSyncFrame(
            tick=42,
            vowels=(0.5, 0.4, 0.2, 0.3, 0.25),
            voice=0.75,
            closure=0.25,
            breath=0.2,
        )
        self.assertEqual(animator.step(frame).tick, 42)
        self.assertEqual(animator.step(pyoko.LipSyncFrame()).tick, 43)
        mapped = pyoko.Profile.live2d().map(frame)
        self.assertEqual(list(mapped), ["ParamMouthOpenY", "ParamMouthForm"])
        self.assertAlmostEqual(mapped["ParamMouthOpenY"], 0.6417)
        self.assertAlmostEqual(mapped["ParamMouthForm"], 0.1775)
        self.assertEqual(pyoko.Profile.live2d(tracks=("face",)).map(frame), {})

    def test_builtin_profiles_select_tracks_in_mapping_order(self):
        frame = pyoko.Character(16_000, frontend="dsp").sample(0.0)
        self.assertEqual(
            list(pyoko.Profile.live2d(tracks=("mouth",)).map(frame)),
            ["ParamMouthOpenY", "ParamMouthForm"],
        )
        self.assertEqual(
            list(pyoko.Profile.vrm0(tracks=("face",)).map(frame)), ["blink", "joy"]
        )
        self.assertEqual(
            list(pyoko.Profile.vrm1(tracks=("body", "mouth")).map(frame)),
            ["aa", "ih", "ou", "ee", "oh", "head.pitch", "head.yaw"],
        )

    def test_custom_json_uses_canonical_weights(self):
        engine = pyoko.Character(16_000, frontend="dsp")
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
        self.assertAlmostEqual(
            profile.map(frame)["seal"], 0.25 + 0.5 * frame.weights["lip_seal"]
        )
