import json
import math
import unittest
from array import array
from pathlib import Path

import pyoko


class LipSyncTests(unittest.TestCase):
    def test_frames_match_across_chunks_and_pcm_formats(self):
        pcm = array(
            "f", (0.4 * math.sin(i * math.tau * 220 / 16_000) for i in range(1_680))
        )
        for frontend in ("micro", "dsp"):
            with self.subTest(frontend=frontend):
                whole = pyoko.LipSync(16_000, frontend=frontend)
                expected = whole.push(list(pcm)) + whole.flush(flush_mode="pad")
                chunked = pyoko.LipSync(16_000, frontend=frontend)
                view = memoryview(pcm)
                interleaved = array("f", [0.0]) * (2 * len(pcm))
                interleaved[::2] = pcm
                frames = chunked.push(view[:329])
                frames += chunked.push(memoryview(interleaved)[658::2])
                frames += chunked.flush(flush_mode="pad")

                self.assertEqual([frame.tick for frame in frames], list(range(1, 12)))
                for actual, reference in zip(frames, expected, strict=True):
                    self.assertIsInstance(actual, pyoko.Frame)
                    self.assertAlmostEqual(actual.seconds, actual.tick / 100)
                    self.assertEqual(actual, reference)
                self.assertNotEqual(frames[0], frames[1])

    def test_flush_modes_and_reset_control_the_clock(self):
        engine = pyoko.LipSync(16_000)
        self.assertEqual(engine.push([0.0] * 240), [])
        self.assertEqual([frame.tick for frame in engine.flush(flush_mode="keep")], [1])
        self.assertEqual([frame.tick for frame in engine.flush()], [2])
        self.assertEqual(engine.flush(), [])
        self.assertEqual(engine.push([0.0] * 160), [])
        self.assertEqual([frame.tick for frame in engine.flush()], [3])
        engine.reset(preserve_cmvn=True)
        self.assertEqual(engine.read().tick, 0)

        engine = pyoko.LipSync(16_000)
        engine.push([0.0] * 240)
        self.assertEqual(
            [frame.tick for frame in engine.flush(flush_mode="discard")], [1]
        )

    def test_controls_take_effect_at_the_scheduled_tick(self):
        stream = pyoko.LipSync(16_000, frontend="dsp")
        engine = pyoko.Animator(persona="lively")
        engine.set_dialogue("think", tick=2)
        engine.set_emotion(surprise=1.0, tick=2)
        engine.set_partner_speaking(True, tick=2)
        first, second = map(engine.step, stream.push([0.0] * 320))
        self.assertEqual((first.dialogue, second.dialogue), ("listening", "thinking"))
        self.assertGreater(second.weights["eye_wide"], first.weights["eye_wide"])
        self.assertGreater(second.weights["smile"], first.weights["smile"])

        self.assertEqual(engine.read().tick, second.tick)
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
        (third,) = map(engine.step, stream.push([0.0] * 160))
        self.assertEqual((third.tick, third.dialogue), (3, "listening"))

    def test_initial_and_runtime_tuning_apply_to_new_frames(self):
        pcm = array("f", [0.05] * 320)
        stream = pyoko.LipSync(16_000, frontend="dsp", input_gain=0.0)
        stream.push(pcm)
        self.assertEqual(stream.read().level, 0.0)
        stream.configure(input_gain=2.0)
        stream.reset()
        stream.push(pcm)
        boosted = stream.read()
        self.assertGreater(boosted.level, 0.0)
        stream.configure()
        stream.configure(input_gain=None)
        stream.reset()
        stream.push(pcm)
        self.assertEqual(stream.read(), boosted)
        with self.assertRaises(ValueError):
            stream.configure(input_gain=-1.0)

        acoustic = pyoko.Frame(vowels=(1, 0, 0, 0, 0), voice=1.0)
        animator = pyoko.Animator(mouth_smoothing=0.5)
        animator.set_dialogue("speak")
        smoothed = animator.step(acoustic)
        self.assertEqual(animator.read(), smoothed)
        self.assertNotEqual(smoothed, acoustic)
        animator.configure()
        animator.configure(mouth_smoothing=None)
        animator.reset()
        animator.set_dialogue("speak")
        self.assertEqual(animator.step(acoustic), smoothed)
        animator.configure(mouth_smoothing=0.0)
        animator.reset()
        animator.set_dialogue("speak")
        unsmoothed = animator.step(acoustic)
        self.assertGreater(unsmoothed.weights["jaw_open"], smoothed.weights["jaw_open"])
        self.assertNotEqual(unsmoothed, smoothed)
        with self.assertRaises(ValueError):
            animator.configure(mouth_smoothing=1.5)

    def test_custom_micro_weights_accept_readable_buffers(self):
        weights = Path(__file__).resolve().parents[3] / "assets" / "acoustic.pyk"
        data = weights.read_bytes()
        interleaved = bytearray(len(data) * 2)
        interleaved[::2] = data
        for buffer in (
            data,
            bytearray(data),
            memoryview(data),
            memoryview(interleaved)[::2],
        ):
            with self.subTest(buffer=type(buffer).__name__):
                engine = pyoko.LipSync(16_000, weights=buffer)
                frames = engine.push([0.0] * 160) + engine.flush()
                self.assertEqual([frame.tick for frame in frames], [1])
        with self.assertRaises(TypeError):
            pyoko.LipSync(16_000, weights=[0])

    def test_lip_sync_and_animator_can_run_separately(self):
        weights = Path(__file__).resolve().parents[3] / "assets" / "acoustic.pyk"
        stream = pyoko.LipSync(16_000, weights=weights.read_bytes())
        performance = pyoko.Animator()
        performance.set_dialogue("think")
        pcm = array(
            "f", (0.4 * math.sin(i * math.tau * 220 / 16_000) for i in range(800))
        )
        self.assertEqual(stream.lookahead_ticks, 3)
        self.assertEqual(stream.sample_rate, 16_000)
        with self.assertRaises(AttributeError):
            stream.sample_rate = 22_050
        self.assertIn("sample_rate=16000", repr(stream))
        self.assertIn('persona="balanced"', repr(performance))
        self.assertIn("Profile(destinations=", repr(pyoko.Profile.live2d()))
        raw = stream.push(pcm) + stream.flush()
        self.assertEqual([frame.tick for frame in raw], list(range(1, 6)))
        self.assertTrue(
            all(len(frame.vowels) == 5 and frame.level > 0 for frame in raw)
        )
        for frame in raw:
            rendered = performance.step(frame)
            self.assertIsInstance(rendered, pyoko.AnimatorFrame)
            self.assertIn(f"AnimatorFrame(tick={frame.tick},", repr(rendered))
            self.assertIn(f"Frame(tick={frame.tick},", repr(frame))
            self.assertEqual(rendered.tick, frame.tick)
            self.assertEqual(rendered.level, frame.level)
            self.assertEqual(rendered.dialogue, "thinking")
        performance.reset()
        self.assertEqual(performance.step(pyoko.Frame(vowels=(1, 0, 0, 0, 0))).tick, 1)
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
        frame = pyoko.Frame(
            tick=42,
            vowels=(0.5, 0.4, 0.2, 0.3, 0.25),
            voice=0.75,
            closure=0.25,
            breath=0.2,
        )
        self.assertEqual(animator.step(frame).tick, 42)
        self.assertEqual(animator.step(pyoko.Frame()).tick, 43)
        mapped = pyoko.Profile.live2d().map(frame)
        self.assertEqual(list(mapped), ["ParamMouthOpenY", "ParamMouthForm"])
        self.assertAlmostEqual(mapped["ParamMouthOpenY"], 0.6417)
        self.assertAlmostEqual(mapped["ParamMouthForm"], 0.1775)
        self.assertEqual(pyoko.Profile.live2d(tracks=("face",)).map(frame), {})

    def test_builtin_profiles_select_tracks_in_mapping_order(self):
        frame = pyoko.Animator().sample(0.0)
        cases = (
            (
                pyoko.Profile.live2d(tracks=("mouth",)),
                ("ParamMouthOpenY", "ParamMouthForm"),
            ),
            (pyoko.Profile.vrm0(tracks=("face",)), ("blink", "joy")),
            (
                pyoko.Profile.vrm1(tracks=("body", "mouth")),
                ("aa", "ih", "ou", "ee", "oh", "head.pitch", "head.yaw"),
            ),
            (pyoko.Profile.vrm1(tracks=()), ()),
        )
        for profile, expected in cases:
            with self.subTest(ids=expected):
                self.assertEqual(profile.ids, expected)
                self.assertEqual(tuple(profile.map(frame)), expected)
        with self.assertRaises(AttributeError):
            cases[0][0].ids = ()

    def test_custom_json_uses_canonical_weights(self):
        engine = pyoko.LipSync(16_000, frontend="dsp")
        (frame,) = map(pyoko.Animator().step, engine.push([0.0] * 160))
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
        self.assertEqual(profile.ids, ("seal",))
        self.assertAlmostEqual(
            profile.map(frame)["seal"], 0.25 + 0.5 * frame.weights["lip_seal"]
        )
