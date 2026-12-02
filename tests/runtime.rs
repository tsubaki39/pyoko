use pyoko::{
    Animator, AnimatorFrame, Cmvn, ControlError, Dialogue, DialogueMode, FlushMode, Frame,
    FramePair, LipSync, Mouth, Parameter, Persona,
    frontend::{Frontend, Micro, PcmAnalyzer},
    profile::{Profile, Track, TrackMask},
};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};

struct MeasuredAllocator;
thread_local! { static ALLOCATIONS: Cell<Option<usize>> = const { Cell::new(None) }; }

#[global_allocator]
static ALLOCATOR: MeasuredAllocator = MeasuredAllocator;

fn record_allocation() {
    let _ = ALLOCATIONS.try_with(|count| {
        if let Some(n) = count.get() {
            count.set(Some(n + 1));
        }
    });
}

unsafe impl GlobalAlloc for MeasuredAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_allocation();
        unsafe { System.alloc(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, old: Layout, size: usize) -> *mut u8 {
        record_allocation();
        unsafe { System.realloc(ptr, old, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
    }
}

fn signal(rate: u32) -> Vec<f32> {
    (0..rate)
        .map(|i| {
            let t = i as f32 / rate as f32 * std::f32::consts::TAU;
            if i < rate / 10 || i > rate * 4 / 5 {
                0.0
            } else {
                0.18 * (130.0 * t).sin() + 0.20 * (650.0 * t).sin() + 0.09 * (1300.0 * t).sin()
            }
        })
        .collect()
}

#[test]
fn streams_at_audio_clock_without_allocating() {
    for rate in [8_000, 16_000, 22_050, 44_100, 48_000, 192_000] {
        let pcm = signal(rate);
        let mut whole = LipSync::new(rate).unwrap();
        let mut expected = Vec::with_capacity(100);
        let mut animator = Animator::default();
        whole.push(&pcm, |frame| expected.push(animator.step(frame)));
        whole.flush(FlushMode::Keep, |frame| expected.push(animator.step(frame)));
        assert_eq!(expected.len(), 100);
        let mut chunked = LipSync::new(rate).unwrap();
        let profile = Profile::vrm1();
        let mut output = vec![0.0; profile.mappings().len()];
        let mut actual = Vec::with_capacity(100);
        let mut animator = Animator::default();
        ALLOCATIONS.set(Some(0));
        for batch in pcm.chunks(137) {
            chunked.push(batch, |frame| {
                let frame = animator.step(frame);
                profile
                    .apply_animator(frame, TrackMask::ALL, &mut output)
                    .unwrap();
                actual.push(frame);
            });
        }
        chunked.flush(FlushMode::Keep, |frame| {
            let frame = animator.step(frame);
            profile
                .apply_animator(frame, TrackMask::ALL, &mut output)
                .unwrap();
            actual.push(frame);
        });
        let allocations = ALLOCATIONS.replace(None);
        assert_eq!(allocations, Some(0));
        assert_eq!(actual, expected);
        assert_eq!(chunked.frames().current.tick, 100);
        assert!(actual.iter().any(|f| f.get(Parameter::JawOpen) > 0.15));
    }
    let mut dsp = LipSync::dsp(48_000).unwrap();
    let mut animator = Animator::new(Persona::Lively);
    let pcm = signal(48_000);
    let mut dsp_open = false;
    ALLOCATIONS.set(Some(0));
    dsp.push(&pcm, |frame| {
        dsp_open |= animator.step(frame).get(Parameter::JawOpen) > 0.15
    });
    let allocations = ALLOCATIONS.replace(None);
    assert_eq!(allocations, Some(0));
    assert!(dsp_open);
    assert!(LipSync::new(7_999).is_err());
}

#[test]
fn controls_follow_audio_ticks_and_flush_leaves_the_stream_open() {
    fn check(mut stream: LipSync<impl Frontend>) {
        let mut animator = Animator::default();
        let mut frames = Vec::new();
        stream.push(&[0.0; 1_600], |f| frames.push(animator.step(f)));
        animator.set_dialogue_at(12, DialogueMode::Listen).unwrap();
        animator
            .set_dialogue_at(stream.input_ticks() + 1, DialogueMode::Think)
            .unwrap();
        stream.push(&[0.0; 80], |f| frames.push(animator.step(f)));
        stream.flush(FlushMode::Pad, |f| frames.push(animator.step(f)));
        assert_eq!(frames.len(), 11);
        assert!(
            frames[..10]
                .iter()
                .all(|f| f.sprite.dialogue == Dialogue::Listening)
        );
        assert_eq!(frames[10].sprite.dialogue, Dialogue::Thinking);
        assert_eq!(
            animator.set_dialogue_at(11, DialogueMode::Think),
            Err(ControlError::Late)
        );
        stream.flush(FlushMode::Pad, |_| unreachable!());
        stream.push(&[0.0; 160], |f| frames.push(animator.step(f)));
        stream.flush(FlushMode::Keep, |f| frames.push(animator.step(f)));
        assert_eq!(frames[11].tick, 12);
        assert_eq!(frames[11].sprite.dialogue, Dialogue::Listening);
        animator.set_dialogue_at(13, DialogueMode::Speak).unwrap();
        stream.reset(Cmvn::Preserve);
        animator.reset();
        assert_eq!(animator.frames().current, AnimatorFrame::default());
        stream.push(&[0.0; 160], |f| frames.push(animator.step(f)));
        stream.flush(FlushMode::Keep, |f| frames.push(animator.step(f)));
        assert_eq!(frames[12].tick, 1);
        assert_eq!(frames[12].sprite.dialogue, Dialogue::Listening);
        assert_eq!(
            animator
                .step(Frame {
                    tick: 13,
                    ..Frame::default()
                })
                .sprite
                .dialogue,
            Dialogue::Listening
        );
    }
    check(LipSync::dsp(16_000).unwrap());
    check(LipSync::new(16_000).unwrap());

    let mut stream = LipSync::dsp(22_050).unwrap();
    assert_eq!(stream.sample_rate(), 22_050);
    stream.push(&[0.0; 221], |_| {});
    stream.flush(FlushMode::Pad, |_| panic!("sample 221 already ends tick 1"));
    assert_eq!(stream.frames().current.tick, 1);

    let mut stream = LipSync::new(16_000).unwrap();
    stream.push(&[0.0; 240], |_| unreachable!());
    stream.flush(FlushMode::Discard, |_| {});
    assert_eq!(stream.frames().current.tick, 1);
}

#[test]
fn lip_sync_frames_compose_with_animator_and_keep_contiguous_ticks() {
    let weights = include_bytes!("../assets/acoustic.pyk");
    let mut acoustic = LipSync::with_weights(22_050, weights).unwrap();
    let mut bundled = LipSync::new(22_050).unwrap();
    let mut performance = Animator::new(Persona::Lively);
    let pcm = signal(22_050);
    let mut raw = Vec::new();
    let mut expected_raw = Vec::new();

    let mut bundled_animator = Animator::new(Persona::Lively);
    for stream in [&mut acoustic, &mut bundled] {
        assert_eq!(stream.lookahead_ticks(), 3);
    }
    acoustic.push(&pcm, |frame| raw.push(frame));
    bundled.push(&pcm, |frame| expected_raw.push(frame));

    acoustic.flush(FlushMode::Discard, |frame| raw.push(frame));
    bundled.flush(FlushMode::Discard, |frame| expected_raw.push(frame));

    assert_eq!(raw, expected_raw);
    assert_eq!(
        raw.iter().map(|frame| frame.tick).collect::<Vec<_>>(),
        (1..=100).collect::<Vec<_>>()
    );
    assert!(
        raw.iter()
            .any(|frame| frame.level > 0.5 && frame.vowels.iter().any(|&v| v > 0.1))
    );
    for (raw, bundled) in raw.into_iter().zip(expected_raw) {
        assert_eq!(performance.step(raw), bundled_animator.step(bundled));
    }

    acoustic.push(&[0.0; 220], |_| unreachable!());
    acoustic.flush(FlushMode::Keep, |_| unreachable!());
    acoustic.push(&[0.0; 1], |_| unreachable!());
    acoustic.flush(FlushMode::Keep, |frame| assert_eq!(frame.tick, 101));
    acoustic.flush(FlushMode::Keep, |_| unreachable!());
    acoustic.push(&[0.0; 200], |_| unreachable!());
    acoustic.flush(FlushMode::Discard, |_| unreachable!());
    acoustic.push(&[0.0; 220], |_| unreachable!());
    acoustic.flush(FlushMode::Pad, |frame| assert_eq!(frame.tick, 102));
    assert_eq!(acoustic.frames().current.tick, 102);
}

#[test]
fn tuning_applies_in_core_and_survives_resets() {
    let pcm = [0.05_f32; 320];
    let mut stream = LipSync::dsp(16_000).unwrap().with_input_gain(2.0).unwrap();
    let mut reference = LipSync::dsp(16_000).unwrap();
    let scaled = pcm.map(|sample| sample * 2.0);
    stream.push(&pcm, |_| {});
    reference.push(&scaled, |_| {});
    assert_eq!(stream.read(), reference.read());
    assert!(stream.set_input_gain(-1.0).is_err());
    stream.reset(Cmvn::Clear);
    stream.push(&pcm, |_| {});
    assert_eq!(stream.read(), reference.read());

    let input = Frame {
        vowels: [1.0, 0.0, 0.0, 0.0, 0.0],
        voice: 1.0,
        ..Frame::default()
    };
    let mut animator = Animator::default().with_mouth_smoothing(0.5).unwrap();
    let mut unsmoothed = Animator::default();
    for engine in [&mut animator, &mut unsmoothed] {
        engine.set_dialogue(DialogueMode::Speak);
        engine.step(input);
    }
    let smoothed = animator.read();
    assert!(smoothed.get(Parameter::JawOpen) < unsmoothed.read().get(Parameter::JawOpen));
    assert_eq!(smoothed.sprite, unsmoothed.read().sprite);
    assert!(animator.set_mouth_smoothing(f32::NAN).is_err());
    animator.reset();
    animator.set_dialogue(DialogueMode::Speak);
    assert_eq!(animator.step(input), smoothed);
}

#[test]
fn reset_can_keep_only_the_cmvn_statistics() {
    let rate = 44_100;
    let mut analyzer = PcmAnalyzer::new(rate).unwrap();
    analyzer.push(&signal(rate), |_| {});
    analyzer.push(&[0.4; 100], |_| unreachable!());
    let pcm: Vec<_> = (0..441).map(|i| 0.3 * (i as f32 * 0.15).sin()).collect();
    let mut preserved = Vec::new();
    let mut cleared = Vec::new();
    let mut fresh = Vec::new();
    analyzer.reset(Cmvn::Preserve);
    analyzer.push(&pcm, |row| preserved.push(*row));
    analyzer.reset(Cmvn::Clear);
    analyzer.push(&pcm, |row| cleared.push(*row));
    PcmAnalyzer::new(rate)
        .unwrap()
        .push(&pcm, |row| fresh.push(*row));
    assert_eq!(cleared, fresh);
    assert_ne!(preserved[0][..32], cleared[0][..32]);
    assert_eq!(preserved[0][64..], cleared[0][64..]);
}

#[test]
fn lip_sync_pair_interpolates_channels_and_animator_follows_input_time() {
    let a = Frame {
        tick: 10,
        vowels: [0.0, 0.25, 0.5, 0.75, 1.0],
        voice: 0.0,
        closure: 0.5,
        accent: 0.25,
        breath: 0.75,
        level: 1.0,
    };
    let b = Frame {
        tick: 12,
        vowels: [1.0, 0.75, 0.5, 0.25, 0.0],
        voice: 1.0,
        closure: 0.0,
        accent: 0.75,
        breath: 0.25,
        level: 0.0,
    };
    let pair = FramePair {
        previous: a,
        current: b,
    };
    assert_eq!(pair.sample(0.0), a);
    assert_eq!(pair.sample(b.seconds()), b);
    let middle = pair.sample((a.seconds() + b.seconds()) / 2.0);
    assert_eq!(middle.vowels, [0.5; 5]);
    assert_eq!((middle.tick, middle.voice, middle.closure), (10, 0.5, 0.25));
    assert_eq!(
        (middle.accent, middle.breath, middle.level),
        (0.5, 0.5, 0.5)
    );

    let mut animator = Animator::new(Persona::Balanced);
    assert_eq!(animator.step(a).tick, 10);
    assert_eq!(animator.step(b).tick, 12);
    assert_eq!(animator.frames().sample(0.11).tick, 10);
    assert_eq!(animator.step(Frame::default()).tick, 13);
    assert_eq!(animator.step(a).tick, 10);
    assert_eq!(animator.frames().sample(1.0).tick, 10);
}

#[test]
fn profiles_retarget_lip_sync_only_to_mouth_slots() {
    let voice = Frame {
        vowels: [0.5, 0.4, 0.2, 0.3, 0.25],
        voice: 0.75,
        closure: 0.25,
        breath: 0.2,
        ..Frame::default()
    };
    let live2d = Profile::live2d();
    let mut values = vec![-1.0; live2d.mappings().len()];
    let error = live2d.apply(voice, &mut values[..1]).unwrap_err();
    assert_eq!(error.required, live2d.mappings().len());
    assert_eq!(error.provided, 1);
    assert!(values.iter().all(|&value| value == -1.0));
    live2d.apply(voice, &mut values).unwrap();
    assert!((values[0] - 0.6417).abs() < 1e-6);
    assert!((values[1] - 0.1775).abs() < 1e-6);
    assert!(values[2..].iter().all(|&value| value == -1.0));
    let vrm = Profile::vrm1();
    values.fill(-1.0);
    values.resize(vrm.mappings().len(), -1.0);
    vrm.apply(voice, &mut values).unwrap();
    assert!((values[..5].iter().sum::<f32>() - 1.0).abs() < 1e-6);
    assert!(values[5..].iter().all(|&value| value == -1.0));
}

#[cfg(feature = "profiles")]
#[test]
fn profile_json_uses_the_shared_validation_contract() {
    let cases: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/profile-contract.json")).unwrap();
    for case in cases.as_array().unwrap() {
        let profile = Profile::from_json(&serde_json::to_vec(&case["profile"]).unwrap());
        let Some(expected) = case["expected"].as_array() else {
            assert!(profile.is_err(), "{}", case["name"]);
            continue;
        };
        let profile = profile.unwrap();
        let mut frame = AnimatorFrame::default();
        frame.values[Parameter::A as usize] = 1.0;
        frame.values[Parameter::LipSeal as usize] = 0.5;
        let mut output = vec![0.0; profile.mappings().len()];
        profile
            .apply_animator(frame, TrackMask::ALL, &mut output)
            .unwrap();
        assert_eq!(
            output,
            expected
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn interrupt_releases_the_jaw_and_render_preserves_discrete_transition() {
    let sound = Frame {
        vowels: [0.8, 0.0, 0.0, 0.0, 0.0],
        voice: 0.9,
        accent: 0.5,
        ..Default::default()
    };
    let mut performance = Animator::new(Persona::Balanced);
    performance.set_dialogue(DialogueMode::Think);
    for _ in 0..30 {
        performance.step(sound);
    }
    assert_eq!(
        performance.frames().current.sprite.dialogue,
        Dialogue::Thinking
    );
    assert!(performance.frames().current.get(Parameter::HeadYaw) > 0.1);
    performance.set_dialogue(DialogueMode::Speak);
    for _ in 0..35 {
        performance.step(sound);
    }
    assert_eq!(performance.frames().current.sprite.mouth, Mouth::A);
    performance.set_partner_speaking(true);
    let interrupted = performance.step(sound);
    let pair = performance.frames();
    assert_eq!(interrupted.sprite.dialogue, Dialogue::Recovering);
    let middle = pair.sample((pair.previous.seconds() + interrupted.seconds()) / 2.0);
    assert_eq!(middle.sprite.dialogue, Dialogue::Speaking);
    assert_eq!(
        pair.sample(interrupted.seconds()).sprite.dialogue,
        Dialogue::Recovering
    );
    assert!(middle.get(Parameter::JawOpen) >= interrupted.get(Parameter::JawOpen));
    for _ in 0..20 {
        performance.step(sound);
    }
    assert_eq!(
        performance.frames().current.sprite.dialogue,
        Dialogue::Listening
    );
    assert_eq!(performance.frames().current.sprite.mouth, Mouth::Closed);
    performance.set_partner_speaking(false);
    performance.set_dialogue(DialogueMode::Automatic);
    let spike = Frame {
        voice: 0.50,
        ..Default::default()
    };
    assert_eq!(performance.step(spike).sprite.dialogue, Dialogue::Listening);
    assert_eq!(performance.step(spike).sprite.dialogue, Dialogue::Listening);
    let quiet = Frame::default();
    assert_eq!(performance.step(quiet).sprite.dialogue, Dialogue::Listening);
    assert_eq!(performance.step(sound).sprite.dialogue, Dialogue::Listening);
    assert_eq!(performance.step(sound).sprite.dialogue, Dialogue::Speaking);
}

#[test]
fn profiles_mask_and_limit_destinations() {
    let vrm = Profile::vrm1();
    let mut output = vec![-9.0; vrm.mappings().len()];
    let mut frame = AnimatorFrame::default();
    for vowel in Parameter::VOWELS {
        frame.values[vowel as usize] = 1.0;
    }
    let error = vrm
        .apply_animator(frame, TrackMask::ALL, &mut output[..1])
        .unwrap_err();
    assert_eq!(error.required, vrm.mappings().len());
    assert_eq!(error.provided, 1);
    assert!(output.iter().all(|&value| value == -9.0));
    vrm.apply_animator(frame, TrackMask::NONE.with(Track::Mouth), &mut output)
        .unwrap();
    assert!((output[..5].iter().sum::<f32>() - 1.0).abs() < 1e-6);
    assert!(output[5..].iter().all(|&x| x == -9.0));
    frame.values[Parameter::LipSeal as usize] = 1.0;
    vrm.apply_animator(frame, TrackMask::ALL, &mut output)
        .unwrap();
    assert_eq!(&output[..5], &[0.0; 5]);
    assert!(Micro::from_bytes(b"PYK1").is_err());
    assert!(Micro::from_bytes(b"PYK2").is_err());
    assert!(Micro::from_bytes(b"PYK3").is_err());
    assert!(Micro::from_bytes(b"PYK4").is_err());
    assert!(Micro::from_bytes(b"PYK5").is_err());
    assert!(Micro::from_bytes(b"PYK6").is_err());
    assert!(Micro::from_bytes(b"PYKO").is_err());
    let valid = include_bytes!("../assets/acoustic.pyk");
    let mut bad_ver = valid.to_vec();
    bad_ver[4] = 2;
    assert!(Micro::from_bytes(&bad_ver).is_err());
    let mut bad_grp = valid.to_vec();
    bad_grp[5] = 16;
    assert!(Micro::from_bytes(&bad_grp).is_err());
    let mut bad_scale = valid.to_vec();
    bad_scale[18..20].copy_from_slice(&0x7e00_u16.to_le_bytes());
    assert!(Micro::from_bytes(&bad_scale).is_err());
}

#[test]
fn vrm0_retargets_legacy_preset_names() {
    fn ids(profile: &Profile) -> Vec<&str> {
        profile
            .mappings()
            .iter()
            .map(|mapping| mapping.id.as_str())
            .collect()
    }

    let profile = Profile::vrm0();
    assert_eq!(
        ids(&profile),
        [
            "a",
            "i",
            "u",
            "e",
            "o",
            "blink",
            "joy",
            "head.pitch",
            "head.yaw"
        ]
    );
    assert_eq!(
        ids(&Profile::vrm1()),
        [
            "aa",
            "ih",
            "ou",
            "ee",
            "oh",
            "blink",
            "happy",
            "surprised",
            "head.pitch",
            "head.yaw",
        ]
    );

    let mut frame = AnimatorFrame::default();
    for (vowel, value) in Parameter::VOWELS
        .into_iter()
        .zip([0.25, 0.5, 0.75, 1.0, 0.125])
    {
        frame.values[vowel as usize] = value;
    }
    frame.values[Parameter::Blink as usize] = 0.625;
    frame.values[Parameter::Smile as usize] = 0.375;
    frame.values[Parameter::HeadPitch as usize] = 0.5;
    frame.values[Parameter::HeadYaw as usize] = -0.25;

    let mut output = [-1.0; 9];
    profile
        .apply_animator(frame, TrackMask::NONE.with(Track::Mouth), &mut output)
        .unwrap();
    for (actual, numerator) in output[..5].iter().zip([10.0, 20.0, 30.0, 32.0, 5.0]) {
        assert!((actual - numerator / 97.0).abs() < 1e-6);
    }
    assert_eq!(output[5..], [-1.0; 4]);

    frame.values[Parameter::LipSeal as usize] = 1.0;
    profile
        .apply_animator(frame, TrackMask::ALL, &mut output)
        .unwrap();
    assert_eq!(output[..5], [0.0; 5]);
    assert_eq!(output[5..], [0.625, 0.375, 11.25, -5.625]);
}
