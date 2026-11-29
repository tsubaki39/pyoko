use pyoko::{
    AcousticFrame, ControlError, Dialogue, DialogueEvent, Dsp, Engine, Frame, Frontend, Micro,
    Mouth, Parameter, PartialTick, Performance, Persona, StreamFinished,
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
        let mut whole = Engine::new(rate).unwrap();
        let mut expected = Vec::with_capacity(100);
        whole.push(&pcm, |frame| expected.push(frame)).unwrap();
        whole.flush(|frame| expected.push(frame));
        assert_eq!(expected.len(), 100);
        let mut chunked = Engine::new(rate).unwrap();
        let profile = Profile::vrm1();
        let mut output = vec![0.0; profile.mappings().len()];
        let mut actual = Vec::with_capacity(100);
        ALLOCATIONS.set(Some(0));
        for batch in pcm.chunks(137) {
            chunked
                .push(batch, |frame| {
                    profile.apply(frame, TrackMask::ALL, &mut output);
                    actual.push(frame);
                })
                .unwrap();
        }
        chunked.flush(|frame| {
            profile.apply(frame, TrackMask::ALL, &mut output);
            actual.push(frame);
        });
        let allocations = ALLOCATIONS.replace(None);
        assert_eq!(allocations, Some(0));
        assert_eq!(actual, expected);
        assert_eq!(chunked.frames().current.tick, 100);
        assert!(actual.iter().any(|f| f.get(Parameter::JawOpen) > 0.15));
    }
    let mut dsp = Engine::with_frontend(48_000, Dsp, Persona::Lively).unwrap();
    let pcm = signal(48_000);
    let mut dsp_open = false;
    ALLOCATIONS.set(Some(0));
    dsp.push(&pcm, |frame| {
        dsp_open |= frame.get(Parameter::JawOpen) > 0.15
    })
    .unwrap();
    let allocations = ALLOCATIONS.replace(None);
    assert_eq!(allocations, Some(0));
    assert!(dsp_open);
    assert!(Engine::new(7_999).is_err());
}

#[test]
fn controls_follow_input_ticks_and_finish_handles_partial_audio() {
    fn check(mut engine: Engine<impl Frontend>) {
        let mut frames = Vec::new();
        engine.push(&[0.0; 1_600], |f| frames.push(f)).unwrap();
        engine.event_at(12, DialogueEvent::Listen).unwrap();
        engine.event(DialogueEvent::Think).unwrap();
        engine.push(&[0.0; 80], |f| frames.push(f)).unwrap();
        engine.finish(PartialTick::Pad, |f| frames.push(f));
        assert_eq!(frames.len(), 11);
        assert!(
            frames[..10]
                .iter()
                .all(|f| f.sprite.dialogue == Dialogue::Listening)
        );
        assert_eq!(frames[10].sprite.dialogue, Dialogue::Thinking);
        assert_eq!(engine.push(&[], |_| unreachable!()), Err(StreamFinished));
        assert_eq!(
            engine.event(DialogueEvent::Speak),
            Err(StreamFinished.into())
        );
        engine.finish(PartialTick::Pad, |_| unreachable!());
    }
    check(Engine::with_frontend(16_000, Dsp, Persona::Balanced).unwrap());
    check(Engine::new(16_000).unwrap());

    let mut engine = Engine::with_frontend(22_050, Dsp, Persona::Balanced).unwrap();
    engine.push(&[0.0; 221], |_| {}).unwrap();
    assert_eq!(
        engine.event_at(1, DialogueEvent::Think),
        Err(ControlError::Late)
    );
    engine.finish(PartialTick::Pad, |_| {
        panic!("sample 221 already ends tick 1")
    });
    assert_eq!(engine.frames().current.tick, 1);

    let mut engine = Engine::new(16_000).unwrap();
    engine.push(&[0.0; 240], |_| unreachable!()).unwrap();
    engine.finish(PartialTick::Discard, |_| {});
    assert_eq!(engine.frames().current.tick, 1);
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
        let mut frame = Frame::default();
        frame.values[Parameter::A as usize] = 1.0;
        frame.values[Parameter::LipSeal as usize] = 0.5;
        let mut output = vec![0.0; profile.mappings().len()];
        assert!(profile.apply(frame, TrackMask::ALL, &mut output));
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
    let sound = AcousticFrame {
        vowels: [0.8, 0.0, 0.0, 0.0, 0.0],
        voice: 0.9,
        accent: 0.5,
        ..Default::default()
    };
    let mut performance = Performance::new(Persona::Balanced);
    performance.event(DialogueEvent::Think);
    for _ in 0..30 {
        performance.step(sound);
    }
    assert_eq!(
        performance.frames().current.sprite.dialogue,
        Dialogue::Thinking
    );
    assert!(performance.frames().current.get(Parameter::HeadYaw) > 0.1);
    performance.event(DialogueEvent::Speak);
    for _ in 0..35 {
        performance.step(sound);
    }
    assert_eq!(performance.frames().current.sprite.mouth, Mouth::A);
    performance.event(DialogueEvent::PartnerStarted);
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
    performance.event(DialogueEvent::PartnerStopped);
    performance.event(DialogueEvent::Automatic);
    let spike = AcousticFrame {
        voice: 0.50,
        ..Default::default()
    };
    assert_eq!(performance.step(spike).sprite.dialogue, Dialogue::Listening);
    assert_eq!(performance.step(spike).sprite.dialogue, Dialogue::Listening);
    let quiet = AcousticFrame::default();
    assert_eq!(performance.step(quiet).sprite.dialogue, Dialogue::Listening);
    assert_eq!(performance.step(sound).sprite.dialogue, Dialogue::Listening);
    assert_eq!(performance.step(sound).sprite.dialogue, Dialogue::Speaking);
}

#[test]
fn profiles_mask_and_limit_destinations() {
    let vrm = Profile::vrm1();
    let mut output = vec![-9.0; vrm.mappings().len()];
    let mut frame = Frame::default();
    for vowel in Parameter::VOWELS {
        frame.values[vowel as usize] = 1.0;
    }
    assert!(!vrm.apply(frame, TrackMask::ALL, &mut output[..1]));
    assert!(vrm.apply(frame, TrackMask::NONE.with(Track::Mouth), &mut output));
    assert!((output[..5].iter().sum::<f32>() - 1.0).abs() < 1e-6);
    assert!(output[5..].iter().all(|&x| x == -9.0));
    frame.values[Parameter::LipSeal as usize] = 1.0;
    vrm.apply(frame, TrackMask::ALL, &mut output);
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

    let mut frame = Frame::default();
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
    assert!(profile.apply(frame, TrackMask::NONE.with(Track::Mouth), &mut output));
    for (actual, numerator) in output[..5].iter().zip([10.0, 20.0, 30.0, 32.0, 5.0]) {
        assert!((actual - numerator / 97.0).abs() < 1e-6);
    }
    assert_eq!(output[5..], [-1.0; 4]);

    frame.values[Parameter::LipSeal as usize] = 1.0;
    assert!(profile.apply(frame, TrackMask::ALL, &mut output));
    assert_eq!(output[..5], [0.0; 5]);
    assert_eq!(output[5..], [0.625, 0.375, 11.25, -5.625]);
}
