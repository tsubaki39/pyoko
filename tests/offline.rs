#![cfg(feature = "offline")]

use pyoko::{
    Animator, Dialogue, FlushMode, LipSync, Mouth, Persona,
    frontend::Dsp,
    offline::{Alignment, AlignmentEvent, CompileOptions, Cue, TimedEvent, Viseme, compile},
    profile::{Profile, Track, TrackMask},
};
use std::process::Command;

#[test]
fn cli_requires_an_explicit_vrm_version() {
    let [vrm0, vrm1] = ["vrm0", "vrm1"].map(|name| {
        let output = Command::new(env!("CARGO_BIN_EXE_pyoko"))
            .args(["profile", name])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        output.stdout
    });
    let loaded = Profile::from_json(&vrm0).unwrap();
    assert_eq!(loaded.mappings().len(), 9);
    assert_eq!(loaded.mappings()[0].id, "a");
    assert_eq!(loaded.mappings()[6].id, "joy");
    let loaded = Profile::from_json(&vrm1).unwrap();
    assert_eq!(loaded.mappings().len(), 10);
    assert_eq!(loaded.mappings()[0].id, "aa");
    assert_eq!(loaded.mappings()[6].id, "happy");

    let output = Command::new(env!("CARGO_BIN_EXE_pyoko"))
        .args(["profile", "vrm"])
        .output()
        .unwrap();
    assert!(!output.status.success());
}

#[test]
fn zero_lookahead_matches_live_and_exports_three_formats() {
    let pcm: Vec<_> = (0..22_050)
        .map(|i| (i as f32 * 0.036).sin() * 0.35)
        .collect();
    let options = CompileOptions {
        persona: Persona::Balanced,
        lookahead_ticks: 0,
        tail_ticks: 0,
        flush_mode: FlushMode::Pad,
        ..Default::default()
    };
    let clip = compile(&pcm, 22_050, Dsp, options, Alignment::default()).unwrap();
    let mut live = LipSync::dsp(22_050).unwrap();
    let mut animator = Animator::default();
    let mut streamed = vec![animator.frames().current];
    live.push(&pcm, |frame| streamed.push(animator.step(frame)));
    assert_eq!(clip.frames(), streamed);
    let ir = clip.ir(0.012).unwrap();
    assert!(ir.keyframes.len() < clip.frames().len());
    assert_eq!(ir.keyframes.last().unwrap().tick, 100);
    let motion = clip
        .motion3(&Profile::live2d(), TrackMask::ALL, 0.012)
        .unwrap();
    let curves = motion["Curves"].as_array().unwrap();
    let segment_count: usize = curves
        .iter()
        .map(|curve| (curve["Segments"].as_array().unwrap().len() - 2) / 3)
        .sum();
    assert_eq!(motion["Meta"]["TotalSegmentCount"], segment_count);
    assert_eq!(
        motion["Meta"]["TotalPointCount"],
        segment_count + curves.len()
    );
    let vrma = clip.vrma(&Profile::vrm1(), TrackMask::ALL, 0.012).unwrap();
    for profile in [
        Profile::vrm0(),
        Profile::from_json(&serde_json::to_vec(&pyoko::profile::ProfileSpec::vrm0()).unwrap())
            .unwrap(),
    ] {
        let error = clip.vrma(&profile, TrackMask::ALL, 0.012).unwrap_err();
        assert!(error.to_string().contains("use the vrm1 preset"));
    }
    assert_eq!(&vrma[..4], b"glTF");
    assert_eq!(
        u32::from_le_bytes(vrma[8..12].try_into().unwrap()) as usize,
        vrma.len()
    );
    let json_len = u32::from_le_bytes(vrma[12..16].try_into().unwrap()) as usize;
    let json: serde_json::Value = serde_json::from_slice(&vrma[20..20 + json_len]).unwrap();
    let extension = &json["extensions"]["VRMC_vrm_animation"];
    assert_eq!(extension["specVersion"], "1.0");
    assert!(extension["expressions"]["preset"]["ih"]["node"].is_number());
    assert!(extension["humanoid"]["humanBones"]["head"]["node"].is_number());
    assert_eq!(
        json["animations"][0]["channels"].as_array().unwrap().len(),
        9
    );
}

#[test]
fn cli_reports_compilation_failure_as_json() {
    let output = Command::new(env!("CARGO_BIN_EXE_pyoko"))
        .args(["compile", "unused.wav", "invalid.ext", "--machine-readable"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    let values: Vec<serde_json::Value> = String::from_utf8(output.stderr)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(values[0]["type"], "start");
    assert_eq!(values[1]["type"], "failure");
    assert!(
        values[1]["reason"]
            .as_str()
            .unwrap()
            .contains("output must end")
    );
}

#[test]
fn alignment_drives_visemes_and_keeps_discrete_transition_times() {
    let clip = compile(
        &[0.0; 8_000],
        16_000,
        Dsp,
        CompileOptions {
            tail_ticks: 0,
            ..Default::default()
        },
        Alignment {
            transcript: Some("あ".into()),
            cues: vec![Cue {
                start: 0.0,
                end: 0.30,
                text: "あ".into(),
                viseme: Some(Viseme::A),
                strength: 1.0,
            }],
            events: vec![TimedEvent {
                at: 0.31,
                event: AlignmentEvent::Interrupt,
            }],
        },
    )
    .unwrap();
    assert!(clip.frames().iter().any(|f| f.sprite.mouth == Mouth::A));
    let ir = clip.ir(1.0).unwrap();
    assert!(
        ir.keyframes
            .iter()
            .any(|f| f.tick == 31 && f.sprite.dialogue == Dialogue::Recovering)
    );
    let mouth_only = TrackMask::NONE.with(Track::Mouth);
    assert_eq!(
        clip.motion3(&Profile::live2d(), mouth_only, 0.01).unwrap()["Meta"]["CurveCount"],
        2
    );
}

#[test]
fn kana_syllable_cues_drive_vowels_and_nasal_closure() {
    let clip = compile(
        &[0.0; 9_600],
        16_000,
        Dsp,
        CompileOptions {
            tail_ticks: 0,
            ..Default::default()
        },
        Alignment {
            transcript: Some("かん".into()),
            cues: vec![
                Cue {
                    start: 0.02,
                    end: 0.30,
                    text: "か".into(),
                    viseme: None,
                    strength: 1.0,
                },
                Cue {
                    start: 0.32,
                    end: 0.55,
                    text: "ん".into(),
                    viseme: None,
                    strength: 1.0,
                },
            ],
            events: vec![],
        },
    )
    .unwrap();
    assert!(
        clip.frames()[15..30]
            .iter()
            .any(|f| f.sprite.mouth == Mouth::A)
    );
    assert!(clip.frames().last().unwrap().get(pyoko::Parameter::LipSeal) > 0.5);
}
