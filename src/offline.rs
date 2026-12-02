//! Offline compiler. Timed cues and lookahead are applied before the same spring kernel.

mod export;

use crate::{
    Animator, AnimatorFrame, DialogueMode, FlushMode, Frame, LipSync, Parameter, Persona,
    frontend::{Frontend, complete_ticks, samples_for_tick},
    rig::{TICK_HZ, TICK_SECONDS},
};
use serde::{Deserialize, Serialize};
use std::{error::Error, path::Path};

#[derive(Clone, Copy, Debug)]
pub struct CompileOptions {
    pub persona: Persona,
    pub input_gain: f32,
    pub mouth_smoothing: f32,
    pub lookahead_ticks: u8,
    pub tail_ticks: u16,
    pub flush_mode: FlushMode,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            persona: Persona::Balanced,
            input_gain: 1.0,
            mouth_smoothing: 0.0,
            lookahead_ticks: 1,
            tail_ticks: 18,
            flush_mode: FlushMode::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Viseme {
    A,
    I,
    U,
    E,
    O,
    Closed,
    Breath,
}

/// A timed cue in input audio seconds. JSON requires `start` and `end`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Cue {
    pub start: f64,
    pub end: f64,
    #[serde(default)]
    pub text: String,
    pub viseme: Option<Viseme>,
    /// Blend strength from zero to one. Defaults to one in JSON.
    #[serde(default = "full_strength")]
    pub strength: f32,
}

const fn full_strength() -> f32 {
    1.0
}

/// A dialogue event at `at` seconds from the start of the input audio.
/// JSON uses snake-case event names such as `speak` or `partner_started`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct TimedEvent {
    pub at: f64,
    pub event: AlignmentEvent,
}

/// A dialogue or partner action recorded in an offline alignment.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlignmentEvent {
    Automatic,
    Listen,
    Think,
    Speak,
    Interrupt,
    PartnerStarted,
    PartnerStopped,
}

impl AlignmentEvent {
    fn apply(self, animator: &mut Animator) {
        match self {
            Self::Automatic => animator.set_dialogue(DialogueMode::Automatic),
            Self::Listen => animator.set_dialogue(DialogueMode::Listen),
            Self::Think => animator.set_dialogue(DialogueMode::Think),
            Self::Speak => animator.set_dialogue(DialogueMode::Speak),
            Self::Interrupt => animator.set_dialogue(DialogueMode::Interrupt),
            Self::PartnerStarted => animator.set_partner_speaking(true),
            Self::PartnerStopped => animator.set_partner_speaking(false),
        }
    }
}

/// Optional transcript, cues, and events for offline animation.
/// Cues must be ordered and disjoint. Events must be ordered by time.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Alignment {
    pub transcript: Option<String>,
    #[serde(default)]
    pub cues: Vec<Cue>,
    #[serde(default)]
    pub events: Vec<TimedEvent>,
}

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct CompileError(&'static str);

impl Alignment {
    fn validate(&self, duration: f64) -> Result<(), CompileError> {
        let mut previous = 0.0;
        for c in &self.cues {
            if !c.start.is_finite()
                || !c.end.is_finite()
                || c.start < previous
                || c.end <= c.start
                || c.end > duration + 1e-9
                || !(0.0..=1.0).contains(&c.strength)
            {
                return Err(CompileError(
                    "alignment cues must be ordered, disjoint and within the PCM duration",
                ));
            }
            previous = c.end;
        }
        previous = 0.0;
        for event in &self.events {
            if !event.at.is_finite() || event.at < previous || event.at > duration + 1e-9 {
                return Err(CompileError(
                    "alignment events must be ordered and within the PCM duration",
                ));
            }
            previous = event.at;
        }
        Ok(())
    }
}

pub struct Clip {
    frames: Vec<AnimatorFrame>,
    source_seconds: f64,
    alignment: Alignment,
}

/// JSON animation exported by [`Clip::ir`].
#[derive(Serialize, Deserialize)]
pub struct AnimationIr {
    /// Format version. The exporter writes version 1.
    pub version: u32,
    pub ticks_per_second: u32,
    pub source_seconds: f64,
    pub duration_seconds: f64,
    pub parameters: Vec<String>,
    /// Keyframes with discrete states and continuous values in `parameters` order.
    pub keyframes: Vec<AnimatorFrame>,
    pub alignment: Alignment,
}

impl Clip {
    #[must_use]
    pub fn frames(&self) -> &[AnimatorFrame] {
        &self.frames
    }

    #[must_use]
    pub fn duration_seconds(&self) -> f64 {
        self.frames.last().unwrap().seconds()
    }

    /// Error tolerance is in normalized canonical units.
    pub fn ir(&self, tolerance: f32) -> Result<AnimationIr, CompileError> {
        validate_tolerance(tolerance)?;
        let required = |i: usize| self.frames[i - 1].sprite != self.frames[i].sprite;
        let indices = thin(self.frames.len(), tolerance, required, |a, b, i| {
            let mix = (i - a) as f32 / (b - a) as f32;
            Parameter::ALL
                .into_iter()
                .map(|p| {
                    let start = self.frames[a].get(p);
                    (start + (self.frames[b].get(p) - start) * mix - self.frames[i].get(p)).abs()
                })
                .fold(0.0, f32::max)
        });
        Ok(AnimationIr {
            version: 1,
            ticks_per_second: TICK_HZ,
            source_seconds: self.source_seconds,
            duration_seconds: self.duration_seconds(),
            parameters: Parameter::NAMES.map(str::to_owned).into(),
            keyframes: indices.into_iter().map(|i| self.frames[i]).collect(),
            alignment: self.alignment.clone(),
        })
    }
}

pub fn compile<F: Frontend>(
    pcm: &[f32],
    sample_rate: u32,
    frontend: F,
    options: CompileOptions,
    alignment: Alignment,
) -> Result<Clip, Box<dyn Error>> {
    let mut acoustic =
        LipSync::with_frontend(sample_rate, frontend)?.with_input_gain(options.input_gain)?;
    let mut performance =
        Animator::new(options.persona).with_mouth_smoothing(options.mouth_smoothing)?;
    if pcm.is_empty() {
        return Err(CompileError("PCM is empty").into());
    }
    if options.lookahead_ticks > 50 || options.tail_ticks > 1000 {
        return Err(CompileError("lookahead is limited to 500 ms and the tail to 10 s").into());
    }
    let source_seconds = pcm.len() as f64 / f64::from(sample_rate);
    alignment.validate(source_seconds)?;
    let complete = complete_ticks(pcm.len() as u64, sample_rate);
    let boundary = samples_for_tick(complete, sample_rate) as usize;
    let pcm = match options.flush_mode {
        FlushMode::Pad => pcm,
        FlushMode::Discard | FlushMode::Keep => &pcm[..boundary],
    };
    let mut measured = Vec::with_capacity(
        complete as usize + usize::from(boundary != pcm.len()) + usize::from(options.tail_ticks),
    );
    acoustic.push(pcm, |f| measured.push(f));
    acoustic.pad_to_tick(options.tail_ticks, |f| measured.push(f));
    acoustic.flush(FlushMode::Keep, |f| measured.push(f));
    let mut frames = Vec::with_capacity(measured.len() + 1);
    frames.push(AnimatorFrame::default());
    let mut events = alignment.events.iter().peekable();
    let mut cues = alignment.cues.iter().peekable();
    for (i, &current) in measured.iter().enumerate() {
        let mut value = current;
        let lookahead = usize::from(options.lookahead_ticks);
        if lookahead != 0 {
            let end = (i + 1 + lookahead).min(measured.len());
            let upcoming = current.voice > 0.06
                || measured[i + 1..end]
                    .iter()
                    .any(|future| future.voice > 0.18 || future.closure > 0.45);
            if upcoming {
                for (j, future) in measured[i + 1..end].iter().enumerate() {
                    let weight = 0.30 * (1.0 - j as f32 / lookahead as f32);
                    value.closure = value.closure.max(weight * future.closure);
                    let vowel_weight = if current.voice > 0.06 {
                        weight
                    } else {
                        0.5 * weight
                    };
                    for k in 0..5 {
                        value.vowels[k] = value.vowels[k].max(vowel_weight * future.vowels[k]);
                    }
                }
            }
        }
        let time = (i + 1) as f64 * TICK_SECONDS;
        while events.peek().is_some_and(|event| event.at <= time) {
            events.next().unwrap().event.apply(&mut performance);
        }
        let center = time - TICK_SECONDS / 2.0;
        while cues.peek().is_some_and(|cue| cue.end <= center) {
            cues.next();
        }
        if let Some(cue) = cues.peek().filter(|cue| cue.start <= center) {
            apply_cue(&mut value, cue, center);
        }
        frames.push(performance.step(value));
    }
    Ok(Clip {
        frames,
        source_seconds,
        alignment,
    })
}

fn text_viseme(text: &str) -> Option<Viseme> {
    let trimmed = text.trim();
    if trimmed.eq_ignore_ascii_case("a") {
        return Some(Viseme::A);
    }
    if trimmed.eq_ignore_ascii_case("i") {
        return Some(Viseme::I);
    }
    if trimmed.eq_ignore_ascii_case("u") {
        return Some(Viseme::U);
    }
    if trimmed.eq_ignore_ascii_case("e") {
        return Some(Viseme::E);
    }
    if trimmed.eq_ignore_ascii_case("o") {
        return Some(Viseme::O);
    }
    if trimmed.eq_ignore_ascii_case("b")
        || trimmed.eq_ignore_ascii_case("p")
        || trimmed.eq_ignore_ascii_case("m")
    {
        return Some(Viseme::Closed);
    }
    let mut chars = trimmed.chars();
    let ch = chars.next()?;
    if chars.next().is_some() {
        return None;
    }
    let hira = match ch {
        '\u{30A1}'..='\u{30F6}' => char::from_u32(ch as u32 - 0x60)?,
        _ => ch,
    };
    match hira {
        'あ' | 'ぁ' | 'か' | 'が' | 'さ' | 'ざ' | 'た' | 'だ' | 'な' | 'は' | 'ば' | 'ぱ'
        | 'ま' | 'や' | 'ゃ' | 'ら' | 'わ' => Some(Viseme::A),
        'い' | 'ぃ' | 'き' | 'ぎ' | 'し' | 'じ' | 'ち' | 'ぢ' | 'に' | 'ひ' | 'び' | 'ぴ'
        | 'み' | 'り' => Some(Viseme::I),
        'う' | 'ぅ' | 'く' | 'ぐ' | 'す' | 'ず' | 'つ' | 'づ' | 'ぬ' | 'ふ' | 'ぶ' | 'ぷ'
        | 'む' | 'ゆ' | 'ゅ' | 'る' | 'ゔ' => Some(Viseme::U),
        'え' | 'ぇ' | 'け' | 'げ' | 'せ' | 'ぜ' | 'て' | 'で' | 'ね' | 'へ' | 'べ' | 'ぺ'
        | 'め' | 'れ' => Some(Viseme::E),
        'お' | 'ぉ' | 'こ' | 'ご' | 'そ' | 'ぞ' | 'と' | 'ど' | 'の' | 'ほ' | 'ぼ' | 'ぽ'
        | 'も' | 'よ' | 'ょ' | 'ろ' | 'を' => Some(Viseme::O),
        'ん' | 'っ' => Some(Viseme::Closed),
        _ => None,
    }
}

fn apply_cue(value: &mut Frame, cue: &Cue, time: f64) {
    let shape = cue.viseme.or_else(|| text_viseme(&cue.text));
    let ramp = (0.015_f64).min((cue.end - cue.start) / 2.0);
    let blend =
        cue.strength * ((time - cue.start).min(cue.end - time) / ramp).clamp(0.0, 1.0) as f32;
    match shape {
        Some(Viseme::Closed) => value.closure += (1.0 - value.closure) * blend,
        Some(Viseme::Breath) => value.breath += (0.75 - value.breath) * blend,
        Some(vowel) => {
            let index = match vowel {
                Viseme::A => 0,
                Viseme::I => 1,
                Viseme::U => 2,
                Viseme::E => 3,
                Viseme::O => 4,
                _ => unreachable!(),
            };
            value.voice = value.voice.max(0.7 * blend);
            for (i, v) in value.vowels.iter_mut().enumerate() {
                let target = if i == index { value.voice } else { 0.0 };
                *v += (target - *v) * blend;
            }
        }
        None => {}
    }
}

pub fn read_wav(path: impl AsRef<Path>) -> Result<(Vec<f32>, u32), Box<dyn Error>> {
    let mut wav = hound::WavReader::open(path)?;
    let spec = wav.spec();
    if spec.channels == 0 || spec.bits_per_sample == 0 {
        return Err(CompileError("invalid WAV channel or sample width").into());
    }
    let channels = usize::from(spec.channels);
    let mut mono = Vec::with_capacity(wav.len() as usize / channels);
    let mut collect =
        |samples: &mut dyn Iterator<Item = Result<f32, hound::Error>>| -> Result<(), hound::Error> {
            let mut count = 0;
            let mut sum = 0.0;
            for sample in samples {
                let value = sample?;
                if value.is_finite() {
                    sum += value.clamp(-1.0, 1.0);
                }
                count += 1;
                if count == channels {
                    mono.push(sum / channels as f32);
                    count = 0;
                    sum = 0.0;
                }
            }
            if count != 0 {
                return Err(hound::Error::FormatError("incomplete PCM frame"));
            }
            Ok(())
        };
    if spec.sample_format == hound::SampleFormat::Float {
        collect(&mut wav.samples::<f32>())?;
    } else {
        let scale = 2.0_f32.powi(i32::from(spec.bits_per_sample) - 1);
        collect(&mut wav.samples::<i32>().map(|s| s.map(|x| x as f32 / scale)))?;
    }
    Ok((mono, spec.sample_rate))
}

fn validate_tolerance(tolerance: f32) -> Result<(), CompileError> {
    if !tolerance.is_finite() || tolerance < 0.0 {
        Err(CompileError(
            "keyframe tolerance must be finite and nonnegative",
        ))
    } else {
        Ok(())
    }
}

fn thin(
    len: usize,
    tolerance: f32,
    required: impl Fn(usize) -> bool,
    error: impl Fn(usize, usize, usize) -> f32,
) -> Vec<usize> {
    let mut keep: Vec<_> = (0..len)
        .map(|i| i == 0 || i == len - 1 || required(i))
        .collect();
    let anchors: Vec<_> = (0..len).filter(|&i| keep[i]).collect();
    let mut work: Vec<_> = anchors.windows(2).map(|i| (i[0], i[1])).collect();
    while let Some((a, b)) = work.pop() {
        let mut worst = (tolerance, 0);
        for i in a + 1..b {
            let e = error(a, b, i);
            if e > worst.0 {
                worst = (e, i);
            }
        }
        let index = worst.1;
        if index != 0 {
            keep[index] = true;
            work.extend([(a, index), (index, b)]);
        }
    }
    (0..len).filter(|&i| keep[i]).collect()
}
