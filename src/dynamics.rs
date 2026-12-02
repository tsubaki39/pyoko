use std::collections::VecDeque;

use crate::rig::{
    AnimatorFrame, AnimatorFramePair, Dialogue, Mouth, PARAMETER_COUNT, Parameter, Sprite,
    TICK_SECONDS, jaw_open, unit,
};
use crate::{Frame, TuningError};

#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "offline", derive(clap::ValueEnum))]
#[cfg_attr(feature = "offline", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "offline", serde(rename_all = "snake_case"))]
pub enum Persona {
    #[default]
    Balanced,
    Lively,
    Reserved,
}

impl TryFrom<u32> for Persona {
    type Error = ();

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Balanced),
            1 => Ok(Self::Lively),
            2 => Ok(Self::Reserved),
            _ => Err(()),
        }
    }
}

/// Continuous expression baseline. Inputs are normalized to [0, 1].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Emotion {
    pub warmth: f32,
    pub tension: f32,
    pub surprise: f32,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DialogueMode {
    #[default]
    Automatic,
    Listen,
    Think,
    Speak,
    Interrupt,
}

impl TryFrom<u32> for DialogueMode {
    type Error = ();

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Automatic),
            1 => Ok(Self::Listen),
            2 => Ok(Self::Think),
            3 => Ok(Self::Speak),
            4 => Ok(Self::Interrupt),
            _ => Err(()),
        }
    }
}

const CONTROL_CAPACITY: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ControlError {
    #[error("the control tick has already been emitted")]
    Late,
    #[error("the animation control queue is full")]
    Full,
}

#[derive(Clone, Copy)]
enum Control {
    Dialogue(DialogueMode),
    PartnerSpeaking(bool),
    Emotion(Emotion),
}

#[derive(Clone, Copy)]
struct Spring {
    position: f32,
    velocity: f32,
    transform: [f32; 4],
}

impl Spring {
    fn new(hz: f32, damping: f32) -> Self {
        let w = std::f32::consts::TAU * hz;
        let a = w * damping;
        let dt = TICK_SECONDS as f32;
        let discriminant = w * w - a * a;
        let (cosine, sine) = if discriminant.abs() < 0.01 {
            (1.0, dt)
        } else {
            let b = discriminant.abs().sqrt();
            if discriminant > 0.0 {
                ((b * dt).cos(), (b * dt).sin() / b)
            } else {
                ((b * dt).cosh(), (b * dt).sinh() / b)
            }
        };
        let decay = (-a * dt).exp();
        Self {
            position: 0.0,
            velocity: 0.0,
            transform: [
                decay * (cosine + a * sine),
                decay * sine,
                -decay * w * w * sine,
                decay * (cosine - a * sine),
            ],
        }
    }

    fn advance(&mut self, goal: f32, min: f32) -> f32 {
        let [pp, pv, vp, vv] = self.transform;
        let offset = self.position - goal;
        self.position = goal + offset * pp + self.velocity * pv;
        self.velocity = offset * vp + self.velocity * vv;
        if self.position > 1.0 || self.position < min {
            self.velocity = 0.0;
            self.position = self.position.clamp(min, 1.0);
        }
        self.position
    }
}

/// Fixed-step animation kernel. Independently useful for precomputed features.
pub struct Animator {
    persona: Persona,
    controls: VecDeque<(u64, Control)>,
    springs: [Spring; PARAMETER_COUNT],
    frames: AnimatorFramePair,
    emotion: Emotion,
    dialogue: Dialogue,
    automatic: bool,
    partner: bool,
    partner_pulse: u8,
    voice_streak: u8,
    quiet_ticks: u8,
    recovery_ticks: u8,
    expression_gain: f32,
    mouth_blend: f32,
    blink_at: u64,
    blink_rng: u32,
}

impl Default for Animator {
    fn default() -> Self {
        Self::new(Persona::default())
    }
}

impl Animator {
    pub fn new(persona: Persona) -> Self {
        Self::with_controls(persona, VecDeque::with_capacity(CONTROL_CAPACITY))
    }

    fn with_controls(persona: Persona, controls: VecDeque<(u64, Control)>) -> Self {
        let (speed, damping, expression_gain) = match persona {
            Persona::Balanced => (1.0, 1.0, 1.0),
            Persona::Lively => (1.20, 0.77, 1.18),
            Persona::Reserved => (0.86, 1.24, 0.72),
        };
        let springs = Parameter::ALL.map(|p| {
            let (hz, damping_scale) = match p {
                Parameter::LipSeal | Parameter::Blink => (22.0, 0.96),
                Parameter::JawOpen => (13.0, 0.94),
                Parameter::A | Parameter::I | Parameter::U | Parameter::E | Parameter::O => {
                    (14.0, 0.96)
                }
                Parameter::HeadPitch | Parameter::HeadYaw => (3.8, 1.0),
                _ => (6.5, 1.0),
            };
            Spring::new(hz * speed, damping * damping_scale)
        });
        Self {
            persona,
            controls,
            springs,
            frames: AnimatorFramePair::default(),
            emotion: Emotion::default(),
            dialogue: Dialogue::Listening,
            automatic: true,
            partner: false,
            partner_pulse: 0,
            voice_streak: 0,
            quiet_ticks: 0,
            recovery_ticks: 0,
            expression_gain,
            mouth_blend: 1.0,
            blink_at: 260,
            blink_rng: 0x26fd_8a31,
        }
    }

    #[must_use]
    pub fn read(&self) -> AnimatorFrame {
        self.frames.current
    }

    #[must_use]
    pub fn sample(&self, seconds: f64) -> AnimatorFrame {
        self.frames.sample(seconds)
    }

    #[must_use]
    pub fn frames(&self) -> AnimatorFramePair {
        self.frames
    }

    #[must_use]
    pub fn persona(&self) -> Persona {
        self.persona
    }

    pub fn reset(&mut self) {
        let mut controls = std::mem::take(&mut self.controls);
        controls.clear();
        *self = Self {
            mouth_blend: self.mouth_blend,
            ..Self::with_controls(self.persona, controls)
        };
    }

    /// Sets the time constant in seconds for smoothing the continuous mouth weights.
    /// A value of zero disables smoothing.
    pub fn set_mouth_smoothing(&mut self, seconds: f32) -> Result<(), TuningError> {
        if !(0.0..=1.0).contains(&seconds) {
            return Err(TuningError::MouthSmoothing);
        }
        self.mouth_blend = if seconds == 0.0 {
            1.0
        } else {
            1.0 - (-(TICK_SECONDS as f32) / seconds).exp()
        };
        Ok(())
    }

    pub fn with_mouth_smoothing(mut self, seconds: f32) -> Result<Self, TuningError> {
        self.set_mouth_smoothing(seconds)?;
        Ok(self)
    }

    pub fn set_emotion(&mut self, emotion: Emotion) {
        self.emotion = Emotion {
            warmth: unit(emotion.warmth),
            tension: unit(emotion.tension),
            surprise: unit(emotion.surprise),
        };
    }

    pub fn set_dialogue(&mut self, mode: DialogueMode) {
        match mode {
            DialogueMode::Automatic => self.automatic = true,
            DialogueMode::Listen => self.enter_dialogue(Dialogue::Listening),
            DialogueMode::Think => self.enter_dialogue(Dialogue::Thinking),
            DialogueMode::Speak => self.enter_dialogue(Dialogue::Speaking),
            DialogueMode::Interrupt => self.interrupt(),
        }
    }

    pub fn set_partner_speaking(&mut self, speaking: bool) {
        if speaking && !self.partner {
            self.partner_pulse = 24;
        }
        self.partner = speaking;
        if speaking && self.dialogue == Dialogue::Speaking {
            self.interrupt();
        }
    }

    /// Schedules a dialogue mode on a future audio tick. Controls on the same
    /// tick run in submission order. Up to 64 controls can be pending.
    pub fn set_dialogue_at(&mut self, tick: u64, mode: DialogueMode) -> Result<(), ControlError> {
        self.schedule(tick, Control::Dialogue(mode))
    }

    /// Schedules a partner speaking change on a future audio tick.
    pub fn set_partner_speaking_at(
        &mut self,
        tick: u64,
        speaking: bool,
    ) -> Result<(), ControlError> {
        self.schedule(tick, Control::PartnerSpeaking(speaking))
    }

    /// Schedules emotion on a future audio tick.
    pub fn set_emotion_at(&mut self, tick: u64, emotion: Emotion) -> Result<(), ControlError> {
        self.schedule(tick, Control::Emotion(emotion))
    }

    fn schedule(&mut self, tick: u64, control: Control) -> Result<(), ControlError> {
        if tick <= self.frames.current.tick {
            return Err(ControlError::Late);
        }
        if self.controls.len() == CONTROL_CAPACITY {
            return Err(ControlError::Full);
        }
        let index = self.controls.iter().position(|(at, _)| *at > tick);
        self.controls
            .insert(index.unwrap_or(self.controls.len()), (tick, control));
        Ok(())
    }

    fn enter_dialogue(&mut self, dialogue: Dialogue) {
        self.automatic = false;
        self.dialogue = dialogue;
        self.voice_streak = 0;
        self.recovery_ticks = 0;
        self.quiet_ticks = 0;
    }

    fn interrupt(&mut self) {
        self.enter_dialogue(Dialogue::Recovering);
        self.recovery_ticks = 14;
    }

    /// Steps the animation by 10 ms and uses the input tick when it is nonzero.
    pub fn step(&mut self, acoustic: Frame) -> AnimatorFrame {
        let tick = if acoustic.tick == 0 {
            self.frames.current.tick.saturating_add(1)
        } else {
            acoustic.tick
        };
        while let Some(&(_, control)) = self.controls.front().filter(|(at, _)| *at <= tick) {
            self.controls.pop_front();
            match control {
                Control::Dialogue(mode) => self.set_dialogue(mode),
                Control::PartnerSpeaking(speaking) => self.set_partner_speaking(speaking),
                Control::Emotion(emotion) => self.set_emotion(emotion),
            }
        }
        let voice = unit(acoustic.voice);
        if self.recovery_ticks != 0 {
            self.recovery_ticks -= 1;
        } else if self.dialogue == Dialogue::Recovering {
            self.dialogue = Dialogue::Listening;
        }
        if self.automatic && self.dialogue != Dialogue::Recovering {
            if self.partner {
                self.voice_streak = 0;
                self.quiet_ticks = self.quiet_ticks.saturating_add(1);
                if self.quiet_ticks >= 18 {
                    self.dialogue = Dialogue::Listening;
                }
            } else if self.dialogue == Dialogue::Speaking {
                if voice > 0.22 {
                    self.quiet_ticks = 0;
                } else {
                    self.quiet_ticks = self.quiet_ticks.saturating_add(1);
                    if self.quiet_ticks >= 18 {
                        self.dialogue = Dialogue::Listening;
                        self.voice_streak = 0;
                    }
                }
            } else {
                self.voice_streak = if voice > 0.42 {
                    self.voice_streak.saturating_add(1)
                } else {
                    0
                };
                if self.voice_streak >= 4 || (voice > 0.78 && self.voice_streak >= 2) {
                    self.dialogue = Dialogue::Speaking;
                    self.quiet_ticks = 0;
                }
            }
        }
        let speaking = self.dialogue == Dialogue::Speaking;
        let thinking = self.dialogue == Dialogue::Thinking;
        let recovering = self.dialogue == Dialogue::Recovering;
        let voice = if speaking { voice } else { 0.0 };
        let accent = if speaking { unit(acoustic.accent) } else { 0.0 };
        let seal = if speaking {
            unit(acoustic.closure)
        } else {
            1.0
        };
        let breath = if recovering || self.partner {
            0.0
        } else {
            unit(acoustic.breath) * if speaking { 1.0 } else { 0.65 }
        };
        let vowels = if speaking {
            acoustic.vowels.map(unit)
        } else {
            [0.0; 5]
        };
        let gain = self.expression_gain;
        let nod = if self.partner_pulse != 0 {
            let phase = std::f32::consts::PI * f32::from(self.partner_pulse) / 24.0;
            self.partner_pulse -= 1;
            phase.sin() * 0.14
        } else {
            0.0
        };
        let t = tick as f32 * TICK_SECONDS as f32;
        let sway_scale = if speaking {
            1.0
        } else if thinking {
            0.4
        } else {
            0.6
        };
        let sway_yaw = sway_scale * (0.028 * (t * 0.85).sin() + 0.014 * (t * 2.13 + 0.9).sin());
        let sway_pitch = sway_scale * (0.020 * (t * 1.15 + 0.4).sin() + 0.010 * (t * 2.47).sin());
        let blink_age = tick.saturating_sub(self.blink_at);
        let blink = if tick < self.blink_at {
            0.0
        } else {
            match blink_age {
                0..=7 => 1.0,
                8..=14 => 0.0,
                _ => {
                    self.blink_rng = self
                        .blink_rng
                        .wrapping_mul(1_664_525)
                        .wrapping_add(1_013_904_223);
                    let delay = if (self.blink_rng >> 16) & 7 == 0 {
                        36 + u64::from((self.blink_rng >> 24) & 31)
                    } else {
                        240 + u64::from(self.blink_rng >> 24)
                    };
                    self.blink_at = tick.saturating_add(delay);
                    0.0
                }
            }
        };
        let emotion = self.emotion;
        let mut goals = [0.0; PARAMETER_COUNT];
        let set = |goals: &mut [f32; PARAMETER_COUNT], p: Parameter, v: f32| goals[p as usize] = v;
        set(
            &mut goals,
            Parameter::JawOpen,
            jaw_open(voice, vowels, breath, seal),
        );
        set(
            &mut goals,
            Parameter::LipSeal,
            seal * if recovering { 1.0 } else { 0.88 },
        );
        for (p, vowel) in Parameter::VOWELS.into_iter().zip(vowels) {
            set(&mut goals, p, vowel);
        }
        set(
            &mut goals,
            Parameter::Smile,
            gain * (emotion.warmth * 0.64 + accent * 0.14 + if self.partner { 0.10 } else { 0.0 }),
        );
        set(
            &mut goals,
            Parameter::BrowRaise,
            gain * (emotion.surprise * 0.62 + accent * 0.37 + if thinking { 0.17 } else { 0.0 }),
        );
        set(
            &mut goals,
            Parameter::BrowFurrow,
            gain * (emotion.tension * 0.66 + if thinking { 0.29 } else { 0.0 }),
        );
        set(&mut goals, Parameter::Blink, blink);
        set(&mut goals, Parameter::Breath, breath);
        set(
            &mut goals,
            Parameter::HeadPitch,
            gain * (0.22 * accent + 0.17 * breath + sway_pitch
                - nod
                - if recovering { 0.16 } else { 0.0 }),
        );
        set(
            &mut goals,
            Parameter::HeadYaw,
            gain * (sway_yaw + if thinking { 0.15 } else { 0.0 }),
        );
        set(
            &mut goals,
            Parameter::EyeWide,
            gain * (0.62 * emotion.surprise + 0.25 * accent) * (1.0 - blink),
        );
        let mut values = [0.0; PARAMETER_COUNT];
        for (i, p) in Parameter::ALL.into_iter().enumerate() {
            values[i] = self.springs[i].advance(goals[i].clamp(p.min(), 1.0), p.min());
        }
        let previous = self.frames.current;
        let jaw = values[Parameter::JawOpen as usize];
        let lip = values[Parameter::LipSeal as usize];
        let eyes = values[Parameter::Blink as usize];
        let mut mouth = Mouth::Closed;
        if lip < 0.53
            && jaw
                > if previous.sprite.mouth == Mouth::Closed {
                    0.13
                } else {
                    0.08
                }
        {
            let shapes = [Mouth::A, Mouth::I, Mouth::U, Mouth::E, Mouth::O];
            let (best, strength) = Parameter::VOWELS
                .iter()
                .enumerate()
                .map(|(i, p)| (i, values[*p as usize]))
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap();
            let old = shapes.iter().position(|&m| m == previous.sprite.mouth);
            mouth = if strength < 0.11 {
                Mouth::NeutralOpen
            } else if let Some(old) = old
                && values[Parameter::VOWELS[old] as usize] + 0.045 >= strength
            {
                shapes[old]
            } else {
                shapes[best]
            };
        }
        if self.mouth_blend < 1.0 {
            for parameter in [Parameter::JawOpen, Parameter::LipSeal]
                .into_iter()
                .chain(Parameter::VOWELS)
            {
                let weight = &mut values[parameter as usize];
                let old = previous.get(parameter);
                *weight = old + self.mouth_blend * (*weight - old);
            }
        }
        let current = AnimatorFrame {
            level: unit(acoustic.level),
            tick,
            values,
            sprite: Sprite {
                mouth,
                dialogue: self.dialogue,
                eyes_closed: eyes
                    >= if previous.sprite.eyes_closed {
                        0.38
                    } else {
                        0.65
                    },
            },
        };
        self.frames = AnimatorFramePair {
            previous: if previous.tick > tick {
                current
            } else {
                previous
            },
            current,
        };
        current
    }
}
