//! Canonical channels and sprite states independent of the destination rig.

pub const PARAMETER_COUNT: usize = 15;
pub use crate::{TICK_HZ, TICK_SECONDS};

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "profiles", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "profiles", serde(rename_all = "snake_case"))]
pub enum Parameter {
    JawOpen,
    LipSeal,
    A,
    I,
    U,
    E,
    O,
    Smile,
    BrowRaise,
    BrowFurrow,
    Blink,
    Breath,
    HeadPitch,
    HeadYaw,
    EyeWide,
}

impl Parameter {
    pub const ALL: [Self; PARAMETER_COUNT] = [
        Self::JawOpen,
        Self::LipSeal,
        Self::A,
        Self::I,
        Self::U,
        Self::E,
        Self::O,
        Self::Smile,
        Self::BrowRaise,
        Self::BrowFurrow,
        Self::Blink,
        Self::Breath,
        Self::HeadPitch,
        Self::HeadYaw,
        Self::EyeWide,
    ];
    pub const VOWELS: [Self; 5] = [Self::A, Self::I, Self::U, Self::E, Self::O];
    pub const NAMES: [&str; PARAMETER_COUNT] = [
        "jaw_open",
        "lip_seal",
        "a",
        "i",
        "u",
        "e",
        "o",
        "smile",
        "brow_raise",
        "brow_furrow",
        "blink",
        "breath",
        "head_pitch",
        "head_yaw",
        "eye_wide",
    ];

    #[must_use]
    pub const fn min(self) -> f32 {
        match self {
            Self::HeadPitch | Self::HeadYaw => -1.0,
            _ => 0.0,
        }
    }
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "offline", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "offline", serde(rename_all = "snake_case"))]
pub enum Dialogue {
    #[default]
    Listening,
    Thinking,
    Speaking,
    Recovering,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "offline", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "offline", serde(rename_all = "snake_case"))]
pub enum Mouth {
    #[default]
    Closed,
    NeutralOpen,
    A,
    I,
    U,
    E,
    O,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "offline", derive(serde::Serialize, serde::Deserialize))]
pub struct Sprite {
    pub mouth: Mouth,
    pub eyes_closed: bool,
    pub dialogue: Dialogue,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "offline", derive(serde::Serialize, serde::Deserialize))]
pub struct AnimatorFrame {
    pub tick: u64,
    pub values: [f32; PARAMETER_COUNT],
    pub sprite: Sprite,
    #[cfg_attr(feature = "offline", serde(skip))]
    pub level: f32,
}

impl AnimatorFrame {
    /// Time of this frame's discrete state, in seconds since analysis started.
    #[must_use]
    pub fn seconds(self) -> f64 {
        self.tick as f64 * TICK_SECONDS
    }

    #[must_use]
    pub fn get(self, parameter: Parameter) -> f32 {
        self.values[parameter as usize]
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AnimatorFramePair {
    pub previous: AnimatorFrame,
    pub current: AnimatorFrame,
}

impl AnimatorFramePair {
    /// Samples at an audio-relative render time. Keep this pair bracketing that
    /// time, typically by rendering one tick behind the audio analysis clock.
    /// The returned tick and sprite come from the previous frame until the current
    /// frame's exact time. The continuous values are interpolated between the two.
    #[must_use]
    pub fn sample(self, seconds: f64) -> AnimatorFrame {
        let fraction = crate::pair_fraction(self.previous.tick, self.current.tick, seconds);
        if fraction == 1.0 {
            return self.current;
        }
        if fraction == 0.0 {
            return self.previous;
        }
        let fraction = fraction as f32;
        let mut frame = self.previous;
        for (index, value) in frame.values.iter_mut().enumerate() {
            *value += (self.current.values[index] - *value) * fraction;
        }
        frame.level += (self.current.level - frame.level) * fraction;
        frame
    }
}

pub(crate) fn unit(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

pub(crate) fn jaw_open(voice: f32, vowels: [f32; 5], breath: f32, seal: f32) -> f32 {
    (0.44 * voice + 0.55 * vowels[0] + 0.26 * (vowels[3] + vowels[4]) + 0.4 * breath)
        * (1.0 - 0.9 * seal)
}
