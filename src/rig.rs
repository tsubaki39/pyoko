//! Canonical channels and sprite states independent of the destination rig.

pub const PARAMETER_COUNT: usize = 15;
pub const TICK_HZ: u32 = 100;
pub const TICK_SECONDS: f64 = 1.0 / TICK_HZ as f64;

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
pub struct Frame {
    pub tick: u64,
    pub values: [f32; PARAMETER_COUNT],
    pub sprite: Sprite,
}

impl Frame {
    /// Time of this frame's discrete state, in seconds since analysis started.
    pub fn seconds(self) -> f64 {
        self.tick as f64 * TICK_SECONDS
    }

    pub fn get(self, parameter: Parameter) -> f32 {
        self.values[parameter as usize]
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FramePair {
    pub previous: Frame,
    pub current: Frame,
}

impl FramePair {
    /// Samples at an audio-relative render time. Keep this pair bracketing that
    /// time, typically by rendering one tick behind the audio analysis clock.
    /// The returned tick and sprite come from the previous frame until the current
    /// frame's exact time. The continuous values are interpolated between the two.
    pub fn sample(self, seconds: f64) -> Frame {
        let end = self.current.seconds();
        if seconds >= end || self.previous.tick == self.current.tick {
            return self.current;
        }
        let start = self.previous.seconds();
        if !seconds.is_finite() || seconds <= start {
            return self.previous;
        }
        let fraction = ((seconds - start) / (end - start)) as f32;
        let mut frame = self.previous;
        for (index, value) in frame.values.iter_mut().enumerate() {
            *value += (self.current.values[index] - *value) * fraction;
        }
        frame
    }
}
