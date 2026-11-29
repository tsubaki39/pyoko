//! Pure-Rust, CPU-only PCM-driven lip-sync and character performance engine for Mandarin, Japanese, and English.

mod dynamics;
pub mod frontend;
pub mod profile;
pub mod rig;
mod stream;

#[cfg(feature = "offline")]
pub mod offline;

pub use dynamics::{DialogueEvent, Emotion, Performance, Persona};
pub use frontend::{
    Acoustic, AcousticFrame, Dsp, Frontend, Micro, PartialTick, PcmAnalyzer, SampleRateError,
};
pub use rig::{Dialogue, Frame, FramePair, Mouth, Parameter, Sprite};
pub use stream::{ControlError, Engine, StreamFinished};
