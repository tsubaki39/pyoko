//! Pure-Rust, CPU-only PCM-driven lip-sync and character performance engine for Mandarin, Japanese, and English.

mod dynamics;
pub mod frontend;
pub mod profile;
pub mod rig;
mod stream;

#[cfg(feature = "offline")]
pub mod offline;

pub use dynamics::{Animator, DialogueEvent, Emotion, Persona};
pub use frontend::{
    Cmvn, LipSync, LipSyncFrame, LipSyncLoadError, LipSyncPair, PartialTick, SampleRateError,
};
pub use profile::Profile;
pub use rig::{Dialogue, Frame, FramePair, Mouth, Parameter, Sprite};
pub use stream::{Character, ControlError};

pub const TICK_HZ: u32 = 100;
pub const TICK_SECONDS: f64 = 1.0 / TICK_HZ as f64;

fn pair_fraction(previous: u64, current: u64, seconds: f64) -> f64 {
    let start = previous as f64 * TICK_SECONDS;
    let end = current as f64 * TICK_SECONDS;
    if end <= start || seconds >= end {
        1.0
    } else if !seconds.is_finite() || seconds <= start {
        0.0
    } else {
        (seconds - start) / (end - start)
    }
}
