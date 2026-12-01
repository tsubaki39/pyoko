//! Pure-Rust, CPU-only real-time lip-sync engine for Mandarin, Japanese, and English, with optional animation and Live2D/VRM retargeting.

mod dynamics;
pub mod frontend;
pub mod profile;
pub mod rig;

#[cfg(feature = "offline")]
pub mod offline;

pub use dynamics::{Animator, ControlError, DialogueEvent, Emotion, Persona};
pub use frontend::{
    Cmvn, Frame, FramePair, LipSync, LipSyncLoadError, PartialTick, SampleRateError,
};
pub use profile::Profile;
pub use rig::{AnimatorFrame, AnimatorFramePair, Dialogue, Mouth, Parameter, Sprite};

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
