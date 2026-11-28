//! Pure-Rust, CPU-only PCM-driven lip-sync and character performance engine for Mandarin, Japanese, and English.

mod dynamics;
pub mod frontend;
pub mod profile;
pub mod rig;

#[cfg(feature = "offline")]
pub mod offline;

pub use dynamics::{DialogueEvent, Emotion, Performance, Persona};
pub use frontend::{Acoustic, AcousticFrame, Dsp, Frontend, Micro, PcmAnalyzer, SampleRateError};
pub use rig::{Dialogue, Frame, FramePair, Mouth, Parameter, Sprite};

/// Streaming engine. Supply mono PCM in [-1, 1] and keep this on the audio thread.
pub struct Engine<F = Micro> {
    acoustic: Acoustic<F>,
    performance: Performance,
}

#[cfg(feature = "bundled-weights")]
impl Engine<Micro> {
    pub fn new(sample_rate: u32) -> Result<Self, SampleRateError> {
        Self::with_frontend(sample_rate, Micro::default(), Persona::Balanced)
    }
}

impl<F: Frontend> Engine<F> {
    pub fn with_frontend(
        sample_rate: u32,
        frontend: F,
        persona: Persona,
    ) -> Result<Self, SampleRateError> {
        Ok(Self {
            acoustic: Acoustic::new(sample_rate, frontend)?,
            performance: Performance::new(persona),
        })
    }

    /// Events and emotion changes apply on the next complete 10 ms audio tick.
    pub fn performance_mut(&mut self) -> &mut Performance {
        &mut self.performance
    }

    pub fn frames(&self) -> FramePair {
        self.performance.frames()
    }

    /// Emits every completed tick, regardless of how the PCM is chunked.
    pub fn push(&mut self, pcm: &[f32], mut emit: impl FnMut(Frame)) {
        let performance = &mut self.performance;
        self.acoustic
            .push(pcm, |acoustic| emit(performance.step(acoustic)));
    }

    /// Flushes any pending lookahead ticks at the end of an audio stream.
    pub fn flush(&mut self, mut emit: impl FnMut(Frame)) {
        let performance = &mut self.performance;
        self.acoustic
            .flush(|acoustic| emit(performance.step(acoustic)));
    }
}
