use crate::{
    Animator, Cmvn, DialogueEvent, Emotion, Frame, FramePair, LipSync, LipSyncFrame,
    LipSyncLoadError, PartialTick, Persona, SampleRateError,
    frontend::{Dsp, Frontend, Micro},
};
use std::collections::VecDeque;

const CONTROL_CAPACITY: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ControlError {
    #[error("the control tick has already been emitted")]
    Late,
    #[error("the stream control queue is full")]
    Full,
}

#[derive(Clone, Copy)]
enum Control {
    Event(DialogueEvent),
    Emotion(Emotion),
}

struct CharacterOutput {
    animator: Animator,
    controls: VecDeque<(u64, Control)>,
}

impl CharacterOutput {
    fn step(&mut self, frame: LipSyncFrame) -> Frame {
        while let Some(&(_, control)) = self.controls.front().filter(|(at, _)| *at <= frame.tick) {
            self.controls.pop_front();
            match control {
                Control::Event(event) => self.animator.event(event),
                Control::Emotion(emotion) => self.animator.set_emotion(emotion),
            }
        }
        self.animator.step(frame)
    }
}

/// Composes streaming lip sync with animation and scheduled character controls.
pub struct Character<F = Micro> {
    lip_sync: LipSync<F>,
    output: CharacterOutput,
}

impl Character<Micro> {
    #[cfg(feature = "bundled-weights")]
    pub fn new(sample_rate: u32) -> Result<Self, SampleRateError> {
        Self::with_persona(sample_rate, Persona::Balanced)
    }

    #[cfg(feature = "bundled-weights")]
    pub fn with_persona(sample_rate: u32, persona: Persona) -> Result<Self, SampleRateError> {
        Ok(Self::from_lip_sync(LipSync::new(sample_rate)?, persona))
    }

    pub fn with_weights(
        sample_rate: u32,
        weights: &[u8],
        persona: Persona,
    ) -> Result<Self, LipSyncLoadError> {
        Ok(Self::from_lip_sync(
            LipSync::with_weights(sample_rate, weights)?,
            persona,
        ))
    }
}

impl Character<Dsp> {
    pub fn dsp(sample_rate: u32, persona: Persona) -> Result<Self, SampleRateError> {
        Ok(Self::from_lip_sync(LipSync::dsp(sample_rate)?, persona))
    }
}

impl<F: Frontend> Character<F> {
    pub fn with_frontend(
        sample_rate: u32,
        frontend: F,
        persona: Persona,
    ) -> Result<Self, SampleRateError> {
        Ok(Self::from_lip_sync(
            LipSync::with_frontend(sample_rate, frontend)?,
            persona,
        ))
    }

    fn from_lip_sync(lip_sync: LipSync<F>, persona: Persona) -> Self {
        Self {
            lip_sync,
            output: CharacterOutput {
                animator: Animator::new(persona),
                controls: VecDeque::with_capacity(CONTROL_CAPACITY),
            },
        }
    }

    pub fn frames(&self) -> FramePair {
        self.output.animator.frames()
    }

    pub fn sample(&self, seconds: f64) -> Frame {
        self.frames().sample(seconds)
    }

    pub fn lookahead_ticks(&self) -> usize {
        self.lip_sync.lookahead_ticks()
    }

    /// Schedule a dialogue event for the first tick boundary after the accepted PCM.
    pub fn event(&mut self, event: DialogueEvent) -> Result<(), ControlError> {
        self.event_at(self.next_input_tick(), event)
    }

    /// Schedule a dialogue event on a 100 Hz audio tick that has yet to be emitted.
    /// Controls on the same tick run in submission order. Up to 64 controls can be pending.
    pub fn event_at(&mut self, tick: u64, event: DialogueEvent) -> Result<(), ControlError> {
        self.schedule(tick, Control::Event(event))
    }

    /// Schedule emotion for the first tick boundary after the accepted PCM.
    pub fn set_emotion(&mut self, emotion: Emotion) -> Result<(), ControlError> {
        self.set_emotion_at(self.next_input_tick(), emotion)
    }

    /// Schedule emotion on a 100 Hz audio tick that has yet to be emitted.
    pub fn set_emotion_at(&mut self, tick: u64, emotion: Emotion) -> Result<(), ControlError> {
        self.schedule(tick, Control::Emotion(emotion))
    }

    fn next_input_tick(&self) -> u64 {
        self.lip_sync.input_ticks().max(self.frames().current.tick) + 1
    }

    fn schedule(&mut self, tick: u64, control: Control) -> Result<(), ControlError> {
        if tick <= self.frames().current.tick {
            return Err(ControlError::Late);
        }
        let controls = &mut self.output.controls;
        if controls.len() == CONTROL_CAPACITY {
            return Err(ControlError::Full);
        }
        let index = controls.iter().position(|(at, _)| *at > tick);
        controls.insert(index.unwrap_or(controls.len()), (tick, control));
        Ok(())
    }

    /// Emits every completed tick, regardless of how the PCM is chunked.
    pub fn push(&mut self, pcm: &[f32], mut emit: impl FnMut(Frame)) {
        let output = &mut self.output;
        self.lip_sync.push(pcm, |frame| emit(output.step(frame)));
    }

    /// Drains lookahead and leaves the character ready for more audio.
    pub fn flush(&mut self, partial: PartialTick, mut emit: impl FnMut(Frame)) {
        let output = &mut self.output;
        self.lip_sync
            .flush(partial, |frame| emit(output.step(frame)));
    }

    /// Discards pending audio and controls and resets animation and the audio clock.
    pub fn reset(&mut self, cmvn: Cmvn) {
        self.lip_sync.reset(cmvn);
        self.output.animator.reset();
        self.output.controls.clear();
    }
}
