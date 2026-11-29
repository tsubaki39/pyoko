use crate::{
    Acoustic, AcousticFrame, DialogueEvent, Emotion, Frame, FramePair, Frontend, Micro,
    PartialTick, Performance, Persona, SampleRateError,
};
use std::collections::VecDeque;

const CONTROL_CAPACITY: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("the PCM stream has finished")]
pub struct StreamFinished;

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ControlError {
    #[error(transparent)]
    Finished(#[from] StreamFinished),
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

struct StreamPerformance {
    performance: Performance,
    controls: VecDeque<(u64, Control)>,
}

impl StreamPerformance {
    fn step(&mut self, acoustic: AcousticFrame) -> Frame {
        let tick = self.performance.frames().current.tick + 1;
        while let Some(&(_, control)) = self.controls.front().filter(|(at, _)| *at <= tick) {
            self.controls.pop_front();
            match control {
                Control::Event(event) => self.performance.event(event),
                Control::Emotion(emotion) => self.performance.set_emotion(emotion),
            }
        }
        self.performance.step(acoustic)
    }
}

/// Streaming engine. Supply mono PCM in [-1, 1] and keep this on the audio thread.
pub struct Engine<F = Micro> {
    acoustic: Acoustic<F>,
    output: StreamPerformance,
    finished: bool,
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
            output: StreamPerformance {
                performance: Performance::new(persona),
                controls: VecDeque::with_capacity(CONTROL_CAPACITY),
            },
            finished: false,
        })
    }

    /// Direct access to the output kernel. Its controls affect the next emitted frame.
    /// Use the engine's control methods to schedule against the input clock.
    pub fn performance_mut(&mut self) -> &mut Performance {
        &mut self.output.performance
    }

    pub fn frames(&self) -> FramePair {
        self.output.performance.frames()
    }

    pub fn lookahead_ticks(&self) -> usize {
        self.acoustic.lookahead_ticks()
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
        self.acoustic.input_ticks().max(self.frames().current.tick) + 1
    }

    fn schedule(&mut self, tick: u64, control: Control) -> Result<(), ControlError> {
        if self.finished {
            return Err(StreamFinished.into());
        }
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
    pub fn push(&mut self, pcm: &[f32], mut emit: impl FnMut(Frame)) -> Result<(), StreamFinished> {
        if self.finished {
            return Err(StreamFinished);
        }
        let output = &mut self.output;
        self.acoustic
            .push(pcm, |acoustic| emit(output.step(acoustic)));
        Ok(())
    }

    /// Drains lookahead for complete ticks. The stream stays open and keeps its partial tick.
    pub fn flush(&mut self, mut emit: impl FnMut(Frame)) {
        let output = &mut self.output;
        self.acoustic.flush(|acoustic| emit(output.step(acoustic)));
    }

    /// Ends the stream, optionally padding a partial tick with silence, then drains lookahead.
    /// Subsequent calls emit nothing. Construct a new engine for a fresh audio clock.
    pub fn finish(&mut self, partial: PartialTick, mut emit: impl FnMut(Frame)) {
        if self.finished {
            return;
        }
        self.finished = true;
        let output = &mut self.output;
        let mut emit = |acoustic| emit(output.step(acoustic));
        if partial == PartialTick::Pad {
            self.acoustic.pad_to_tick(0, &mut emit);
        }
        self.acoustic.flush(&mut emit);
        output.controls.clear();
    }
}
