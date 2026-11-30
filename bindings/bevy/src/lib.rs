//! Lock-free handoff from a PCM callback to a Bevy scene.

use bevy_app::{App, Plugin, PreUpdate};
use bevy_ecs::{prelude::*, schedule::SystemSet};
use pyoko::{
    ControlError, DialogueEvent, Emotion, Engine, Frame, FramePair, Frontend, PartialTick,
    StreamFinished,
};
use triple_buffer::{Input, Output, triple_buffer};

/// The underlying Pyoko engine and its full API.
pub use pyoko;

/// Common imports for Bevy applications using Pyoko.
pub mod prelude {
    pub use crate::pyoko::{Engine, Parameter, PartialTick};
    pub use crate::{
        AudioInput, CharacterPerformance, PerformanceFrames, PyokoPlugin, ReceivePerformance,
        connect,
    };
}

/// Moves with the PCM producer and publishes the latest pair for rendering.
pub struct AudioInput<F> {
    engine: Engine<F>,
    outgoing: Input<FramePair>,
}

impl<F: Frontend> AudioInput<F> {
    pub fn push(&mut self, pcm: &[f32]) -> Result<(), StreamFinished> {
        self.engine.push(pcm, |_| {})?;
        self.outgoing.write(self.engine.frames());
        Ok(())
    }

    /// Drains lookahead and publishes the latest pair while keeping the stream open.
    pub fn flush(&mut self) {
        self.engine.flush(|_| {});
        self.outgoing.write(self.engine.frames());
    }

    /// Ends the stream and publishes its final pair, which remains available after dropping the producer.
    pub fn finish(&mut self, partial: PartialTick) {
        self.engine.finish(partial, |_| {});
        self.outgoing.write(self.engine.frames());
    }

    pub fn lookahead_ticks(&self) -> usize {
        self.engine.lookahead_ticks()
    }

    /// Schedule a dialogue event for the next input tick.
    pub fn event(&mut self, event: DialogueEvent) -> Result<(), ControlError> {
        self.engine.event(event)
    }

    /// Schedule a dialogue event for a specific 100 Hz audio tick.
    pub fn event_at(&mut self, tick: u64, event: DialogueEvent) -> Result<(), ControlError> {
        self.engine.event_at(tick, event)
    }

    /// Schedule emotion for the next input tick.
    pub fn set_emotion(&mut self, emotion: Emotion) -> Result<(), ControlError> {
        self.engine.set_emotion(emotion)
    }

    /// Schedule emotion for a specific 100 Hz audio tick.
    pub fn set_emotion_at(&mut self, tick: u64, emotion: Emotion) -> Result<(), ControlError> {
        self.engine.set_emotion_at(tick, emotion)
    }
}

/// Use as a resource for one stream, or wrap it in a [`CharacterPerformance`] component.
#[derive(Resource)]
pub struct PerformanceFrames {
    incoming: Output<FramePair>,
}

/// A stream receiver attached to a character entity.
#[derive(Component)]
pub struct CharacterPerformance(pub PerformanceFrames);

impl PerformanceFrames {
    pub fn pair(&self) -> FramePair {
        *self.incoming.output_buffer()
    }

    pub fn sample(&self, audio_seconds: f64) -> Frame {
        self.pair().sample(audio_seconds)
    }

    fn receive(&mut self) {
        self.incoming.update();
    }
}

/// Connect one stream. Install the receiver as a resource or wrap it in [`CharacterPerformance`].
/// Each Bevy update receives the latest published pair, allowing unread pairs to be replaced.
pub fn connect<F: Frontend>(engine: Engine<F>) -> (AudioInput<F>, PerformanceFrames) {
    let latest = engine.frames();
    let (outgoing, incoming) = triple_buffer(&latest);
    (
        AudioInput { engine, outgoing },
        PerformanceFrames { incoming },
    )
}

#[derive(SystemSet, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ReceivePerformance;

pub struct PyokoPlugin;

impl Plugin for PyokoPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(PreUpdate, receive.in_set(ReceivePerformance));
    }
}

fn receive(
    resource: Option<ResMut<PerformanceFrames>>,
    mut entities: Query<&mut CharacterPerformance>,
) {
    if let Some(mut frames) = resource {
        frames.receive();
    }
    for mut frames in &mut entities {
        frames.0.receive();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bevy_receives_latest_consecutive_pair_and_final_pair() {
        let (mut audio, frames) = connect(Engine::new(16_000).unwrap());
        let mut app = App::new();
        app.insert_resource(frames).add_plugins(PyokoPlugin);
        audio.push(&[0.0; 320]).unwrap();
        audio.push(&[0.0; 800]).unwrap();
        app.update();
        let pair = app.world().resource::<PerformanceFrames>().pair();
        assert_eq!((pair.previous.tick, pair.current.tick), (3, 4));
        audio.push(&[0.0; 80]).unwrap();
        audio.finish(PartialTick::Pad);
        drop(audio);
        app.update();
        let pair = app.world().resource::<PerformanceFrames>().pair();
        assert_eq!((pair.previous.tick, pair.current.tick), (7, 8));
    }

    #[test]
    fn each_character_receives_its_own_stream() {
        let (mut a, frames_a) =
            connect(Engine::with_frontend(16_000, pyoko::Dsp, pyoko::Persona::Balanced).unwrap());
        let (mut b, frames_b) =
            connect(Engine::with_frontend(16_000, pyoko::Dsp, pyoko::Persona::Balanced).unwrap());
        let mut app = App::new();
        app.add_plugins(PyokoPlugin);
        let first = app.world_mut().spawn(CharacterPerformance(frames_a)).id();
        let second = app.world_mut().spawn(CharacterPerformance(frames_b)).id();
        a.push(&[0.0; 320]).unwrap();
        b.push(&[0.0; 480]).unwrap();
        app.update();
        assert_eq!(
            app.world()
                .get::<CharacterPerformance>(first)
                .unwrap()
                .0
                .pair()
                .current
                .tick,
            2
        );
        assert_eq!(
            app.world()
                .get::<CharacterPerformance>(second)
                .unwrap()
                .0
                .pair()
                .current
                .tick,
            3
        );
    }
}
