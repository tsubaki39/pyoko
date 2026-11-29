//! Lock-free handoff from a PCM callback to a Bevy scene.

use std::sync::Mutex;

use bevy_app::{App, Plugin, PreUpdate};
use bevy_ecs::{prelude::*, schedule::SystemSet};
use pyoko::{Engine, Frame, FramePair, Frontend, PartialTick, StreamFinished};
use rtrb::{Consumer, Producer, RingBuffer};

/// The underlying Pyoko engine and its full API.
pub use pyoko;

/// Common imports for Bevy applications using Pyoko.
pub mod prelude {
    pub use crate::pyoko::{Engine, Parameter};
    pub use crate::{
        AudioInput, CharacterPerformance, PerformanceFrames, PyokoPlugin, ReceivePerformance,
        connect,
    };
}

/// Moves with the PCM producer and owns the same engine available to native callers.
pub struct AudioInput<F> {
    pub engine: Engine<F>,
    outgoing: Producer<FramePair>,
}

impl<F: Frontend> AudioInput<F> {
    /// Returns the count of new frames dropped if the render thread fell behind.
    pub fn push(&mut self, pcm: &[f32]) -> Result<usize, StreamFinished> {
        let (result, dropped) = self.forward(|engine, emit| engine.push(pcm, emit));
        result.map(|()| dropped)
    }

    /// Flushes any pending lookahead frames at the end of a stream.
    pub fn flush(&mut self) -> usize {
        self.forward(|engine, emit| engine.flush(emit)).1
    }

    /// Ends the stream and returns the count of new frames lost to queue overflow.
    pub fn finish(&mut self, partial: PartialTick) -> usize {
        self.forward(|engine, emit| engine.finish(partial, emit)).1
    }

    fn forward<T>(
        &mut self,
        drive: impl FnOnce(&mut Engine<F>, &mut dyn FnMut(Frame)) -> T,
    ) -> (T, usize) {
        let outgoing = &mut self.outgoing;
        let mut previous = self.engine.frames().current;
        let mut dropped = 0;
        let result = drive(&mut self.engine, &mut |current| {
            dropped += usize::from(outgoing.push(FramePair { previous, current }).is_err());
            previous = current;
        });
        (result, dropped)
    }
}

/// Use as a resource for one stream, or wrap it in a [`CharacterPerformance`] component.
#[derive(Resource)]
pub struct PerformanceFrames {
    incoming: Mutex<Consumer<FramePair>>,
    latest: FramePair,
}

/// A stream receiver attached to a character entity.
#[derive(Component)]
pub struct CharacterPerformance(pub PerformanceFrames);

impl PerformanceFrames {
    pub fn pair(&self) -> FramePair {
        self.latest
    }

    pub fn sample(&self, audio_seconds: f64) -> Frame {
        self.latest.sample(audio_seconds)
    }

    fn receive(&mut self) {
        let consumer = self
            .incoming
            .get_mut()
            .expect("frame consumer is accessed exclusively");
        for _ in 0..consumer.slots() {
            if let Ok(pair) = consumer.pop() {
                self.latest = pair;
            }
        }
    }
}

/// Connect one stream. Install the receiver as a resource or wrap it in [`CharacterPerformance`].
/// When the queue fills, it retains older frames and drops new arrivals.
pub fn connect<F: Frontend>(
    engine: Engine<F>,
    capacity: usize,
) -> (AudioInput<F>, PerformanceFrames) {
    let latest = engine.frames();
    let (outgoing, incoming) = RingBuffer::new(capacity.max(2));
    (
        AudioInput { engine, outgoing },
        PerformanceFrames {
            incoming: Mutex::new(incoming),
            latest,
        },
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
    fn bevy_receives_a_consecutive_pair_after_audio_overrun() {
        let (mut audio, frames) = connect(Engine::new(16_000).unwrap(), 2);
        let mut app = App::new();
        app.insert_resource(frames).add_plugins(PyokoPlugin);
        assert_eq!(audio.push(&[0.0; 1_120]).unwrap(), 2);
        app.update();
        assert_eq!(
            app.world()
                .resource::<PerformanceFrames>()
                .pair()
                .current
                .tick,
            2
        );
        assert_eq!(audio.push(&[0.0; 160]).unwrap(), 0);
        app.update();
        let pair = app.world().resource::<PerformanceFrames>().pair();
        assert_eq!((pair.previous.tick, pair.current.tick), (4, 5));
    }

    #[test]
    fn each_character_receives_its_own_stream() {
        let (mut a, frames_a) = connect(
            Engine::with_frontend(16_000, pyoko::Dsp, pyoko::Persona::Balanced).unwrap(),
            8,
        );
        let (mut b, frames_b) = connect(
            Engine::with_frontend(16_000, pyoko::Dsp, pyoko::Persona::Balanced).unwrap(),
            8,
        );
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
