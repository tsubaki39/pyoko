//! Lock-free handoff from a PCM callback to a Bevy scene.

use std::sync::Mutex;

use bevy_app::{App, Plugin, PreUpdate};
use bevy_ecs::{prelude::*, schedule::SystemSet};
use pyoko::{Engine, Frame, FramePair, Frontend};
use rtrb::{Consumer, Producer, RingBuffer};

/// The underlying Pyoko engine and its full API.
pub use pyoko;

/// Common imports for Bevy applications using Pyoko.
pub mod prelude {
    pub use crate::pyoko::{Engine, Parameter};
    pub use crate::{AudioInput, PerformanceFrames, PyokoPlugin, ReceivePerformance, connect};
}

/// Moves with the PCM producer and owns the same engine available to native callers.
pub struct AudioInput<F> {
    pub engine: Engine<F>,
    outgoing: Producer<FramePair>,
}

impl<F: Frontend> AudioInput<F> {
    /// Returns the count of new frames dropped if the render thread fell behind.
    pub fn push(&mut self, pcm: &[f32]) -> usize {
        let outgoing = &mut self.outgoing;
        let mut previous = self.engine.frames().current;
        let mut dropped = 0;
        self.engine.push(pcm, |current| {
            dropped += usize::from(outgoing.push(FramePair { previous, current }).is_err());
            previous = current;
        });
        dropped
    }

    /// Flushes any pending lookahead frames at the end of a stream.
    pub fn flush(&mut self) -> usize {
        let outgoing = &mut self.outgoing;
        let mut previous = self.engine.frames().current;
        let mut dropped = 0;
        self.engine.flush(|current| {
            dropped += usize::from(outgoing.push(FramePair { previous, current }).is_err());
            previous = current;
        });
        dropped
    }
}

#[derive(Resource)]
pub struct PerformanceFrames {
    incoming: Mutex<Consumer<FramePair>>,
    latest: FramePair,
}

impl PerformanceFrames {
    pub fn pair(&self) -> FramePair {
        self.latest
    }

    pub fn sample(&self, audio_seconds: f64) -> Frame {
        self.latest.sample(audio_seconds)
    }
}

/// Install the returned resource before running the Bevy app.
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

fn receive(resource: Option<ResMut<PerformanceFrames>>) {
    if let Some(mut frames) = resource {
        let frames = &mut *frames;
        let consumer = frames
            .incoming
            .get_mut()
            .expect("resource is only accessed exclusively");
        let available = consumer.slots();
        for _ in 0..available {
            if let Ok(pair) = consumer.pop() {
                frames.latest = pair;
            }
        }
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
        assert_eq!(audio.push(&[0.0; 1_120]), 2);
        app.update();
        assert_eq!(
            app.world()
                .resource::<PerformanceFrames>()
                .pair()
                .current
                .tick,
            2
        );
        assert_eq!(audio.push(&[0.0; 160]), 0);
        app.update();
        let pair = app.world().resource::<PerformanceFrames>().pair();
        assert_eq!((pair.previous.tick, pair.current.tick), (4, 5));
    }
}
