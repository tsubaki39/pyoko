//! Lock-free handoff from a PCM callback to a Bevy scene.

use bevy_app::{App, Plugin, PreUpdate};
use bevy_ecs::{prelude::*, schedule::SystemSet};
use pyoko::{Cmvn, Frame, FramePair, LipSync, PartialTick, frontend::Frontend};
use triple_buffer::{Input, Output, triple_buffer};

/// The core Pyoko API.
pub use pyoko;

/// Common imports for Bevy applications using Pyoko.
pub mod prelude {
    pub use crate::pyoko::{
        Animator, AnimatorFrame, Cmvn, Frame, LipSync, Parameter, PartialTick, Profile,
    };
    pub use crate::{
        LipSyncFrames, LipSyncInput, LipSyncReceiver, PyokoPlugin, ReceiveLipSync, connect,
    };
}

/// PCM producer for acoustic estimates on the audio thread.
pub struct LipSyncInput<F> {
    stream: LipSync<F>,
    outgoing: Input<FramePair>,
}

impl<F: Frontend> LipSyncInput<F> {
    pub fn push(&mut self, pcm: &[f32]) {
        self.push_with(pcm, |_| {});
    }

    /// Emits every tick to the caller and publishes the latest pair to Bevy.
    pub fn push_with(&mut self, pcm: &[f32], emit: impl FnMut(Frame)) {
        self.stream.push(pcm, emit);
        self.outgoing.write(self.stream.frames());
    }

    pub fn flush(&mut self, partial: PartialTick) {
        self.flush_with(partial, |_| {});
    }

    /// Emits every drained tick and publishes the latest pair to Bevy.
    pub fn flush_with(&mut self, partial: PartialTick, emit: impl FnMut(Frame)) {
        self.stream.flush(partial, emit);
        self.outgoing.write(self.stream.frames());
    }

    pub fn reset(&mut self, cmvn: Cmvn) {
        self.stream.reset(cmvn);
        self.outgoing.write(self.stream.frames());
    }

    pub fn lookahead_ticks(&self) -> usize {
        self.stream.lookahead_ticks()
    }
}

/// Use as a resource or attach to an entity with [`LipSyncReceiver`].
#[derive(Resource)]
pub struct LipSyncFrames {
    incoming: Output<FramePair>,
}

#[derive(Component)]
pub struct LipSyncReceiver(pub LipSyncFrames);

impl LipSyncFrames {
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

/// Connect a lip-sync stream to Bevy. Each update receives the latest pair.
pub fn connect<F: Frontend>(stream: LipSync<F>) -> (LipSyncInput<F>, LipSyncFrames) {
    let (outgoing, incoming) = triple_buffer(&stream.frames());
    (
        LipSyncInput { stream, outgoing },
        LipSyncFrames { incoming },
    )
}

#[derive(SystemSet, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ReceiveLipSync;

pub struct PyokoPlugin;

impl Plugin for PyokoPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(PreUpdate, receive_lip_sync.in_set(ReceiveLipSync));
    }
}

fn receive_lip_sync(
    resource: Option<ResMut<LipSyncFrames>>,
    mut entities: Query<&mut LipSyncReceiver>,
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
        let (mut audio, frames) = connect(LipSync::new(16_000).unwrap());
        let mut app = App::new();
        app.insert_resource(frames).add_plugins(PyokoPlugin);
        audio.push(&[0.0; 320]);
        audio.push(&[0.0; 800]);
        app.update();
        let pair = app.world().resource::<LipSyncFrames>().pair();
        assert_eq!((pair.previous.tick, pair.current.tick), (3, 4));
        audio.push(&[0.0; 80]);
        audio.flush(PartialTick::Pad);
        drop(audio);
        app.update();
        let pair = app.world().resource::<LipSyncFrames>().pair();
        assert_eq!((pair.previous.tick, pair.current.tick), (7, 8));
    }

    #[test]
    fn each_entity_receives_its_own_stream() {
        let (mut a, frames_a) = connect(LipSync::dsp(16_000).unwrap());
        let (mut b, frames_b) = connect(LipSync::dsp(16_000).unwrap());
        let mut app = App::new();
        app.add_plugins(PyokoPlugin);
        let first = app.world_mut().spawn(LipSyncReceiver(frames_a)).id();
        let second = app.world_mut().spawn(LipSyncReceiver(frames_b)).id();
        a.push(&[0.0; 320]);
        b.push(&[0.0; 480]);
        app.update();
        assert_eq!(
            app.world()
                .get::<LipSyncReceiver>(first)
                .unwrap()
                .0
                .pair()
                .current
                .tick,
            2
        );
        assert_eq!(
            app.world()
                .get::<LipSyncReceiver>(second)
                .unwrap()
                .0
                .pair()
                .current
                .tick,
            3
        );
    }

    #[test]
    fn lip_sync_ticks_are_available_to_the_producer_and_bevy() {
        let stream = LipSync::dsp(16_000).unwrap();
        let (mut audio, frames) = connect(stream);
        let mut app = App::new();
        app.add_plugins(PyokoPlugin);
        let entity = app.world_mut().spawn(LipSyncReceiver(frames)).id();
        let pcm: Vec<_> = (0..400).map(|i| 0.3 * (i as f32 * 0.1).sin()).collect();
        let mut emitted = Vec::new();
        audio.push_with(&pcm, |frame| emitted.push(frame));
        audio.flush_with(PartialTick::Pad, |frame| emitted.push(frame));
        assert_eq!(emitted.len(), 3);
        assert!(emitted[1].level > 0.5);
        app.update();
        let receiver = &app.world().get::<LipSyncReceiver>(entity).unwrap().0;
        let pair = receiver.pair();
        assert_eq!([pair.previous, pair.current], emitted[1..]);
        assert_eq!(receiver.sample(0.025).tick, 2);
        audio.reset(Cmvn::Clear);
        app.update();
        assert_eq!(
            app.world().get::<LipSyncReceiver>(entity).unwrap().0.pair(),
            FramePair::default()
        );
    }
}
