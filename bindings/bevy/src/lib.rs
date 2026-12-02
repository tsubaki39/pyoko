//! Lock-free handoff from a PCM callback to a Bevy scene.

use std::ops::{Deref, DerefMut};

use bevy_app::{App, Plugin, PreUpdate};
use bevy_ecs::{prelude::*, schedule::SystemSet};
use pyoko::{Cmvn, FlushMode, Frame, FramePair, LipSync, TuningError, frontend::Frontend};
use triple_buffer::{Input, Output, triple_buffer};

/// The core Pyoko API.
pub use pyoko;

/// Common imports for Bevy applications using Pyoko.
pub mod prelude {
    pub use crate::pyoko::{
        Animator, AnimatorFrame, Cmvn, ControlError, DialogueMode, Emotion, FlushMode, Frame,
        LipSync, LipSyncLoadError, Parameter, Persona, Profile, ProfileError, ProfileOutputError,
        SampleRateError, TuningError, frontend::WeightError,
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

    pub fn flush(&mut self, mode: FlushMode) {
        self.flush_with(mode, |_| {});
    }

    /// Emits every drained tick and publishes the latest pair to Bevy.
    pub fn flush_with(&mut self, mode: FlushMode, emit: impl FnMut(Frame)) {
        self.stream.flush(mode, emit);
        self.outgoing.write(self.stream.frames());
    }

    pub fn reset(&mut self, cmvn: Cmvn) {
        self.stream.reset(cmvn);
        self.outgoing.write(self.stream.frames());
    }

    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.stream.sample_rate()
    }

    #[must_use]
    pub fn read(&self) -> Frame {
        self.stream.read()
    }

    pub fn set_input_gain(&mut self, gain: f32) -> Result<(), TuningError> {
        self.stream.set_input_gain(gain)
    }

    #[must_use]
    pub fn lookahead_ticks(&self) -> usize {
        self.stream.lookahead_ticks()
    }
}

/// The latest lip-sync frames. Insert as a resource or wrap in a [`LipSyncReceiver`]
/// to attach an independent stream to an entity.
#[derive(Resource)]
pub struct LipSyncFrames {
    incoming: Output<FramePair>,
}

impl LipSyncFrames {
    #[must_use]
    pub fn pair(&self) -> FramePair {
        *self.incoming.output_buffer()
    }

    #[must_use]
    pub fn read(&self) -> Frame {
        self.pair().current
    }

    #[must_use]
    pub fn sample(&self, audio_seconds: f64) -> Frame {
        self.pair().sample(audio_seconds)
    }

    fn receive(&mut self) {
        self.incoming.update();
    }
}

/// The latest lip-sync frames for an individual entity.
#[derive(Component)]
pub struct LipSyncReceiver(pub LipSyncFrames);

impl From<LipSyncFrames> for LipSyncReceiver {
    fn from(frames: LipSyncFrames) -> Self {
        Self(frames)
    }
}

impl Deref for LipSyncReceiver {
    type Target = LipSyncFrames;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for LipSyncReceiver {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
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
    mut receivers: Query<&mut LipSyncReceiver>,
) {
    if let Some(mut frames) = resource {
        frames.receive();
    }
    for mut receiver in &mut receivers {
        receiver.receive();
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
        audio.flush(FlushMode::Pad);
        drop(audio);
        app.update();
        let pair = app.world().resource::<LipSyncFrames>().pair();
        assert_eq!((pair.previous.tick, pair.current.tick), (7, 8));

        let world = app.world_mut();
        let entity = world.resource_entity::<LipSyncFrames>();
        let frames = world.remove_resource::<LipSyncFrames>().unwrap();
        world.insert_resource(frames);
        assert_eq!(world.resource_entity::<LipSyncFrames>(), entity);
        assert_eq!(world.resource::<LipSyncFrames>().pair(), pair);
    }

    #[test]
    fn resource_and_components_receive_independent_streams() {
        let (mut a, frames_a) = connect(LipSync::dsp(16_000).unwrap());
        let (mut b, frames_b) = connect(LipSync::dsp(16_000).unwrap());
        let mut app = App::new();
        app.add_plugins(PyokoPlugin);
        let first = app.world_mut().spawn(LipSyncReceiver::from(frames_a)).id();
        let second = app.world_mut().spawn(LipSyncReceiver::from(frames_b)).id();
        let (mut shared, frames) = connect(LipSync::dsp(16_000).unwrap());
        app.world_mut().commands().insert_resource(frames);
        app.world_mut().flush();
        app.add_systems(
            bevy_app::PostUpdate,
            move |shared: Res<LipSyncFrames>, receivers: Query<&LipSyncReceiver>| {
                assert_eq!(shared.read().tick, 1);
                assert_eq!(receivers.get(first).unwrap().read().tick, 2);
                assert_eq!(receivers.get(second).unwrap().read().tick, 3);
            },
        );
        shared.push(&[0.0; 160]);
        a.push(&[0.0; 320]);
        b.push(&[0.0; 480]);
        app.update();
    }

    #[test]
    fn lip_sync_ticks_are_available_to_the_producer_and_bevy() {
        let stream = LipSync::dsp(16_000).unwrap();
        let (mut audio, frames) = connect(stream);
        let mut app = App::new();
        app.add_plugins(PyokoPlugin);
        let entity = app.world_mut().spawn(LipSyncReceiver::from(frames)).id();
        let pcm: Vec<_> = (0..400).map(|i| 0.3 * (i as f32 * 0.1).sin()).collect();
        assert_eq!(audio.sample_rate(), 16_000);
        audio.set_input_gain(1.0).unwrap();
        let mut emitted = Vec::new();
        audio.push_with(&pcm, |frame| emitted.push(frame));
        audio.flush_with(FlushMode::Pad, |frame| emitted.push(frame));
        assert_eq!(emitted.len(), 3);
        assert_eq!(audio.read(), emitted[2]);
        assert!(emitted[1].level > 0.5);
        app.update();
        let receiver = app.world().get::<LipSyncReceiver>(entity).unwrap();
        assert_eq!(receiver.read(), emitted[2]);
        let pair = receiver.pair();
        assert_eq!([pair.previous, pair.current], emitted[1..]);
        assert_eq!(receiver.sample(0.025).tick, 2);
        audio.reset(Cmvn::Clear);
        app.update();
        assert_eq!(
            app.world().get::<LipSyncReceiver>(entity).unwrap().pair(),
            FramePair::default()
        );
    }
}
