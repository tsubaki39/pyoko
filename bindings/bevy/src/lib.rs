//! Lock-free handoff from a PCM callback to a Bevy scene.

use bevy_app::{App, Plugin, PreUpdate};
use bevy_ecs::{prelude::*, schedule::SystemSet};
use pyoko::{
    Character, Cmvn, ControlError, DialogueEvent, Emotion, Frame, FramePair, LipSync, LipSyncFrame,
    LipSyncPair, PartialTick, frontend::Frontend,
};
use triple_buffer::{Input, Output, triple_buffer};

/// The core Pyoko API.
pub use pyoko;

/// Common imports for Bevy applications using Pyoko.
pub mod prelude {
    pub use crate::pyoko::{
        Animator, Character, Cmvn, Frame, LipSync, LipSyncFrame, Parameter, PartialTick, Profile,
    };
    pub use crate::{
        CharacterFrames, CharacterInput, CharacterReceiver, LipSyncFrames, LipSyncInput,
        LipSyncReceiver, PyokoPlugin, ReceiveCharacter, ReceiveLipSync, connect_character,
        connect_lip_sync,
    };
}

/// Moves with the PCM producer and publishes the latest pair for rendering.
pub struct CharacterInput<F> {
    character: Character<F>,
    outgoing: Input<FramePair>,
}

impl<F: Frontend> CharacterInput<F> {
    pub fn push(&mut self, pcm: &[f32]) {
        self.character.push(pcm, |_| {});
        self.outgoing.write(self.character.frames());
    }

    pub fn flush(&mut self, partial: PartialTick) {
        self.character.flush(partial, |_| {});
        self.outgoing.write(self.character.frames());
    }

    pub fn reset(&mut self, cmvn: Cmvn) {
        self.character.reset(cmvn);
        self.outgoing.write(self.character.frames());
    }

    pub fn lookahead_ticks(&self) -> usize {
        self.character.lookahead_ticks()
    }

    /// Schedule a dialogue event for the next input tick.
    pub fn event(&mut self, event: DialogueEvent) -> Result<(), ControlError> {
        self.character.event(event)
    }

    /// Schedule a dialogue event for a specific 100 Hz audio tick.
    pub fn event_at(&mut self, tick: u64, event: DialogueEvent) -> Result<(), ControlError> {
        self.character.event_at(tick, event)
    }

    /// Schedule emotion for the next input tick.
    pub fn set_emotion(&mut self, emotion: Emotion) -> Result<(), ControlError> {
        self.character.set_emotion(emotion)
    }

    /// Schedule emotion for a specific 100 Hz audio tick.
    pub fn set_emotion_at(&mut self, tick: u64, emotion: Emotion) -> Result<(), ControlError> {
        self.character.set_emotion_at(tick, emotion)
    }
}

/// Use as a resource or attach to an entity with [`CharacterReceiver`].
#[derive(Resource)]
pub struct CharacterFrames {
    incoming: Output<FramePair>,
}

#[derive(Component)]
pub struct CharacterReceiver(pub CharacterFrames);

impl CharacterFrames {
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

/// Connect a character stream and receive its latest frame pair in Bevy.
/// Each Bevy update receives the latest published pair, allowing unread pairs to be replaced.
pub fn connect_character<F: Frontend>(
    character: Character<F>,
) -> (CharacterInput<F>, CharacterFrames) {
    let latest = character.frames();
    let (outgoing, incoming) = triple_buffer(&latest);
    (
        CharacterInput {
            character,
            outgoing,
        },
        CharacterFrames { incoming },
    )
}

/// PCM producer for acoustic estimates on the audio thread.
pub struct LipSyncInput<F> {
    stream: LipSync<F>,
    outgoing: Input<LipSyncPair>,
}

impl<F: Frontend> LipSyncInput<F> {
    /// Emits each tick to the caller and publishes the latest pair to Bevy.
    pub fn push(&mut self, pcm: &[f32], emit: impl FnMut(LipSyncFrame)) {
        self.stream.push(pcm, emit);
        self.outgoing.write(self.stream.frames());
    }

    pub fn flush(&mut self, partial: PartialTick, emit: impl FnMut(LipSyncFrame)) {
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
    incoming: Output<LipSyncPair>,
}

#[derive(Component)]
pub struct LipSyncReceiver(pub LipSyncFrames);

impl LipSyncFrames {
    pub fn pair(&self) -> LipSyncPair {
        *self.incoming.output_buffer()
    }

    pub fn sample(&self, audio_seconds: f64) -> LipSyncFrame {
        self.pair().sample(audio_seconds)
    }

    fn receive(&mut self) {
        self.incoming.update();
    }
}

pub fn connect_lip_sync<F: Frontend>(stream: LipSync<F>) -> (LipSyncInput<F>, LipSyncFrames) {
    let (outgoing, incoming) = triple_buffer(&stream.frames());
    (
        LipSyncInput { stream, outgoing },
        LipSyncFrames { incoming },
    )
}

#[derive(SystemSet, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ReceiveCharacter;

#[derive(SystemSet, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ReceiveLipSync;

pub struct PyokoPlugin;

impl Plugin for PyokoPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(
            PreUpdate,
            (
                receive_character.in_set(ReceiveCharacter),
                receive_lip_sync.in_set(ReceiveLipSync),
            ),
        );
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

fn receive_character(
    resource: Option<ResMut<CharacterFrames>>,
    mut entities: Query<&mut CharacterReceiver>,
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
        let (mut audio, frames) = connect_character(Character::new(16_000).unwrap());
        let mut app = App::new();
        app.insert_resource(frames).add_plugins(PyokoPlugin);
        audio.push(&[0.0; 320]);
        audio.push(&[0.0; 800]);
        app.update();
        let pair = app.world().resource::<CharacterFrames>().pair();
        assert_eq!((pair.previous.tick, pair.current.tick), (3, 4));
        audio.push(&[0.0; 80]);
        audio.flush(PartialTick::Pad);
        drop(audio);
        app.update();
        let pair = app.world().resource::<CharacterFrames>().pair();
        assert_eq!((pair.previous.tick, pair.current.tick), (7, 8));
    }

    #[test]
    fn each_character_receives_its_own_stream() {
        let (mut a, frames_a) =
            connect_character(Character::dsp(16_000, pyoko::Persona::Balanced).unwrap());
        let (mut b, frames_b) =
            connect_character(Character::dsp(16_000, pyoko::Persona::Balanced).unwrap());
        let mut app = App::new();
        app.add_plugins(PyokoPlugin);
        let first = app.world_mut().spawn(CharacterReceiver(frames_a)).id();
        let second = app.world_mut().spawn(CharacterReceiver(frames_b)).id();
        a.push(&[0.0; 320]);
        b.push(&[0.0; 480]);
        app.update();
        assert_eq!(
            app.world()
                .get::<CharacterReceiver>(first)
                .unwrap()
                .0
                .pair()
                .current
                .tick,
            2
        );
        assert_eq!(
            app.world()
                .get::<CharacterReceiver>(second)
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
        let (mut audio, frames) = connect_lip_sync(stream);
        let mut app = App::new();
        app.add_plugins(PyokoPlugin);
        let entity = app.world_mut().spawn(LipSyncReceiver(frames)).id();
        let pcm: Vec<_> = (0..400).map(|i| 0.3 * (i as f32 * 0.1).sin()).collect();
        let mut emitted = Vec::new();
        audio.push(&pcm, |frame| emitted.push(frame));
        audio.flush(PartialTick::Pad, |frame| emitted.push(frame));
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
            LipSyncPair::default()
        );
    }
}
