//! Real-time lip sync for streaming speech in native and WebAssembly applications.
//!
//! Load a [`Model`] once and create one [`Stream`] per independent audio source.
//! Pass mono `f32` samples at the source's actual rate. Chunk sizes need not
//! match the 10 ms output cadence. In particular, keep the same stream across
//! network packets, even when packets contain less than one frame.
//!
//! ```
//! # #[cfg(feature = "bundled")] {
//! let model = pyoko::Model::bundled();
//! let mut stream = model.stream(48_000)?;
//! let audio = [0.0; 4_800];
//! let mut count = 0;
//! for packet in audio.chunks(128) {
//!     stream.push(packet, |frame| {
//!         count += 1;
//!         // Schedule frame.vowels at frame.seconds() on the audio clock.
//!     });
//! }
//! stream.flush(|_| count += 1);
//! assert_eq!(count, 10);
//! # }
//! # Ok::<(), pyoko::Error>(())
//! ```
//!
//! # Timing and rendering
//!
//! For buffered TTS, run ahead of playback by [`Model::lookahead`] ticks and
//! schedule poses by [`Frame::seconds`]. The first frame becomes available
//! after one interval plus the lookahead. Call [`Stream::flush`] at the end
//! of the utterance and [`Stream::reset`] when playback is interrupted.
//! For a live microphone, keep feeding audio through pauses and forward the
//! latest pose to the renderer.
//!
//! Apply [`Frame::vowels`] directly to the five VRM mouth expressions or
//! to Live2D rigs with `ParamA`, `ParamI`, `ParamU`, `ParamE` and `ParamO`.
//! Use [`Frame::open`] and [`Frame::form`] for a two-parameter Live2D rig.
//! Restore the neutral [`Frame::default`] when playback stops.
//!
//! The default `bundled` feature includes the trained GGUF. Disable it and
//! use [`Model::from_gguf`] to supply weights at runtime.

#![forbid(unsafe_code)]
#![deny(missing_docs, rustdoc::broken_intra_doc_links)]

mod audio;
mod model;

use audio::Audio;
pub use model::Model;

/// Number of mouth frames per second of audio.
pub const TICKS_PER_SECOND: u32 = 100;
const MAX_SAMPLE_RATE: u32 = 192_000;

/// Errors when loading weights or opening an audio stream.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The input sample rate must be between 8,000 and 192,000 Hz, inclusive.
    #[error("unsupported sample rate {0} Hz")]
    SampleRate(u32),
    /// The GGUF file or model geometry is invalid, or state allocation failed.
    #[error(transparent)]
    Model(#[from] paperhako::Error),
}

/// One render-ready mouth pose. All channels except `form` are in `0..=1`.
///
/// The rest pose has zero weights. Do not normalize the vowels or multiply
/// them by speech or closure again. Their sum carries articulation strength.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Frame {
    /// End of the 10 ms source interval, starting at tick 1. Tick 0 is the initial pose.
    pub tick: u64,
    /// Blend weights in A, I, U, E, O order (VRM 1.0 `aa`, `ih`, `ou`, `ee`, `oh`).
    pub vowels: [f32; 5],
    /// Vertical opening, suitable for Live2D `ParamMouthOpenY`.
    pub open: f32,
    /// Lip shape from rounded (-1) to spread (+1), for `ParamMouthForm`.
    pub form: f32,
    /// Bilabial contact, as in /m/, /b/ and /p/. Silence alone is not contact.
    pub closure: f32,
    /// Estimated speech activity, including consonants.
    pub speech: f32,
}

impl Frame {
    /// Source timestamp in seconds, excluding model lookahead.
    #[must_use]
    pub fn seconds(self) -> f64 {
        self.tick as f64 / f64::from(TICKS_PER_SECOND)
    }

    // A digital cut may land in the middle of a vowel. Forget speech and
    // contact immediately, but let the rendered pose return to rest.
    fn relax(self) -> Self {
        let fade = |x: f32| if x.abs() < 0.01 { 0.0 } else { 0.65 * x };
        Self {
            vowels: self.vowels.map(fade),
            open: fade(self.open),
            form: fade(self.form),
            ..Self::default()
        }
    }
}

/// A single audio clock, acoustic history and reusable inference workspace.
///
/// Each stream handles one mono source at a fixed sample rate. Pushing
/// arbitrary packets and flushing a stream do not allocate. Use the stream
/// from a single thread at a time.
pub struct Stream {
    sample_rate: u32,
    phase: u32,
    ticks: usize,
    audio: Audio,
    state: model::State,
    latest: Frame,
}

impl Stream {
    fn new(model: &Model, sample_rate: u32) -> Result<Self, Error> {
        if !(8_000..=MAX_SAMPLE_RATE).contains(&sample_rate) {
            return Err(Error::SampleRate(sample_rate));
        }
        Ok(Self {
            sample_rate,
            phase: 0,
            ticks: 0,
            audio: Audio::new(sample_rate),
            state: model::State::new(model)?,
            latest: Frame::default(),
        })
    }

    /// Input sample rate in Hz.
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Most recent output, or the neutral tick-zero frame before the first emission.
    #[must_use]
    pub fn latest(&self) -> Frame {
        self.latest
    }

    /// Exact number of frames the next [`push`](Self::push) of this size will emit.
    #[must_use]
    pub fn output_frames(&self, samples: usize) -> usize {
        let rate = self.sample_rate as usize;
        let hz = TICKS_PER_SECOND as usize;
        let ticks = samples / rate * hz + (samples % rate * hz + self.phase as usize) / rate;
        let delay = self.state.lookahead().saturating_sub(self.ticks);
        ticks.saturating_sub(delay)
    }

    /// Number of frames waiting for [`flush`](Self::flush), including a partial tick.
    /// Each 10 ms boundary rounds up to the next whole input sample.
    #[must_use]
    pub fn pending_frames(&self) -> usize {
        // A fractional boundary rounds up to a whole sample. Its remainder is below 100.
        self.ticks.min(self.state.lookahead()) + usize::from(self.phase >= TICKS_PER_SECOND)
    }

    /// Consumes mono PCM and delivers every newly available frame in time order.
    ///
    /// Samples are clamped to `-1..=1`. Non-finite input is treated as zero.
    /// Use an empty closure to retain only [`latest`](Self::latest).
    /// Empty input is a no-op. Supply actual zero samples to advance through silence.
    pub fn push(&mut self, pcm: &[f32], mut emit: impl FnMut(Frame)) {
        let rate = self.sample_rate;
        let lookahead = self.state.lookahead();
        self.phase = (self.phase + (pcm.len() % rate as usize) as u32 * TICKS_PER_SECOND) % rate;
        self.audio.push(pcm, |mel| {
            let scores = self.state.infer(mel).expect("validated network dimensions");
            self.ticks += 1;
            if self.ticks <= lookahead {
                return;
            }
            // A flush preserves the public clock but the next utterance starts at rest.
            let previous = if self.ticks == lookahead + 1 {
                Frame::default()
            } else {
                self.latest
            };
            let mut frame = match scores {
                Some(scores) => decode(previous, scores),
                None => previous.relax(),
            };
            frame.tick = self.latest.tick + 1;
            self.latest = frame;
            emit(self.latest);
        });
    }

    /// Finishes one utterance. Pads its last partial tick, drains lookahead
    /// and clears acoustic history. No extra ticks are emitted for the padding.
    ///
    /// For audio cut off mid-vowel, push up to 150 ms of silence before
    /// flushing if the renderer should follow the mouth back to rest.
    ///
    /// The last frame and clock are retained. Repeated calls emit nothing.
    /// Use [`reset`](Self::reset) instead when playback is interrupted.
    pub fn flush(&mut self, mut emit: impl FnMut(Frame)) {
        if self.pending_frames() != 0 {
            let zeros = [0.0; (MAX_SAMPLE_RATE / TICKS_PER_SECOND) as usize];
            let partial = usize::from(self.phase >= TICKS_PER_SECOND);
            for _ in 0..self.state.lookahead() + partial {
                let samples = (self.sample_rate - self.phase).div_ceil(TICKS_PER_SECOND);
                self.push(&zeros[..samples as usize], &mut emit);
            }
        }
        self.clear_history();
    }

    fn clear_history(&mut self) {
        self.phase = 0;
        self.ticks = 0;
        self.audio.reset();
        self.state.reset();
    }

    /// Discards pending samples and history, restarting the clock at tick zero.
    pub fn reset(&mut self) {
        self.clear_history();
        self.latest = Frame::default();
    }
}

fn decode(previous: Frame, scores: [f32; 8]) -> Frame {
    let closure = scores[5];
    let speech = scores[6];
    let gate = ((speech - 0.40) * 2.0).clamp(0.0, 1.0);
    let seal = ((closure - 0.14) * 2.5).clamp(0.0, 0.9);
    let weight = (scores[7] * 1.25).min(1.0) * gate;
    let target: [f32; 5] = std::array::from_fn(|i| scores[i] * weight);
    // Smooth held vowels while following the first syllable and vowel changes quickly.
    let change = target
        .iter()
        .zip(previous.vowels)
        .map(|(next, last)| (next - last).abs())
        .sum::<f32>()
        .min(1.0);
    let onset = (speech - previous.speech).max(0.0);
    let blend = 0.15 + 0.30 * (change + onset);
    let vowels = std::array::from_fn(|i| {
        let value = ((1.0 - blend) * previous.vowels[i] + blend * target[i]) * (1.0 - seal);
        if value < 0.002 { 0.0 } else { value }
    });

    // Respond to large excursions and close on a bilabial even between quiet vowels.
    let [a, i, u, e, o] = vowels;
    let jaw = (a + 0.5 * i + 0.35 * u + 0.7 * (e + o)).min(1.0);
    let delta = jaw - previous.open;
    let open = previous.open + (0.4 + 0.6 * seal.max(delta.abs())) * delta;
    // Keep rounding visible as the mouth narrows for /u/ and /w/.
    let rounded = u + 0.85 * o;
    let shape = 0.9 * i + 0.5 * e - rounded * (1.0 + 0.6 * (1.0 - rounded));
    let form = previous.form + 0.4 * (shape - previous.form);
    Frame {
        tick: 0,
        vowels,
        speech,
        closure,
        open: if open < 0.002 { 0.0 } else { open },
        form: if form.abs() < 0.002 { 0.0 } else { form },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounded_and_spread_vowels_close_even_while_speech_continues() {
        for (vowel, sign) in [(1, 1.0), (2, -1.0)] {
            let mut scores = [0.0; 8];
            scores[vowel] = 1.0;
            scores[6..].fill(1.0);
            let mut pose = Frame::default();
            for _ in 0..12 {
                pose = decode(pose, scores);
            }
            assert!(pose.open > 0.2 && pose.form * sign > 0.5);
            scores[5] = 1.0;
            let closed = decode(pose, scores);
            assert!(closed.open < 0.1 && closed.vowels[vowel] < 0.15);
            scores[5] = 0.0;
            assert!(decode(closed, scores).open > closed.open);
        }
    }
}
