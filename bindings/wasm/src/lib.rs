//! WebAssembly compute ABI for lip-sync streams and optional animation.

use std::alloc::{Layout, alloc, dealloc};
use std::ptr::null_mut;

use pyoko_core::{
    Animator, AnimatorFrame, Cmvn, ControlError, DialogueEvent, Emotion, Frame, LipSync, Parameter,
    PartialTick, Persona, SampleRateError, TICK_SECONDS,
    frontend::{Dsp, Frontend, Micro},
    rig::PARAMETER_COUNT,
};

const PCM_CAPACITY: usize = 4096;
const BATCH_CAPACITY: usize = PCM_CAPACITY.div_ceil(80) + 1;
const ACOUSTIC_WORDS: usize = 12;
const ANIMATOR_WORDS: usize = 2 + PARAMETER_COUNT + 4;

type Estimator = Box<dyn Frontend + Send + Sync>;

pub struct WasmStream {
    stream: LipSync<Estimator>,
    pcm: [f32; PCM_CAPACITY],
    input_gain: f32,
    output: Output,
}

struct Output {
    pair: [u32; 2 * ACOUSTIC_WORDS],
    batch: [u32; BATCH_CAPACITY * ACOUSTIC_WORDS],
    count: usize,
}

fn pack_lip_sync(frame: Frame, out: &mut [u32]) {
    out[0] = frame.tick as u32;
    out[1] = (frame.tick >> 32) as u32;
    let values = [
        frame.voice,
        frame.closure,
        frame.accent,
        frame.breath,
        frame.level,
    ];
    for (word, value) in out[2..]
        .iter_mut()
        .zip(frame.vowels.into_iter().chain(values))
    {
        *word = value.to_bits();
    }
}

fn pack_frame(frame: AnimatorFrame, out: &mut [u32]) {
    out[0] = frame.tick as u32;
    out[1] = (frame.tick >> 32) as u32;
    for (word, value) in out[2..2 + PARAMETER_COUNT].iter_mut().zip(frame.values) {
        *word = value.to_bits();
    }
    out[2 + PARAMETER_COUNT] = frame.sprite.mouth as u32;
    out[3 + PARAMETER_COUNT] = u32::from(frame.sprite.eyes_closed);
    out[4 + PARAMETER_COUNT] = frame.sprite.dialogue as u32;
    out[ANIMATOR_WORDS - 1] = frame.level.to_bits();
}

impl Output {
    fn record(&mut self, frame: Frame) {
        let (previous, current) = self.pair.split_at_mut(ACOUSTIC_WORDS);
        previous.copy_from_slice(current);
        pack_lip_sync(frame, current);
        let start = self.count * ACOUSTIC_WORDS;
        self.batch[start..start + ACOUSTIC_WORDS].copy_from_slice(current);
        self.count += 1;
    }
}

impl WasmStream {
    fn create(sample_rate: u32, estimator: Estimator) -> *mut Self {
        let Ok(stream) = LipSync::with_frontend(sample_rate, estimator) else {
            return null_mut();
        };
        Box::into_raw(Box::new(Self {
            stream,
            pcm: [0.0; PCM_CAPACITY],
            input_gain: 1.0,
            output: Output {
                pair: [0; 2 * ACOUSTIC_WORDS],
                batch: [0; BATCH_CAPACITY * ACOUSTIC_WORDS],
                count: 0,
            },
        }))
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn protocol_version() -> u32 {
    4
}

fn staging_layout(len: usize) -> Option<Layout> {
    (len != 0).then(|| Layout::array::<u8>(len).ok()).flatten()
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_alloc(len: usize) -> *mut u8 {
    staging_layout(len).map_or(null_mut(), |layout| unsafe { alloc(layout) })
}

/// # Safety
/// A non-null pointer must have been returned by wasm_alloc with the same length.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wasm_free(ptr: *mut u8, len: usize) {
    if let Some(layout) = staging_layout(len).filter(|_| !ptr.is_null()) {
        unsafe { dealloc(ptr, layout) };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn lip_sync_create(rate: u32, frontend: u32) -> *mut WasmStream {
    if SampleRateError::check(rate).is_err() {
        return null_mut();
    }
    let estimator: Estimator = match frontend {
        #[cfg(feature = "bundled-weights")]
        0 => Box::new(Micro::default()),
        1 => Box::new(Dsp),
        _ => return null_mut(),
    };
    WasmStream::create(rate, estimator)
}

/// # Safety
/// Weights must be readable for len bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lip_sync_create_with_weights(
    rate: u32,
    weights: *const u8,
    len: usize,
) -> *mut WasmStream {
    if weights.is_null()
        || len == 0
        || len > isize::MAX as usize
        || SampleRateError::check(rate).is_err()
    {
        return null_mut();
    }
    let bytes = unsafe { std::slice::from_raw_parts(weights, len) };
    let Ok(micro) = Micro::from_bytes(bytes) else {
        return null_mut();
    };
    WasmStream::create(rate, Box::new(micro))
}

/// # Safety
/// A non-null handle must be live and exclusively owned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stream_destroy(handle: *mut WasmStream) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) });
    }
}

/// # Safety
/// A non-null handle must be live and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stream_pcm_ptr(handle: *mut WasmStream) -> *mut f32 {
    unsafe { handle.as_mut() }.map_or(null_mut(), |stream| stream.pcm.as_mut_ptr())
}

/// # Safety
/// A non-null handle must be live. Do not write to the returned buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stream_pair_ptr(handle: *const WasmStream) -> *const u32 {
    unsafe { handle.as_ref() }.map_or(std::ptr::null(), |stream| stream.output.pair.as_ptr())
}

/// # Safety
/// A non-null handle must be live. Do not write to the returned buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stream_batch_ptr(handle: *const WasmStream) -> *const u32 {
    unsafe { handle.as_ref() }.map_or(std::ptr::null(), |stream| stream.output.batch.as_ptr())
}

/// # Safety
/// A non-null handle must be live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stream_lookahead_ticks(handle: *const WasmStream) -> usize {
    unsafe { handle.as_ref() }.map_or(0, |handle| handle.stream.lookahead_ticks())
}

/// # Safety
/// A non-null handle must be live and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stream_push(handle: *mut WasmStream, len: usize) -> i32 {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    let Some(pcm) = handle.pcm.get_mut(..len) else {
        return -1;
    };
    if handle.input_gain != 1.0 {
        for sample in pcm.iter_mut() {
            *sample *= handle.input_gain;
        }
    }
    let output = &mut handle.output;
    output.count = 0;
    handle.stream.push(pcm, |frame| output.record(frame));
    output.count as i32
}

/// # Safety
/// A non-null handle must be live and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stream_flush(handle: *mut WasmStream, partial: u32) -> i32 {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    let partial = match partial {
        0 => PartialTick::Keep,
        1 => PartialTick::Pad,
        2 => PartialTick::Discard,
        _ => return -1,
    };
    let output = &mut handle.output;
    output.count = 0;
    handle.stream.flush(partial, |frame| output.record(frame));
    output.count as i32
}

/// # Safety
/// A non-null handle must be live and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stream_reset(handle: *mut WasmStream, preserve_cmvn: bool) -> i32 {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    let cmvn = if preserve_cmvn {
        Cmvn::Preserve
    } else {
        Cmvn::Clear
    };
    handle.stream.reset(cmvn);
    handle.output.pair.fill(0);
    handle.output.count = 0;
    0
}

/// # Safety
/// A non-null handle must be live and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stream_set_input_gain(handle: *mut WasmStream, gain: f32) -> i32 {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    if !(0.0..=16.0).contains(&gain) {
        return -1;
    }
    handle.input_gain = gain;
    0
}

fn control_tick(tick: f64) -> Option<u64> {
    (tick.fract() == 0.0 && (0.0..=9_007_199_254_740_991.0).contains(&tick)).then_some(tick as u64)
}

fn control_status(result: Result<(), ControlError>) -> i32 {
    match result {
        Ok(()) => 0,
        Err(ControlError::Late) => -2,
        Err(ControlError::Full) => -3,
    }
}

pub struct WasmAnimator {
    animator: Animator,
    input: [f32; ACOUSTIC_WORDS - 2],
    output: [u32; 2 * ANIMATOR_WORDS],
    last: Frame,
    smoothing: f32,
}

impl WasmAnimator {
    fn step(&mut self, mut input: Frame) {
        if input.tick == 0 {
            input.tick = self.last.tick.saturating_add(1);
        } else if input.tick <= self.last.tick {
            return;
        }

        // A worklet snapshot can skip ticks. Hold the previous input across the
        // gap and limit catch-up to one second after a long pause.
        if self.last.tick != 0 {
            let start = (self.last.tick + 1).max(input.tick.saturating_sub(99));
            for tick in start..input.tick {
                self.advance(Frame { tick, ..self.last });
            }
        }
        self.advance(input);
        self.last = input;
    }

    fn advance(&mut self, acoustic: Frame) {
        let frame = self.animator.step(acoustic);
        let (previous, current) = self.output.split_at_mut(ANIMATOR_WORDS);
        previous.copy_from_slice(current);
        pack_frame(frame, current);
        if self.smoothing < 1.0 {
            for parameter in [Parameter::JawOpen, Parameter::LipSeal]
                .into_iter()
                .chain(Parameter::VOWELS)
            {
                let index = parameter as usize + 2;
                let old = f32::from_bits(previous[index]);
                let new = f32::from_bits(current[index]);
                current[index] = (old + self.smoothing * (new - old)).to_bits();
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn animator_create(persona: u32) -> *mut WasmAnimator {
    let Ok(persona) = Persona::try_from(persona) else {
        return null_mut();
    };
    Box::into_raw(Box::new(WasmAnimator {
        animator: Animator::new(persona),
        input: [0.0; ACOUSTIC_WORDS - 2],
        output: [0; 2 * ANIMATOR_WORDS],
        last: Frame::default(),
        smoothing: 1.0,
    }))
}

/// # Safety
/// A non-null handle must be live and exclusively owned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn animator_destroy(handle: *mut WasmAnimator) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) });
    }
}

/// # Safety
/// A non-null handle must be live and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn animator_input_ptr(handle: *mut WasmAnimator) -> *mut f32 {
    unsafe { handle.as_mut() }.map_or(null_mut(), |handle| handle.input.as_mut_ptr())
}

/// # Safety
/// A non-null handle must be live. Do not write to the returned buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn animator_pair_ptr(handle: *const WasmAnimator) -> *const u32 {
    unsafe { handle.as_ref() }.map_or(std::ptr::null(), |handle| handle.output.as_ptr())
}

/// # Safety
/// A non-null handle must be live and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn animator_step(
    handle: *mut WasmAnimator,
    tick_low: u32,
    tick_high: u32,
) -> i32 {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    let [a, i, u, e, o, voice, closure, accent, breath, level] = handle.input;
    handle.step(Frame {
        tick: (u64::from(tick_high) << 32) | u64::from(tick_low),
        vowels: [a, i, u, e, o],
        voice,
        closure,
        accent,
        breath,
        level,
    });
    0
}

/// # Safety
/// A non-null handle must be live and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn animator_event(handle: *mut WasmAnimator, event: u32, tick: f64) -> i32 {
    let (Some(handle), Ok(event), Some(tick)) = (
        unsafe { handle.as_mut() },
        DialogueEvent::try_from(event),
        control_tick(tick),
    ) else {
        return -1;
    };
    if tick == 0 {
        handle.animator.event(event);
        0
    } else {
        control_status(handle.animator.event_at(tick, event))
    }
}

/// # Safety
/// A non-null handle must be live and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn animator_emotion(
    handle: *mut WasmAnimator,
    warmth: f32,
    tension: f32,
    surprise: f32,
    tick: f64,
) -> i32 {
    let (Some(handle), Some(tick)) = (unsafe { handle.as_mut() }, control_tick(tick)) else {
        return -1;
    };
    let emotion = Emotion {
        warmth,
        tension,
        surprise,
    };
    if tick == 0 {
        handle.animator.set_emotion(emotion);
        0
    } else {
        control_status(handle.animator.set_emotion_at(tick, emotion))
    }
}

/// # Safety
/// A non-null handle must be live and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn animator_set_mouth_smoothing(
    handle: *mut WasmAnimator,
    seconds: f32,
) -> i32 {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    if !(0.0..=1.0).contains(&seconds) {
        return -1;
    }
    handle.smoothing = if seconds == 0.0 {
        1.0
    } else {
        1.0 - (-(TICK_SECONDS as f32) / seconds).exp()
    };
    0
}

/// # Safety
/// A non-null handle must be live and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn animator_reset(handle: *mut WasmAnimator) -> i32 {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    handle.animator.reset();
    handle.output.fill(0);
    handle.last = Frame::default();
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_abi_validates_before_mutation_and_drains_reusable_buffers() {
        assert!(lip_sync_create(4_000, 1).is_null());
        assert!(lip_sync_create(16_000, 9).is_null());
        assert!(animator_create(9).is_null());
        assert_eq!(unsafe { stream_push(null_mut(), 160) }, -1);
        assert_eq!(unsafe { stream_flush(null_mut(), 0) }, -1);
        let stream = lip_sync_create(16_000, 1);
        assert!(!stream.is_null());
        unsafe {
            assert_eq!(stream_set_input_gain(stream, f32::NAN), -1);
            assert_eq!(stream_push(stream, PCM_CAPACITY + 1), -1);
            assert_eq!(stream_push(stream, 640), 4);
            let pair = std::slice::from_raw_parts(stream_pair_ptr(stream), 2 * ACOUSTIC_WORDS);
            assert_eq!([pair[0], pair[ACOUSTIC_WORDS]], [3, 4]);
            stream_destroy(stream);
        }

        let weights = include_bytes!("../../../assets/acoustic.pyk");
        let staging = wasm_alloc(weights.len());
        assert!(!staging.is_null());
        unsafe {
            std::ptr::copy_nonoverlapping(weights.as_ptr(), staging, weights.len());
            let raw = lip_sync_create_with_weights(16_000, staging, weights.len());
            wasm_free(staging, weights.len());
            assert!(!raw.is_null());
            assert_eq!(stream_push(raw, 880), 2);
            assert_eq!(stream_flush(raw, 9), -1);
            assert_eq!(stream_flush(raw, 1), 4);
            let batch = std::slice::from_raw_parts(stream_batch_ptr(raw), 4 * ACOUSTIC_WORDS);
            assert_eq!(
                batch
                    .as_chunks::<ACOUSTIC_WORDS>()
                    .0
                    .iter()
                    .map(|row| row[0])
                    .collect::<Vec<_>>(),
                [3, 4, 5, 6]
            );
            assert_eq!(stream_push(raw, 160), 0);
            assert_eq!(stream_flush(raw, 0), 1);
            assert_eq!(*stream_batch_ptr(raw), 7);
            assert_eq!(stream_reset(raw, true), 0);
            assert_eq!(*stream_pair_ptr(raw).add(ACOUSTIC_WORDS), 0);
            stream_destroy(raw);
        }
    }
}
