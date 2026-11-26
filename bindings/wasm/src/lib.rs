//! Standalone WebAssembly AudioWorklet and offline PCM runtime for pyoko.

use std::alloc::{Layout, alloc, dealloc};

use pyoko_core::{
    AcousticFrame, DialogueEvent, Dsp, Emotion, Engine, Frame, Frontend, Micro, Persona,
    frontend::FEATURE_COUNT, rig::PARAMETER_COUNT,
};

pub const WORKLET_CAPACITY: usize = 4096;
pub const FRAME_WORDS: usize = 2 + PARAMETER_COUNT + 3;
pub const PAIR_WORDS: usize = FRAME_WORDS * 2;

enum WasmFrontend {
    Micro(Box<Micro>),
    Dsp(Dsp),
}

impl Frontend for WasmFrontend {
    fn lookahead(&self) -> usize {
        match self {
            Self::Micro(micro) => micro.lookahead(),
            Self::Dsp(dsp) => dsp.lookahead(),
        }
    }

    fn infer(&mut self, features: &[f32; FEATURE_COUNT]) -> AcousticFrame {
        match self {
            Self::Micro(micro) => micro.infer(features),
            Self::Dsp(dsp) => dsp.infer(features),
        }
    }
}

pub struct WasmEngine {
    engine: Engine<WasmFrontend>,
    pcm: [f32; WORKLET_CAPACITY],
    out: [u32; PAIR_WORDS],
}

fn pack_frame(frame: Frame, out: &mut [u32]) {
    out[0] = frame.tick as u32;
    out[1] = (frame.tick >> 32) as u32;
    for (dst, value) in out[2..2 + PARAMETER_COUNT].iter_mut().zip(frame.values) {
        *dst = value.to_bits();
    }
    out[2 + PARAMETER_COUNT] = frame.sprite.mouth as u32;
    out[3 + PARAMETER_COUNT] = u32::from(frame.sprite.eyes_closed);
    out[4 + PARAMETER_COUNT] = frame.sprite.dialogue as u32;
}

impl WasmEngine {
    fn create(sample_rate: u32, frontend: WasmFrontend, persona: u32) -> *mut Self {
        let Ok(persona) = Persona::try_from(persona) else {
            return std::ptr::null_mut();
        };
        Engine::with_frontend(sample_rate, frontend, persona).map_or(
            std::ptr::null_mut(),
            |engine| {
                let mut instance = Self {
                    engine,
                    pcm: [0.0; WORKLET_CAPACITY],
                    out: [0; PAIR_WORDS],
                };
                instance.sync_out();
                Box::into_raw(Box::new(instance))
            },
        )
    }

    fn sync_out(&mut self) {
        let pair = self.engine.frames();
        pack_frame(pair.previous, &mut self.out[..FRAME_WORDS]);
        pack_frame(pair.current, &mut self.out[FRAME_WORDS..]);
    }
}

unsafe fn collect_batch(
    engine: &mut Engine<WasmFrontend>,
    out_frames: *mut u32,
    max_frames: usize,
    drive: impl FnOnce(&mut Engine<WasmFrontend>, &mut dyn FnMut(Frame)),
) -> i32 {
    if max_frames > isize::MAX as usize / (FRAME_WORDS * size_of::<u32>())
        || (max_frames != 0 && out_frames.is_null())
    {
        return -1;
    }
    let out = if max_frames == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(out_frames, max_frames * FRAME_WORDS) }
    };
    let mut written = 0_usize;
    let mut overflow = false;
    drive(engine, &mut |frame| {
        if let Some(slot) = out.get_mut(written * FRAME_WORDS..(written + 1) * FRAME_WORDS) {
            pack_frame(frame, slot);
            written += 1;
        } else {
            overflow = true;
        }
    });
    if overflow { -1 } else { written as i32 }
}

#[inline]
fn wasm_layout(len: usize) -> Option<Layout> {
    (len != 0 && len <= isize::MAX as usize)
        .then(|| Layout::from_size_align(len, 16).ok())
        .flatten()
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_alloc(len: usize) -> *mut u8 {
    let Some(layout) = wasm_layout(len) else {
        return std::ptr::null_mut();
    };
    unsafe { alloc(layout) }
}

/// # Safety
/// `ptr` must have been allocated by `wasm_alloc(len)` and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wasm_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() {
        return;
    }
    if let Some(layout) = wasm_layout(len) {
        unsafe { dealloc(ptr, layout) };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn engine_create(sample_rate: u32, frontend: u32, persona: u32) -> *mut WasmEngine {
    let frontend = match frontend {
        0 => {
            #[cfg(feature = "bundled-weights")]
            {
                WasmFrontend::Micro(Box::default())
            }
            #[cfg(not(feature = "bundled-weights"))]
            {
                return std::ptr::null_mut();
            }
        }
        1 => WasmFrontend::Dsp(Dsp),
        _ => return std::ptr::null_mut(),
    };
    WasmEngine::create(sample_rate, frontend, persona)
}

/// # Safety
/// For nonzero `len`, `weights` must point to `len` readable bytes of a `PYKO` model.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_create_with_weights(
    sample_rate: u32,
    weights: *const u8,
    len: usize,
    persona: u32,
) -> *mut WasmEngine {
    if weights.is_null() || len == 0 || len > isize::MAX as usize {
        return std::ptr::null_mut();
    }
    let bytes = unsafe { std::slice::from_raw_parts(weights, len) };
    let Ok(micro) = Micro::from_bytes(bytes) else {
        return std::ptr::null_mut();
    };
    WasmEngine::create(sample_rate, WasmFrontend::Micro(Box::new(micro)), persona)
}

/// # Safety
/// A non-null handle must have been created by `engine_create*` and be exclusively owned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_destroy(handle: *mut WasmEngine) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) });
    }
}

/// # Safety
/// Handle must be live and exclusively accessible while writing PCM samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_pcm_ptr(handle: *mut WasmEngine) -> *mut f32 {
    unsafe { handle.as_mut() }.map_or(std::ptr::null_mut(), |h| h.pcm.as_mut_ptr())
}

/// # Safety
/// Handle must be live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_out_ptr(handle: *const WasmEngine) -> *const u32 {
    unsafe { handle.as_ref() }.map_or(std::ptr::null(), |h| h.out.as_ptr())
}

/// Pushes `len` mono PCM samples from the staging buffer for AudioWorklet quanta.
/// Returns `-1` on invalid arguments, `0` when no new tick completed, `1` when `out` updated.
/// # Safety
/// Handle must be valid and exclusively owned, and `pcm[..len]` must be populated.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_push(handle: *mut WasmEngine, len: usize) -> i32 {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    if len > WORKLET_CAPACITY {
        return -1;
    }
    if len == 0 {
        return 0;
    }
    let mut updated = false;
    handle.engine.push(&handle.pcm[..len], |_| updated = true);
    if updated {
        handle.sync_out();
        1
    } else {
        0
    }
}

/// Flushes lookahead frames at stream end for AudioWorklet quanta.
/// Returns `-1` on invalid handle, `0` when no new frame was emitted, `1` when `out` updated.
/// # Safety
/// Handle must be valid and exclusively owned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_flush(handle: *mut WasmEngine) -> i32 {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    let mut updated = false;
    handle.engine.flush(|_| updated = true);
    if updated {
        handle.sync_out();
        1
    } else {
        0
    }
}

/// Pushes `len` mono PCM samples and writes every emitted 10 ms frame sequentially into `out_frames`.
/// Returns emitted frame count (`>= 0`) or `-1` on invalid args or overflow.
/// # Safety
/// `handle` must be exclusively owned and `out_frames` must be writable for `max_frames * FRAME_WORDS` words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_push_batch(
    handle: *mut WasmEngine,
    len: usize,
    out_frames: *mut u32,
    max_frames: usize,
) -> i32 {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    if len > WORKLET_CAPACITY {
        return -1;
    }
    if len == 0 {
        return 0;
    }
    let pcm = &handle.pcm[..len];
    let written = unsafe {
        collect_batch(
            &mut handle.engine,
            out_frames,
            max_frames,
            |engine, mut emit| {
                engine.push(pcm, &mut emit);
            },
        )
    };
    handle.sync_out();
    written
}

/// Flushes buffered lookahead frames sequentially into `out_frames`.
/// Returns emitted frame count (`>= 0`) or `-1` on invalid args or overflow.
/// # Safety
/// `handle` must be exclusively owned and `out_frames` must be writable for `max_frames * FRAME_WORDS` words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_flush_batch(
    handle: *mut WasmEngine,
    out_frames: *mut u32,
    max_frames: usize,
) -> i32 {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    let written = unsafe {
        collect_batch(
            &mut handle.engine,
            out_frames,
            max_frames,
            |engine, mut emit| {
                engine.flush(&mut emit);
            },
        )
    };
    handle.sync_out();
    written
}

/// # Safety
/// Handle must be valid and exclusively owned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_event(handle: *mut WasmEngine, event: u32) -> i32 {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    let Ok(event) = DialogueEvent::try_from(event) else {
        return -1;
    };
    handle.engine.performance_mut().event(event);
    0
}

/// # Safety
/// Handle must be valid and exclusively owned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_emotion(
    handle: *mut WasmEngine,
    warmth: f32,
    tension: f32,
    surprise: f32,
) -> i32 {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    handle.engine.performance_mut().set_emotion(Emotion {
        warmth,
        tension,
        surprise,
    });
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasm_engine_worklet_and_batch_lifecycle_work() {
        assert!(engine_create(16_000, 9, 0).is_null());
        assert!(engine_create(16_000, 0, 9).is_null());
        assert!(engine_create(4_000, 1, 0).is_null());
        assert!(unsafe { engine_push(std::ptr::null_mut(), 160) } == -1);
        assert!(unsafe { engine_flush(std::ptr::null_mut()) } == -1);

        let engine = engine_create(16_000, 1, 0);
        assert!(!engine.is_null());
        unsafe {
            assert_eq!(engine_push(engine, WORKLET_CAPACITY + 1), -1);
            assert_eq!(engine_push(engine, 0), 0);
            assert_eq!(engine_event(engine, 99), -1);
            assert_eq!(engine_event(engine, 3), 0);
            assert_eq!(engine_emotion(engine, 0.4, 0.1, 0.2), 0);

            let pcm = std::slice::from_raw_parts_mut(engine_pcm_ptr(engine), 640);
            pcm.fill(0.15);
            assert_eq!(engine_push(engine, 640), 1);
            assert_eq!(engine_push(engine, 80), 0);

            let out = std::slice::from_raw_parts(engine_out_ptr(engine), PAIR_WORDS);
            let cur_tick = u64::from(out[FRAME_WORDS]) | (u64::from(out[FRAME_WORDS + 1]) << 32);
            assert_eq!(cur_tick, 4);
            assert_eq!(out[FRAME_WORDS + 2 + PARAMETER_COUNT + 2], 2);
            engine_destroy(engine);
        }

        // Batch draining preserves every 10 ms frame across chunks + lookahead flush.
        let weights = include_bytes!("../../../assets/acoustic.pyk");
        let w_ptr = wasm_alloc(weights.len());
        assert!(!w_ptr.is_null());
        unsafe {
            std::ptr::copy_nonoverlapping(weights.as_ptr(), w_ptr, weights.len());
            let micro = engine_create_with_weights(16_000, w_ptr, weights.len(), 0);
            wasm_free(w_ptr, weights.len());
            assert!(!micro.is_null());

            std::slice::from_raw_parts_mut(engine_pcm_ptr(micro), 800).fill(0.12);
            let mut batch_buf = vec![0_u32; 8 * FRAME_WORDS];
            let push_frames = engine_push_batch(micro, 800, batch_buf.as_mut_ptr(), 8);
            assert_eq!(push_frames, 2); // 50 ms -> 5 ticks minus 3-tick lookahead
            let flush_frames = engine_flush_batch(micro, batch_buf.as_mut_ptr(), 8);
            assert_eq!(flush_frames, 3);
            engine_destroy(micro);
        }
    }
}
