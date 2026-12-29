//! C and WebAssembly entry points. Models may be shared across threads.
//! A stream has one owner and must not be used concurrently.

#![deny(unsafe_op_in_unsafe_fn)]

use pyoko::{Frame, Model, Stream};
use std::ptr;

#[cfg(target_family = "wasm")]
mod wasm;

/// Returns the version of this C interface.
#[unsafe(no_mangle)]
pub extern "C" fn pyoko_abi_version() -> u32 {
    8
}

/// Returns a new reference to the bundled model, or NULL if built without it.
#[unsafe(no_mangle)]
pub extern "C" fn pyoko_model_bundled() -> *mut Model {
    #[cfg(feature = "bundled")]
    return Box::into_raw(Box::new(Model::bundled()));
    #[cfg(not(feature = "bundled"))]
    ptr::null_mut()
}

/// Loads a TonePrism GGUF file. Returns NULL on error.
/// The file bytes can be released immediately after the call.
///
/// # Safety
/// A non-null pointer must be readable for len bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_model_load(bytes: *const u8, len: usize) -> *mut Model {
    if bytes.is_null() || len > isize::MAX as usize {
        return ptr::null_mut();
    }
    let data = unsafe { std::slice::from_raw_parts(bytes, len) };
    Model::from_gguf(data).map_or(ptr::null_mut(), |model| Box::into_raw(Box::new(model)))
}

/// Returns the required lookahead in 10 ms ticks, or zero for NULL.
///
/// # Safety
/// A non-null model must be live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_model_lookahead(model: *const Model) -> usize {
    unsafe { model.as_ref() }.map_or(0, Model::lookahead)
}

/// Releases this model handle. Existing streams retain their weights.
///
/// # Safety
/// Pass NULL or an owned model handle exactly once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_model_free(model: *mut Model) {
    if !model.is_null() {
        drop(unsafe { Box::from_raw(model) });
    }
}

/// Creates an independent stream. Accepts 8000 to 192000 Hz. Returns NULL on error.
///
/// # Safety
/// A non-null model must be live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_stream_new(model: *const Model, sample_rate: u32) -> *mut Stream {
    unsafe { model.as_ref() }
        .and_then(|m| m.stream(sample_rate).ok())
        .map_or(ptr::null_mut(), |s| Box::into_raw(Box::new(s)))
}

/// Releases a stream and its reference to the model.
///
/// # Safety
/// Pass NULL or an owned stream handle exactly once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_stream_free(stream: *mut Stream) {
    if !stream.is_null() {
        drop(unsafe { Box::from_raw(stream) });
    }
}

/// Consumes len mono float samples. Returns the number of emitted frames.
/// Reserve ceil(100.0 * len / sample_rate) frames, or pass NULL and zero capacity
/// to discard intermediate frames and use pyoko_read. Returns -1 on invalid
/// arguments or -2 on insufficient capacity. Errors leave the stream unchanged.
///
/// # Safety
/// The stream must be exclusively accessible. The input must be readable for
/// len floats (NULL is allowed for zero length). Non-null output must be writable
/// for capacity frames. All buffers must be aligned and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_push(
    stream: *mut Stream,
    pcm: *const f32,
    len: usize,
    output: *mut Frame,
    capacity: usize,
) -> isize {
    let Some(stream) = (unsafe { stream.as_mut() }) else {
        return -1;
    };
    let samples = if len == 0 {
        &[]
    } else if pcm.is_null() || len > isize::MAX as usize / size_of::<f32>() {
        return -1;
    } else {
        unsafe { std::slice::from_raw_parts(pcm, len) }
    };
    let count = stream.output_frames(len);
    unsafe { write_frames(output, capacity, count, |emit| stream.push(samples, emit)) }
}

/// Finishes the utterance and drains the last partial tick and lookahead.
/// Reserve lookahead + 1 frames. Output and errors follow pyoko_push.
///
/// # Safety
/// The stream must be exclusively accessible and output follows pyoko_push.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_flush(
    stream: *mut Stream,
    output: *mut Frame,
    capacity: usize,
) -> isize {
    let Some(stream) = (unsafe { stream.as_mut() }) else {
        return -1;
    };
    let count = stream.pending_frames();
    unsafe { write_frames(output, capacity, count, |emit| stream.flush(emit)) }
}

unsafe fn write_frames(
    output: *mut Frame,
    capacity: usize,
    count: usize,
    run: impl FnOnce(&mut dyn FnMut(Frame)),
) -> isize {
    if (output.is_null() && capacity != 0) || capacity > isize::MAX as usize / size_of::<Frame>() {
        return -1;
    }
    if !output.is_null() && count > capacity {
        return -2;
    }
    let mut written = 0;
    run(&mut |frame| {
        if written < capacity {
            // A positive capacity requires a writable, non-null output buffer.
            unsafe { output.add(written).write(frame) };
        }
        written += 1;
    });
    written as isize
}

/// Copies the most recent frame, initially the neutral pose at tick zero.
/// Returns false for NULL arguments.
///
/// # Safety
/// Non-null handles must be live. Output must be aligned, disjoint and writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_read(stream: *const Stream, output: *mut Frame) -> bool {
    let Some(stream) = (unsafe { stream.as_ref() }) else {
        return false;
    };
    if output.is_null() {
        return false;
    }
    unsafe { output.write(stream.latest()) };
    true
}

/// Discards pending audio and restarts the stream clock at zero.
///
/// # Safety
/// A non-null stream must be live and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_reset(stream: *mut Stream) {
    if let Some(stream) = unsafe { stream.as_mut() } {
        stream.reset();
    }
}
