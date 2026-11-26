use super::*;

pub(crate) const WORKLET_CAPACITY: usize = 4096;

/// # Safety
/// The worklet owns a valid, exclusive handle for the lifetime of the staging buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_worklet_pcm(handle: &mut Pyoko) -> *mut f32 {
    handle.pcm.as_mut_ptr()
}

/// # Safety
/// The worklet owns a valid, exclusive handle for the lifetime of the frame view.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_worklet_frames(handle: &Pyoko) -> *const PyokoFrames {
    &raw const handle.frames
}

/// # Safety
/// The worklet owns a valid, exclusive handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_worklet_push(handle: &mut Pyoko, len: usize) -> i32 {
    let Some(pcm) = handle.pcm.get(..len) else {
        return -1;
    };
    handle.engine.push(pcm, |_| {});
    let frames = handle.engine.frames();
    handle.frames.previous = frames.previous.into();
    handle.frames.current = frames.current.into();
    0
}

/// # Safety
/// The worklet owns a valid, exclusive handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_worklet_flush(handle: &mut Pyoko) {
    handle.engine.flush(|_| {});
    let frames = handle.engine.frames();
    handle.frames.previous = frames.previous.into();
    handle.frames.current = frames.current.into();
}

/// # Safety
/// Handle must be live and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_profile_wasm_input(handle: &mut PyokoProfile) -> *mut f32 {
    handle.canonical.as_mut_ptr()
}

/// # Safety
/// Handle must be live and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_profile_wasm_output(handle: &PyokoProfile) -> *const f32 {
    handle.result.as_ptr()
}

/// # Safety
/// Handle must be live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_profile_wasm_id(handle: &PyokoProfile, index: usize) -> u64 {
    handle.profile.mappings().get(index).map_or(0, |mapping| {
        ((mapping.id.len() as u64) << 32) | (mapping.id.as_ptr() as u64)
    })
}

/// # Safety
/// Handle must be live and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_profile_wasm_apply(handle: &mut PyokoProfile, bits: u8) {
    let frame = Frame {
        values: handle.canonical,
        ..Frame::default()
    };
    handle.profile.apply(
        frame,
        TrackMask::from_bits_truncate(bits),
        &mut handle.result,
    );
}

const _: () = {
    assert!(size_of::<PyokoFrame>() == 80);
    assert!(std::mem::offset_of!(PyokoFrame, values) == 8);
    assert!(std::mem::offset_of!(PyokoFrame, mouth) == 68);
    assert!(std::mem::offset_of!(PyokoFrame, eyes_closed) == 72);
    assert!(std::mem::offset_of!(PyokoFrame, dialogue) == 76);
};

#[unsafe(no_mangle)]
pub extern "C" fn pyoko_wasm_json_create(len: usize) -> *mut Vec<u8> {
    Box::into_raw(Box::new(vec![0; len]))
}

/// # Safety
/// The JSON staging handle must be live and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_wasm_json_buffer(json: &mut Vec<u8>) -> *mut u8 {
    json.as_mut_ptr()
}

/// # Safety
/// The JSON staging handle must be live and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_profile_from_wasm_json(json: &Vec<u8>) -> *mut PyokoProfile {
    Profile::from_json(json).map_or(std::ptr::null_mut(), PyokoProfile::new)
}

/// # Safety
/// The JSON staging handle must be live and owned by the caller.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_wasm_json_destroy(json: *mut Vec<u8>) {
    drop(unsafe { Box::from_raw(json) });
}
