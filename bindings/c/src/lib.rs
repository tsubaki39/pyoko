//! C ABI shared by native hosts and the AudioWorklet adapter.

#[cfg(target_arch = "wasm32")]
/// cbindgen:ignore
mod wasm;
#[cfg(target_arch = "wasm32")]
pub use wasm::*;

use pyoko::{
    DialogueEvent, Dsp, Emotion, Engine, Frame, Frontend, Micro, Persona,
    profile::{Profile, TrackMask},
};

pub use pyoko::rig::PARAMETER_COUNT as PYOKO_PARAMETER_COUNT;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PyokoFrame {
    pub tick: u64,
    pub values: [f32; PYOKO_PARAMETER_COUNT],
    pub mouth: u32,
    pub eyes_closed: u32,
    pub dialogue: u32,
}

impl From<Frame> for PyokoFrame {
    fn from(frame: Frame) -> Self {
        Self {
            tick: frame.tick,
            values: frame.values,
            mouth: frame.sprite.mouth as u32,
            eyes_closed: u32::from(frame.sprite.eyes_closed),
            dialogue: frame.sprite.dialogue as u32,
        }
    }
}

/// cbindgen:ignore
#[repr(C)]
#[derive(Default)]
pub struct PyokoFrames {
    pub previous: PyokoFrame,
    pub current: PyokoFrame,
}

pub struct Pyoko {
    engine: Engine<Box<dyn Frontend + Send + Sync>>,
    #[cfg(target_arch = "wasm32")]
    pcm: [f32; WORKLET_CAPACITY],
    #[cfg(target_arch = "wasm32")]
    frames: PyokoFrames,
}

#[unsafe(no_mangle)]
pub extern "C" fn pyoko_create(sample_rate: u32, frontend: u32, persona: u32) -> *mut Pyoko {
    let persona = match persona {
        0 => Persona::Balanced,
        1 => Persona::Lively,
        2 => Persona::Reserved,
        _ => return std::ptr::null_mut(),
    };
    let frontend: Box<dyn Frontend + Send + Sync> = match frontend {
        0 => Box::new(Micro::default()),
        1 => Box::new(Dsp),
        _ => return std::ptr::null_mut(),
    };
    Engine::with_frontend(sample_rate, frontend, persona).map_or(std::ptr::null_mut(), |engine| {
        Box::into_raw(Box::new(Pyoko {
            engine,
            #[cfg(target_arch = "wasm32")]
            pcm: [0.0; WORKLET_CAPACITY],
            #[cfg(target_arch = "wasm32")]
            frames: PyokoFrames::default(),
        }))
    })
}

/// # Safety
/// A non-null handle must have been created by pyoko_create and be exclusively owned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_destroy(handle: *mut Pyoko) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) });
    }
}

pub type PyokoEmit =
    Option<unsafe extern "C" fn(user: *mut std::ffi::c_void, frame: *const PyokoFrame)>;

/// # Safety
/// Each handle requires exclusive access. A callback may copy the frame during
/// the call and must never re-enter the handle. The sample array must be aligned,
/// readable for len floats and disjoint from the handle. It may be null if len is zero.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_push(
    handle: *mut Pyoko,
    data: *const f32,
    len: usize,
    emit: PyokoEmit,
    user: *mut std::ffi::c_void,
) -> i32 {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    if len == 0 {
        return 0;
    }
    if data.is_null() || len > isize::MAX as usize / size_of::<f32>() {
        return -1;
    }
    let pcm = unsafe { std::slice::from_raw_parts(data, len) };
    handle.engine.push(pcm, |frame| {
        if let Some(emit) = emit {
            unsafe { emit(user, &frame.into()) };
        }
    });
    0
}

/// # Safety
/// A non-null handle must be valid and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_event(handle: *mut Pyoko, event: u32) -> i32 {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    let event = match event {
        0 => DialogueEvent::Automatic,
        1 => DialogueEvent::Listen,
        2 => DialogueEvent::Think,
        3 => DialogueEvent::Speak,
        4 => DialogueEvent::Interrupt,
        5 => DialogueEvent::PartnerStarted,
        6 => DialogueEvent::PartnerStopped,
        _ => return -1,
    };
    handle.engine.performance_mut().event(event);
    0
}

/// # Safety
/// A non-null handle must be valid and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_emotion(
    handle: *mut Pyoko,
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

/// # Safety
/// A non-null handle must be valid and exclusively accessible. Output must be
/// writable and may not alias the handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_sample(
    handle: *const Pyoko,
    seconds: f64,
    output: *mut PyokoFrame,
) -> i32 {
    let Some(handle) = (unsafe { handle.as_ref() }) else {
        return -1;
    };
    if output.is_null() {
        return -1;
    }
    unsafe { output.write(handle.engine.frames().sample(seconds).into()) };
    0
}

pub struct PyokoProfile {
    profile: Profile,
    #[cfg(target_arch = "wasm32")]
    canonical: [f32; PYOKO_PARAMETER_COUNT],
    #[cfg(target_arch = "wasm32")]
    result: Vec<f32>,
}

impl PyokoProfile {
    fn new(profile: Profile) -> *mut Self {
        Box::into_raw(Box::new(Self {
            #[cfg(target_arch = "wasm32")]
            result: vec![0.0; profile.mappings().len()],
            #[cfg(target_arch = "wasm32")]
            canonical: [0.0; PYOKO_PARAMETER_COUNT],
            profile,
        }))
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn pyoko_profile_create(kind: u32) -> *mut PyokoProfile {
    match kind {
        0 => PyokoProfile::new(Profile::live2d()),
        1 => PyokoProfile::new(Profile::vrm()),
        _ => std::ptr::null_mut(),
    }
}

/// # Safety
/// For nonzero len, json must point to len readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_profile_from_json(json: *const u8, len: usize) -> *mut PyokoProfile {
    if json.is_null() || len == 0 || len > isize::MAX as usize {
        return std::ptr::null_mut();
    }
    let bytes = unsafe { std::slice::from_raw_parts(json, len) };
    Profile::from_json(bytes).map_or(std::ptr::null_mut(), PyokoProfile::new)
}

/// # Safety
/// A non-null handle must be live and owned by the caller.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_profile_destroy(handle: *mut PyokoProfile) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) });
    }
}

/// # Safety
/// A non-null handle must point to a live profile.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_profile_count(handle: *const PyokoProfile) -> usize {
    unsafe { handle.as_ref() }.map_or(0, |h| h.profile.mappings().len())
}

/// # Safety
/// A non-null handle must point to a live profile and len must be writable and disjoint.
/// The returned UTF-8 ID has len bytes and is valid for the lifetime of the profile.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_profile_id(
    handle: *const PyokoProfile,
    index: usize,
    len: *mut usize,
) -> *const u8 {
    let Some(len) = (unsafe { len.as_mut() }) else {
        return std::ptr::null();
    };
    let mapping = unsafe { handle.as_ref() }.and_then(|h| h.profile.mappings().get(index));
    if let Some(mapping) = mapping {
        *len = mapping.id.len();
        mapping.id.as_ptr()
    } else {
        *len = 0;
        std::ptr::null()
    }
}

/// # Safety
/// All non-null arguments must be valid and non-aliasing. Output must have
/// pyoko_profile_count writable float slots, with masked slots left alone.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_profile_apply(
    handle: *const PyokoProfile,
    frame: *const PyokoFrame,
    bits: u8,
    output: *mut f32,
    len: usize,
) -> i32 {
    let (Some(handle), Some(frame)) = (unsafe { (handle.as_ref(), frame.as_ref()) }) else {
        return -1;
    };
    let count = handle.profile.mappings().len();
    if len < count || (count != 0 && output.is_null()) {
        return -1;
    }
    if count != 0 {
        let output = unsafe { std::slice::from_raw_parts_mut(output, count) };
        handle.profile.apply(
            Frame {
                values: frame.values,
                ..Frame::default()
            },
            TrackMask::from_bits_truncate(bits),
            output,
        );
    }
    0
}
