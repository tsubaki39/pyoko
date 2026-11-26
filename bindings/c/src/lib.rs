//! C ABI shared by native hosts and the AudioWorklet adapter.

#[cfg(target_arch = "wasm32")]
/// cbindgen:ignore
mod wasm;
#[cfg(target_arch = "wasm32")]
pub use wasm::*;

use pyoko::{
    DialogueEvent, Dsp, Emotion, Engine, Frame, Frontend, Micro, Persona,
    frontend::FEATURE_COUNT,
    profile::{Profile, TrackMask},
};

pub use pyoko::rig::PARAMETER_COUNT as PYOKO_PARAMETER_COUNT;
pub const PYOKO_FEATURE_COUNT: usize = 70;

const _: () = {
    assert!(PYOKO_FEATURE_COUNT == FEATURE_COUNT);
};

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

fn create_with(
    sample_rate: u32,
    frontend: Box<dyn Frontend + Send + Sync>,
    persona: u32,
) -> *mut Pyoko {
    let persona = match persona {
        0 => Persona::Balanced,
        1 => Persona::Lively,
        2 => Persona::Reserved,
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

#[unsafe(no_mangle)]
pub extern "C" fn pyoko_create(sample_rate: u32, frontend: u32, persona: u32) -> *mut Pyoko {
    let frontend: Box<dyn Frontend + Send + Sync> = match frontend {
        0 => Box::new(Micro::default()),
        1 => Box::new(Dsp),
        _ => return std::ptr::null_mut(),
    };
    create_with(sample_rate, frontend, persona)
}

/// # Safety
/// For nonzero len, weights must point to len readable bytes of a PYK6 model.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_create_with_weights(
    sample_rate: u32,
    weights: *const u8,
    len: usize,
    persona: u32,
) -> *mut Pyoko {
    if weights.is_null() || len == 0 || len > isize::MAX as usize {
        return std::ptr::null_mut();
    }
    let bytes = unsafe { std::slice::from_raw_parts(weights, len) };
    let Ok(micro) = Micro::from_bytes(bytes) else {
        return std::ptr::null_mut();
    };
    create_with(sample_rate, Box::new(micro), persona)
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
/// The handle must be valid and exclusively accessible. Callback safety follows `pyoko_push`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_flush(
    handle: *mut Pyoko,
    emit: PyokoEmit,
    user: *mut std::ffi::c_void,
) -> i32 {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    handle.engine.flush(|frame| {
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

#[cfg(not(target_arch = "wasm32"))]
use pyoko::PcmAnalyzer;

/// # Safety
/// `pcm` must point to `pcm_len` readable floats (or be null when `pcm_len == 0`).
/// `out_features` must point to `max_rows * PYOKO_FEATURE_COUNT` writable floats without aliasing.
#[cfg(not(target_arch = "wasm32"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_extract_features(
    sample_rate: u32,
    pcm: *const f32,
    pcm_len: usize,
    out_features: *mut f32,
    max_rows: usize,
) -> isize {
    if pcm_len == 0 {
        return if PcmAnalyzer::new(sample_rate).is_ok() {
            0
        } else {
            -1
        };
    }
    if pcm.is_null()
        || pcm_len > isize::MAX as usize / size_of::<f32>()
        || max_rows > isize::MAX as usize / (FEATURE_COUNT * size_of::<f32>())
        || (max_rows != 0 && out_features.is_null())
    {
        return -1;
    }
    let Ok(mut analyzer) = PcmAnalyzer::new(sample_rate) else {
        return -1;
    };
    let pcm = unsafe { std::slice::from_raw_parts(pcm, pcm_len) };
    let out = if max_rows == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(out_features, max_rows * FEATURE_COUNT) }
    };
    let (rows_buf, _) = out.as_chunks_mut::<FEATURE_COUNT>();
    let mut written = 0_usize;
    let mut overflow = false;
    analyzer.push(pcm, |row| {
        if let Some(dst) = rows_buf.get_mut(written) {
            *dst = *row;
            written += 1;
        } else {
            overflow = true;
        }
    });
    if overflow { -1 } else { written as isize }
}

/// # Safety
/// `features` must point to `rows * PYOKO_FEATURE_COUNT` readable floats and `out_classes`
/// to `rows` writable bytes without aliasing.
#[cfg(not(target_arch = "wasm32"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_dsp_vowels(
    features: *const f32,
    rows: usize,
    out_classes: *mut u8,
) -> i32 {
    if rows == 0 {
        return 0;
    }
    if rows > isize::MAX as usize / (FEATURE_COUNT * size_of::<f32>())
        || features.is_null()
        || out_classes.is_null()
    {
        return -1;
    }
    let raw = unsafe { std::slice::from_raw_parts(features, rows * FEATURE_COUNT) };
    let out = unsafe { std::slice::from_raw_parts_mut(out_classes, rows) };
    let (in_rows, _) = raw.as_chunks::<FEATURE_COUNT>();
    for (src, dst) in in_rows.iter().zip(out.iter_mut()) {
        *dst = Dsp::vowel_class(src);
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_c_abi_lifecycle_and_guards() {
        assert!(pyoko_create(16_000, 9, 0).is_null());
        assert!(pyoko_create(16_000, 0, 9).is_null());
        assert!(pyoko_create(4_000, 1, 0).is_null());
        assert!(unsafe { pyoko_create_with_weights(16_000, std::ptr::null(), 0, 0) }.is_null());
        assert!(unsafe { pyoko_create_with_weights(16_000, b"PYK4".as_ptr(), 4, 0) }.is_null());
        assert!(unsafe { pyoko_create_with_weights(16_000, b"PYK5".as_ptr(), 4, 0) }.is_null());
        assert!(unsafe { pyoko_create_with_weights(16_000, b"PYK6".as_ptr(), 4, 0) }.is_null());
        assert_eq!(
            unsafe { pyoko_flush(std::ptr::null_mut(), None, std::ptr::null_mut()) },
            -1
        );

        let handle = pyoko_create(16_000, 1, 0);
        assert!(!handle.is_null());
        unsafe {
            assert_eq!(pyoko_event(std::ptr::null_mut(), 0), -1);
            assert_eq!(pyoko_event(handle, 99), -1);
            assert_eq!(pyoko_event(handle, 2), 0);
            assert_eq!(pyoko_emotion(handle, 0.5, 0.2, 0.1), 0);

            let pcm = [0.1_f32; 320];
            let mut ticks = 0_usize;
            unsafe extern "C" fn on_frame(user: *mut std::ffi::c_void, frame: *const PyokoFrame) {
                let count = unsafe { &mut *(user as *mut usize) };
                let frame = unsafe { &*frame };
                assert!(frame.tick > 0);
                *count += 1;
            }
            assert_eq!(
                pyoko_push(
                    handle,
                    pcm.as_ptr(),
                    pcm.len(),
                    Some(on_frame),
                    (&raw mut ticks).cast()
                ),
                0
            );
            assert_eq!(
                pyoko_flush(handle, Some(on_frame), (&raw mut ticks).cast()),
                0
            );
            assert_eq!(ticks, 2);

            let mut sampled = PyokoFrame::default();
            assert_eq!(pyoko_sample(handle, 0.015, &raw mut sampled), 0);
            assert!(sampled.tick >= 1);
            assert_eq!(pyoko_sample(handle, 0.015, std::ptr::null_mut()), -1);
            pyoko_destroy(handle);
        }
    }

    #[test]
    fn custom_weights_and_profile_c_abi_work() {
        let bytes = include_bytes!("../../../assets/acoustic.pyk");
        let handle = unsafe { pyoko_create_with_weights(16_000, bytes.as_ptr(), bytes.len(), 1) };
        assert!(!handle.is_null());
        unsafe {
            let pcm = [0.15_f32; 640];
            let mut ticks = 0_usize;
            unsafe extern "C" fn on_frame(user: *mut std::ffi::c_void, _: *const PyokoFrame) {
                unsafe { *(user as *mut usize) += 1 };
            }
            assert_eq!(
                pyoko_push(
                    handle,
                    pcm.as_ptr(),
                    pcm.len(),
                    Some(on_frame),
                    (&raw mut ticks).cast()
                ),
                0
            );
            assert_eq!(ticks, 1);
            assert_eq!(
                pyoko_flush(handle, Some(on_frame), (&raw mut ticks).cast()),
                0
            );
            assert_eq!(ticks, 4);
            pyoko_destroy(handle);
        }

        let profile = pyoko_profile_create(1);
        assert!(!profile.is_null());
        let json = r#"{"mappings":[{"id":"口","track":"mouth","terms":[{"source":"jaw_open","scale":2.0}],"offset":0.0,"min":0.0,"max":1.0}]}"#.as_bytes();
        let custom = unsafe { pyoko_profile_from_json(json.as_ptr(), json.len()) };
        assert!(!custom.is_null());
        unsafe {
            assert_eq!(pyoko_profile_count(custom), 1);
            let mut id_len = 0;
            let id_ptr = pyoko_profile_id(custom, 0, &raw mut id_len);
            let id = std::str::from_utf8(std::slice::from_raw_parts(id_ptr, id_len)).unwrap();
            assert_eq!(id, "口");
            let mut frame = PyokoFrame::default();
            frame.values[PYOKO_PARAMETER_COUNT - 15] = 0.4;
            let mut out = [-1.0_f32; 1];
            assert_eq!(
                pyoko_profile_apply(custom, &raw const frame, 1, out.as_mut_ptr(), 1),
                0
            );
            assert!((out[0] - 0.8).abs() < 1e-6);
            assert_eq!(
                pyoko_profile_apply(custom, &raw const frame, 1, out.as_mut_ptr(), 0),
                -1
            );
            pyoko_profile_destroy(custom);
            pyoko_profile_destroy(profile);
        }
    }

    #[test]
    fn batch_feature_cmvn_and_dsp_c_abi_match_engine() {
        let pcm: Vec<f32> = (0..1_600).map(|i| 0.25 * (i as f32 * 0.25).sin()).collect();
        let mut features = vec![0.0_f32; 10 * PYOKO_FEATURE_COUNT];
        let rows = unsafe {
            pyoko_extract_features(16_000, pcm.as_ptr(), pcm.len(), features.as_mut_ptr(), 10)
        };
        assert_eq!(rows, 10);
        assert!(features.iter().all(|v| v.is_finite()));
        assert!(features[..32].iter().all(|&v| v.abs() <= 4.0));
        assert_eq!(
            unsafe {
                pyoko_extract_features(16_000, pcm.as_ptr(), pcm.len(), features.as_mut_ptr(), 2)
            },
            -1
        );
        assert_eq!(
            unsafe { pyoko_extract_features(4_000, std::ptr::null(), 0, std::ptr::null_mut(), 0) },
            -1
        );

        let mut classes = vec![0_u8; 10];
        assert_eq!(
            unsafe { pyoko_dsp_vowels(features.as_ptr(), 10, classes.as_mut_ptr()) },
            0
        );
        assert!(classes.iter().all(|&c| c < 5));
    }
}
