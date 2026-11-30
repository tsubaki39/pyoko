//! Native C ABI for the pyoko engine and character retargeting profiles.

use pyoko::{
    ControlError, DialogueEvent, Dsp, Emotion, Engine, Frame, Frontend, Micro, PartialTick,
    PcmAnalyzer, Persona, SampleRateError,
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

pub struct Pyoko {
    engine: Engine<Box<dyn Frontend + Send + Sync>>,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PyokoStatus {
    Ok = 0,
    InvalidSampleRate = 1,
    InvalidFrontend = 2,
    InvalidPersona = 3,
    MissingWeights = 4,
    InvalidWeights = 5,
    InvalidArgument = 6,
    StreamFinished = 7,
    ControlLate = 8,
    ControlQueueFull = 9,
}

#[unsafe(no_mangle)]
/// Returns the native ABI version used by this library.
pub extern "C" fn pyoko_abi_version() -> u32 {
    2
}

unsafe fn report_creation(
    result: Result<*mut Pyoko, PyokoStatus>,
    status: *mut PyokoStatus,
) -> *mut Pyoko {
    if !status.is_null() {
        unsafe { status.write(result.as_ref().err().copied().unwrap_or(PyokoStatus::Ok)) };
    }
    result.unwrap_or(std::ptr::null_mut())
}

fn create_with(
    sample_rate: u32,
    frontend: Box<dyn Frontend + Send + Sync>,
    persona: Persona,
) -> Result<*mut Pyoko, PyokoStatus> {
    let engine = Engine::with_frontend(sample_rate, frontend, persona)
        .map_err(|_| PyokoStatus::InvalidSampleRate)?;
    Ok(Box::into_raw(Box::new(Pyoko { engine })))
}

/// Writes a status on success or failure when `status` is non-null.
/// # Safety
/// A non-null status pointer must be aligned and writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_create(
    sample_rate: u32,
    frontend: u32,
    persona: u32,
    status: *mut PyokoStatus,
) -> *mut Pyoko {
    unsafe { report_creation(create(sample_rate, frontend, persona), status) }
}

fn create(sample_rate: u32, frontend: u32, persona: u32) -> Result<*mut Pyoko, PyokoStatus> {
    SampleRateError::check(sample_rate).map_err(|_| PyokoStatus::InvalidSampleRate)?;
    let persona = Persona::try_from(persona).map_err(|_| PyokoStatus::InvalidPersona)?;
    let frontend: Box<dyn Frontend + Send + Sync> = match frontend {
        0 => {
            #[cfg(feature = "bundled-weights")]
            {
                Box::new(Micro::default())
            }
            #[cfg(not(feature = "bundled-weights"))]
            {
                return Err(PyokoStatus::MissingWeights);
            }
        }
        1 => Box::new(Dsp),
        _ => return Err(PyokoStatus::InvalidFrontend),
    };
    create_with(sample_rate, frontend, persona)
}

/// Writes a status on success or failure when `status` is non-null.
/// # Safety
/// For nonzero len, weights must point to len readable bytes of a PYKO model.
/// A non-null status pointer must be aligned, writable, and disjoint from the weights.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_create_with_weights(
    sample_rate: u32,
    weights: *const u8,
    len: usize,
    persona: u32,
    status: *mut PyokoStatus,
) -> *mut Pyoko {
    let result = if weights.is_null() || len == 0 || len > isize::MAX as usize {
        Err(PyokoStatus::InvalidWeights)
    } else {
        let bytes = unsafe { std::slice::from_raw_parts(weights, len) };
        create_from_weights(sample_rate, bytes, persona)
    };
    unsafe { report_creation(result, status) }
}

fn create_from_weights(
    sample_rate: u32,
    bytes: &[u8],
    persona: u32,
) -> Result<*mut Pyoko, PyokoStatus> {
    SampleRateError::check(sample_rate).map_err(|_| PyokoStatus::InvalidSampleRate)?;
    let persona = Persona::try_from(persona).map_err(|_| PyokoStatus::InvalidPersona)?;
    let micro = Micro::from_bytes(bytes).map_err(|_| PyokoStatus::InvalidWeights)?;
    create_with(sample_rate, Box::new(micro), persona)
}

/// # Safety
/// A non-null handle must have been created by a Pyoko engine constructor and be exclusively owned.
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
) -> PyokoStatus {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return PyokoStatus::InvalidArgument;
    };
    if (len != 0 && data.is_null()) || len > isize::MAX as usize / size_of::<f32>() {
        return PyokoStatus::InvalidArgument;
    }
    let pcm = if len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(data, len) }
    };
    let result = handle.engine.push(pcm, |frame| {
        if let Some(emit) = emit {
            unsafe { emit(user, &frame.into()) };
        }
    });
    result.map_or(PyokoStatus::StreamFinished, |()| PyokoStatus::Ok)
}

/// Drains lookahead for complete ticks and leaves the stream open.
/// # Safety
/// The handle must be valid and exclusively accessible. Callback safety follows `pyoko_push`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_flush(
    handle: *mut Pyoko,
    emit: PyokoEmit,
    user: *mut std::ffi::c_void,
) -> PyokoStatus {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return PyokoStatus::InvalidArgument;
    };
    handle.engine.flush(|frame| {
        if let Some(emit) = emit {
            unsafe { emit(user, &frame.into()) };
        }
    });
    PyokoStatus::Ok
}

/// Ends the stream. If `pad_partial_tick` is true, pads an incomplete tick with silence.
/// Repeated calls emit nothing. Create a new handle to start another stream.
/// # Safety
/// The handle and callback must follow the safety rules of pyoko_flush.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_finish(
    handle: *mut Pyoko,
    pad_partial_tick: bool,
    emit: PyokoEmit,
    user: *mut std::ffi::c_void,
) -> PyokoStatus {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return PyokoStatus::InvalidArgument;
    };
    let partial = if pad_partial_tick {
        PartialTick::Pad
    } else {
        PartialTick::Discard
    };
    handle.engine.finish(partial, |frame| {
        if let Some(emit) = emit {
            unsafe { emit(user, &frame.into()) };
        }
    });
    PyokoStatus::Ok
}

fn control_status(result: Result<(), ControlError>) -> PyokoStatus {
    match result {
        Ok(()) => PyokoStatus::Ok,
        Err(ControlError::Finished(_)) => PyokoStatus::StreamFinished,
        Err(ControlError::Late) => PyokoStatus::ControlLate,
        Err(ControlError::Full) => PyokoStatus::ControlQueueFull,
    }
}

/// Schedules an event for the first tick after the accepted PCM.
/// # Safety
/// A non-null handle must be valid and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_event(handle: *mut Pyoko, event: u32) -> PyokoStatus {
    unsafe { pyoko_event_at(handle, 0, event) }
}

/// Schedules an event at a 100 Hz audio tick. Zero selects the next input tick.
/// # Safety
/// A non-null handle must be valid and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_event_at(handle: *mut Pyoko, tick: u64, event: u32) -> PyokoStatus {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return PyokoStatus::InvalidArgument;
    };
    let Ok(event) = DialogueEvent::try_from(event) else {
        return PyokoStatus::InvalidArgument;
    };
    control_status(if tick == 0 {
        handle.engine.event(event)
    } else {
        handle.engine.event_at(tick, event)
    })
}

/// Schedules emotion for the first tick after the accepted PCM.
/// # Safety
/// A non-null handle must be valid and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_emotion(
    handle: *mut Pyoko,
    warmth: f32,
    tension: f32,
    surprise: f32,
) -> PyokoStatus {
    unsafe { pyoko_emotion_at(handle, 0, warmth, tension, surprise) }
}

/// Schedules emotion at a 100 Hz audio tick. Zero selects the next input tick.
/// # Safety
/// A non-null handle must be valid and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_emotion_at(
    handle: *mut Pyoko,
    tick: u64,
    warmth: f32,
    tension: f32,
    surprise: f32,
) -> PyokoStatus {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return PyokoStatus::InvalidArgument;
    };
    let emotion = Emotion {
        warmth,
        tension,
        surprise,
    };
    control_status(if tick == 0 {
        handle.engine.set_emotion(emotion)
    } else {
        handle.engine.set_emotion_at(tick, emotion)
    })
}

/// Samples the latest pair at a finite, analysis-relative time in seconds.
/// The output tick identifies the discrete state. Continuous values are interpolated.
/// # Safety
/// A non-null handle must be valid and exclusively accessible. Output must be
/// writable and may not alias the handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_sample(
    handle: *const Pyoko,
    seconds: f64,
    output: *mut PyokoFrame,
) -> PyokoStatus {
    let Some(handle) = (unsafe { handle.as_ref() }) else {
        return PyokoStatus::InvalidArgument;
    };
    if output.is_null() || !seconds.is_finite() {
        return PyokoStatus::InvalidArgument;
    }
    unsafe { output.write(handle.engine.frames().sample(seconds).into()) };
    PyokoStatus::Ok
}

pub struct PyokoProfile {
    profile: Profile,
}

impl PyokoProfile {
    fn new(profile: Profile) -> *mut Self {
        Box::into_raw(Box::new(Self { profile }))
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn pyoko_profile_create(kind: u32) -> *mut PyokoProfile {
    match kind {
        0 => PyokoProfile::new(Profile::live2d()),
        1 => PyokoProfile::new(Profile::vrm0()),
        2 => PyokoProfile::new(Profile::vrm1()),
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
) -> PyokoStatus {
    let (Some(handle), Some(frame)) = (unsafe { (handle.as_ref(), frame.as_ref()) }) else {
        return PyokoStatus::InvalidArgument;
    };
    let count = handle.profile.mappings().len();
    if len < count || (count != 0 && output.is_null()) {
        return PyokoStatus::InvalidArgument;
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
    PyokoStatus::Ok
}

/// Returns the number of rows written, or -1 for invalid input or insufficient output space.
/// # Safety
/// `pcm` must point to `pcm_len` readable floats (or be null when `pcm_len == 0`).
/// `out_features` must point to `max_rows * PYOKO_FEATURE_COUNT` writable floats without aliasing.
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
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_dsp_vowels(
    features: *const f32,
    rows: usize,
    out_classes: *mut u8,
) -> PyokoStatus {
    if rows == 0 {
        return PyokoStatus::Ok;
    }
    if rows > isize::MAX as usize / (FEATURE_COUNT * size_of::<f32>())
        || features.is_null()
        || out_classes.is_null()
    {
        return PyokoStatus::InvalidArgument;
    }
    let raw = unsafe { std::slice::from_raw_parts(features, rows * FEATURE_COUNT) };
    let out = unsafe { std::slice::from_raw_parts_mut(out_classes, rows) };
    let (in_rows, _) = raw.as_chunks::<FEATURE_COUNT>();
    for (src, dst) in in_rows.iter().zip(out.iter_mut()) {
        *dst = Dsp::vowel_class(src);
    }
    PyokoStatus::Ok
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creation_reports_why_it_failed() {
        assert_eq!(pyoko_abi_version(), 2);
        let mut status = std::mem::MaybeUninit::<PyokoStatus>::uninit();
        unsafe {
            for (rate, frontend, persona, expected) in [
                (4_000, 1, 0, PyokoStatus::InvalidSampleRate),
                (16_000, 9, 0, PyokoStatus::InvalidFrontend),
                (16_000, 1, 9, PyokoStatus::InvalidPersona),
            ] {
                assert!(pyoko_create(rate, frontend, persona, status.as_mut_ptr()).is_null());
                assert_eq!(status.assume_init(), expected);
            }
            #[cfg(not(feature = "bundled-weights"))]
            {
                assert!(pyoko_create(16_000, 0, 0, status.as_mut_ptr()).is_null());
                assert_eq!(status.assume_init(), PyokoStatus::MissingWeights);
            }
            assert!(
                pyoko_create_with_weights(16_000, b"PYKO".as_ptr(), 4, 0, status.as_mut_ptr())
                    .is_null()
            );
            assert_eq!(status.assume_init(), PyokoStatus::InvalidWeights);

            let handle = pyoko_create(16_000, 1, 0, status.as_mut_ptr());
            assert!(!handle.is_null());
            assert_eq!(status.assume_init(), PyokoStatus::Ok);
            let pcm = [0.0; 80];
            assert_eq!(
                pyoko_push(handle, pcm.as_ptr(), pcm.len(), None, std::ptr::null_mut()),
                PyokoStatus::Ok
            );
            assert_eq!(pyoko_event_at(handle, 1, 2), PyokoStatus::Ok);
            assert_eq!(
                pyoko_finish(handle, true, None, std::ptr::null_mut()),
                PyokoStatus::Ok
            );
            let mut frame = PyokoFrame::default();
            assert_eq!(pyoko_sample(handle, 0.01, &raw mut frame), PyokoStatus::Ok);
            assert_eq!((frame.tick, frame.dialogue), (1, 1));
            assert_eq!(
                pyoko_push(handle, pcm.as_ptr(), pcm.len(), None, std::ptr::null_mut()),
                PyokoStatus::StreamFinished
            );
            pyoko_destroy(handle);
        }
    }

    #[test]
    fn engine_c_abi_lifecycle_and_guards() {
        for payload in [b"".as_slice(), b"PYK4", b"PYK5", b"PYK6", b"PYKO"] {
            assert!(
                unsafe {
                    pyoko_create_with_weights(
                        16_000,
                        payload.as_ptr(),
                        payload.len(),
                        0,
                        std::ptr::null_mut(),
                    )
                }
                .is_null()
            );
        }
        assert!(
            unsafe {
                pyoko_create_with_weights(16_000, std::ptr::null(), 0, 0, std::ptr::null_mut())
            }
            .is_null()
        );
        assert_eq!(
            unsafe { pyoko_flush(std::ptr::null_mut(), None, std::ptr::null_mut()) },
            PyokoStatus::InvalidArgument
        );

        let handle = unsafe { pyoko_create(16_000, 1, 0, std::ptr::null_mut()) };
        assert!(!handle.is_null());
        unsafe {
            assert_eq!(
                pyoko_event(std::ptr::null_mut(), 0),
                PyokoStatus::InvalidArgument
            );
            assert_eq!(pyoko_event(handle, 99), PyokoStatus::InvalidArgument);
            assert_eq!(pyoko_event(handle, 2), PyokoStatus::Ok);
            assert_eq!(pyoko_emotion(handle, 0.5, 0.2, 0.1), PyokoStatus::Ok);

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
                PyokoStatus::Ok
            );
            assert_eq!(
                pyoko_flush(handle, Some(on_frame), (&raw mut ticks).cast()),
                PyokoStatus::Ok
            );
            assert_eq!(ticks, 2);

            let mut sampled = PyokoFrame::default();
            assert_eq!(
                pyoko_sample(handle, 0.015, &raw mut sampled),
                PyokoStatus::Ok
            );
            assert_eq!(sampled.tick, 1);
            assert_eq!(
                pyoko_sample(handle, 0.015, std::ptr::null_mut()),
                PyokoStatus::InvalidArgument
            );
            assert_eq!(
                pyoko_sample(handle, f64::NAN, &raw mut sampled),
                PyokoStatus::InvalidArgument
            );
            assert_eq!(pyoko_event_at(handle, 2, 0), PyokoStatus::ControlLate);
            for _ in 0..64 {
                assert_eq!(pyoko_emotion_at(handle, 3, 0.5, 0.2, 0.1), PyokoStatus::Ok);
            }
            assert_eq!(pyoko_event(handle, 0), PyokoStatus::ControlQueueFull);
            assert_eq!(
                pyoko_finish(handle, false, None, std::ptr::null_mut()),
                PyokoStatus::Ok
            );
            assert_eq!(pyoko_event(handle, 0), PyokoStatus::StreamFinished);
            pyoko_destroy(handle);
        }
    }

    #[test]
    fn custom_weights_and_profile_c_abi_work() {
        let bytes = include_bytes!("../../../assets/acoustic.pyk");
        let handle = unsafe {
            pyoko_create_with_weights(16_000, bytes.as_ptr(), bytes.len(), 1, std::ptr::null_mut())
        };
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
                PyokoStatus::Ok
            );
            assert_eq!(ticks, 1);
            assert_eq!(
                pyoko_flush(handle, Some(on_frame), (&raw mut ticks).cast()),
                PyokoStatus::Ok
            );
            assert_eq!(ticks, 4);
            pyoko_destroy(handle);
        }

        let profile = pyoko_profile_create(2);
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
                PyokoStatus::Ok
            );
            assert!((out[0] - 0.8).abs() < 1e-6);
            assert_eq!(
                pyoko_profile_apply(custom, &raw const frame, 1, out.as_mut_ptr(), 0),
                PyokoStatus::InvalidArgument
            );
            pyoko_profile_destroy(custom);
            pyoko_profile_destroy(profile);
        }
    }

    #[test]
    fn vrm0_profile_c_abi_exposes_legacy_ids() {
        let profile = pyoko_profile_create(1);
        assert!(!profile.is_null());
        let ids = [
            "a",
            "i",
            "u",
            "e",
            "o",
            "blink",
            "joy",
            "head.pitch",
            "head.yaw",
        ];
        unsafe {
            assert_eq!(pyoko_profile_count(profile), ids.len());
            for (index, expected) in ids.into_iter().enumerate() {
                let mut len = 0;
                let id = pyoko_profile_id(profile, index, &raw mut len);
                assert!(!id.is_null());
                assert_eq!(std::slice::from_raw_parts(id, len), expected.as_bytes());
            }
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
            PyokoStatus::Ok
        );
        assert!(classes.iter().all(|&c| c < 5));
    }
}
