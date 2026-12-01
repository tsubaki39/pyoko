//! Native C ABI for the pyoko engine and character retargeting profiles.

use pyoko::{
    Animator, Character, Cmvn, ControlError, DialogueEvent, Emotion, Frame, LipSync, LipSyncFrame,
    PartialTick, Persona, SampleRateError,
    frontend::{Dsp, FEATURE_COUNT, Frontend, Micro, PcmAnalyzer},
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
    pub level: f32,
}

impl From<Frame> for PyokoFrame {
    fn from(frame: Frame) -> Self {
        Self {
            tick: frame.tick,
            values: frame.values,
            mouth: frame.sprite.mouth as u32,
            eyes_closed: u32::from(frame.sprite.eyes_closed),
            dialogue: frame.sprite.dialogue as u32,
            level: frame.level,
        }
    }
}

type Estimator = Box<dyn Frontend + Send + Sync>;

pub struct PyokoCharacter(Character<Estimator>);
pub struct PyokoLipSync(LipSync<Estimator>);
pub struct PyokoAnimator(Animator);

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
    ControlLate = 7,
    ControlQueueFull = 8,
}

#[unsafe(no_mangle)]
/// Returns the native ABI version used by this library.
pub extern "C" fn pyoko_abi_version() -> u32 {
    4
}

unsafe fn report_creation<T>(result: Result<T, PyokoStatus>, status: *mut PyokoStatus) -> *mut T {
    if !status.is_null() {
        unsafe { status.write(result.as_ref().err().copied().unwrap_or(PyokoStatus::Ok)) };
    }
    result.map_or(std::ptr::null_mut(), |value| Box::into_raw(Box::new(value)))
}

fn create_with(
    sample_rate: u32,
    frontend: Estimator,
    persona: u32,
) -> Result<PyokoCharacter, PyokoStatus> {
    let persona = Persona::try_from(persona).map_err(|_| PyokoStatus::InvalidPersona)?;
    Character::with_frontend(sample_rate, frontend, persona)
        .map(PyokoCharacter)
        .map_err(|_| PyokoStatus::InvalidSampleRate)
}

/// Writes a status on success or failure when `status` is non-null.
/// # Safety
/// A non-null status pointer must be aligned and writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_character_create(
    sample_rate: u32,
    frontend: u32,
    persona: u32,
    status: *mut PyokoStatus,
) -> *mut PyokoCharacter {
    let result = create_frontend(sample_rate, frontend)
        .and_then(|frontend| create_with(sample_rate, frontend, persona));
    unsafe { report_creation(result, status) }
}

fn create_frontend(sample_rate: u32, frontend: u32) -> Result<Estimator, PyokoStatus> {
    SampleRateError::check(sample_rate).map_err(|_| PyokoStatus::InvalidSampleRate)?;
    match frontend {
        0 => {
            #[cfg(feature = "bundled-weights")]
            {
                Ok(Box::new(Micro::default()))
            }
            #[cfg(not(feature = "bundled-weights"))]
            {
                Err(PyokoStatus::MissingWeights)
            }
        }
        1 => Ok(Box::new(Dsp)),
        _ => Err(PyokoStatus::InvalidFrontend),
    }
}

/// Writes a status on success or failure when `status` is non-null.
/// # Safety
/// For nonzero len, weights must point to len readable bytes of a PYKO model.
/// A non-null status pointer must be aligned, writable, and disjoint from the weights.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_character_create_with_weights(
    sample_rate: u32,
    weights: *const u8,
    len: usize,
    persona: u32,
    status: *mut PyokoStatus,
) -> *mut PyokoCharacter {
    let result = unsafe { load_weights(sample_rate, weights, len) }
        .and_then(|frontend| create_with(sample_rate, frontend, persona));
    unsafe { report_creation(result, status) }
}

unsafe fn load_weights(
    sample_rate: u32,
    weights: *const u8,
    len: usize,
) -> Result<Estimator, PyokoStatus> {
    SampleRateError::check(sample_rate).map_err(|_| PyokoStatus::InvalidSampleRate)?;
    if weights.is_null() || len == 0 || len > isize::MAX as usize {
        return Err(PyokoStatus::InvalidWeights);
    }
    let bytes = unsafe { std::slice::from_raw_parts(weights, len) };
    let micro = Micro::from_bytes(bytes).map_err(|_| PyokoStatus::InvalidWeights)?;
    Ok(Box::new(micro))
}

/// # Safety
/// A non-null handle must have been created by a Pyoko engine constructor and be exclusively owned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_character_destroy(handle: *mut PyokoCharacter) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) });
    }
}

/// Returns the lookahead in 10 ms ticks.
/// # Safety
/// A non-null handle must be valid and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_character_lookahead_ticks(handle: *const PyokoCharacter) -> usize {
    unsafe { handle.as_ref() }.map_or(0, |handle| handle.0.lookahead_ticks())
}

pub type PyokoFrameEmit =
    Option<unsafe extern "C" fn(user: *mut std::ffi::c_void, frame: *const PyokoFrame)>;

unsafe fn with_pcm<T>(
    handle: *mut T,
    data: *const f32,
    len: usize,
    drive: impl FnOnce(&mut T, &[f32]),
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
    drive(handle, pcm);
    PyokoStatus::Ok
}

fn partial_tick(value: u32) -> Option<PartialTick> {
    match value {
        0 => Some(PartialTick::Keep),
        1 => Some(PartialTick::Pad),
        2 => Some(PartialTick::Discard),
        _ => None,
    }
}

fn cmvn_mode(preserve: bool) -> Cmvn {
    if preserve {
        Cmvn::Preserve
    } else {
        Cmvn::Clear
    }
}

/// # Safety
/// Each handle requires exclusive access. A callback may copy the frame during
/// the call and must never re-enter the handle. The sample array must be aligned,
/// readable for len floats and disjoint from the handle. It may be null if len is zero.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_character_push(
    handle: *mut PyokoCharacter,
    data: *const f32,
    len: usize,
    emit: PyokoFrameEmit,
    user: *mut std::ffi::c_void,
) -> PyokoStatus {
    unsafe {
        with_pcm(handle, data, len, |handle, pcm| {
            handle.0.push(pcm, |frame| {
                if let Some(emit) = emit {
                    emit(user, &frame.into());
                }
            });
        })
    }
}

/// Drains lookahead and leaves the stream open. A PyokoPartialTick selects how
/// to handle incomplete PCM.
/// # Safety
/// The handle must be valid and exclusively accessible. Callback safety follows `pyoko_character_push`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_character_flush(
    handle: *mut PyokoCharacter,
    partial: u32,
    emit: PyokoFrameEmit,
    user: *mut std::ffi::c_void,
) -> PyokoStatus {
    let (Some(handle), Some(partial)) = (unsafe { handle.as_mut() }, partial_tick(partial)) else {
        return PyokoStatus::InvalidArgument;
    };
    handle.0.flush(partial, |frame| {
        if let Some(emit) = emit {
            unsafe { emit(user, &frame.into()) };
        }
    });
    PyokoStatus::Ok
}

/// Discards pending audio and controls and restarts the clock.
/// # Safety
/// A non-null handle must be valid and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_character_reset(
    handle: *mut PyokoCharacter,
    preserve_cmvn: bool,
) -> PyokoStatus {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return PyokoStatus::InvalidArgument;
    };
    handle.0.reset(cmvn_mode(preserve_cmvn));
    PyokoStatus::Ok
}

fn control_status(result: Result<(), ControlError>) -> PyokoStatus {
    match result {
        Ok(()) => PyokoStatus::Ok,
        Err(ControlError::Late) => PyokoStatus::ControlLate,
        Err(ControlError::Full) => PyokoStatus::ControlQueueFull,
    }
}

/// Schedules an event for the first tick after the accepted PCM.
/// # Safety
/// A non-null handle must be valid and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_character_event(
    handle: *mut PyokoCharacter,
    event: u32,
) -> PyokoStatus {
    unsafe { pyoko_character_event_at(handle, 0, event) }
}

/// Schedules an event at a 100 Hz audio tick. Zero selects the next input tick.
/// # Safety
/// A non-null handle must be valid and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_character_event_at(
    handle: *mut PyokoCharacter,
    tick: u64,
    event: u32,
) -> PyokoStatus {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return PyokoStatus::InvalidArgument;
    };
    let Ok(event) = DialogueEvent::try_from(event) else {
        return PyokoStatus::InvalidArgument;
    };
    control_status(if tick == 0 {
        handle.0.event(event)
    } else {
        handle.0.event_at(tick, event)
    })
}

/// Schedules emotion for the first tick after the accepted PCM.
/// # Safety
/// A non-null handle must be valid and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_character_emotion(
    handle: *mut PyokoCharacter,
    warmth: f32,
    tension: f32,
    surprise: f32,
) -> PyokoStatus {
    unsafe { pyoko_character_emotion_at(handle, 0, warmth, tension, surprise) }
}

/// Schedules emotion at a 100 Hz audio tick. Zero selects the next input tick.
/// # Safety
/// A non-null handle must be valid and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_character_emotion_at(
    handle: *mut PyokoCharacter,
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
        handle.0.set_emotion(emotion)
    } else {
        handle.0.set_emotion_at(tick, emotion)
    })
}

/// Samples the latest pair at a finite, analysis-relative time in seconds.
/// The output tick identifies the discrete state. Continuous values are interpolated.
/// # Safety
/// A non-null handle must be valid and exclusively accessible. Output must be
/// writable and may not alias the handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_character_sample(
    handle: *const PyokoCharacter,
    seconds: f64,
    output: *mut PyokoFrame,
) -> PyokoStatus {
    unsafe {
        write_sample(handle, seconds, output, |handle, seconds| {
            handle.0.sample(seconds).into()
        })
    }
}

unsafe fn write_sample<T, U>(
    handle: *const T,
    seconds: f64,
    output: *mut U,
    sample: impl FnOnce(&T, f64) -> U,
) -> PyokoStatus {
    let Some(handle) = (unsafe { handle.as_ref() }) else {
        return PyokoStatus::InvalidArgument;
    };
    if output.is_null() || !seconds.is_finite() {
        return PyokoStatus::InvalidArgument;
    }
    unsafe { output.write(sample(handle, seconds)) };
    PyokoStatus::Ok
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PyokoLipSyncFrame {
    pub tick: u64,
    /// A, I, U, E and O, in that order.
    pub vowels: [f32; 5],
    pub voice: f32,
    pub closure: f32,
    pub accent: f32,
    pub breath: f32,
    pub level: f32,
}

impl From<LipSyncFrame> for PyokoLipSyncFrame {
    fn from(frame: LipSyncFrame) -> Self {
        let LipSyncFrame {
            tick,
            vowels,
            voice,
            closure,
            accent,
            breath,
            level,
        } = frame;
        Self {
            tick,
            vowels,
            voice,
            closure,
            accent,
            breath,
            level,
        }
    }
}

impl From<PyokoLipSyncFrame> for LipSyncFrame {
    fn from(frame: PyokoLipSyncFrame) -> Self {
        let PyokoLipSyncFrame {
            tick,
            vowels,
            voice,
            closure,
            accent,
            breath,
            level,
        } = frame;
        Self {
            tick,
            vowels,
            voice,
            closure,
            accent,
            breath,
            level,
        }
    }
}

pub type PyokoLipSyncEmit =
    Option<unsafe extern "C" fn(user: *mut std::ffi::c_void, frame: *const PyokoLipSyncFrame)>;

fn lip_sync_with(sample_rate: u32, frontend: Estimator) -> Result<PyokoLipSync, PyokoStatus> {
    LipSync::with_frontend(sample_rate, frontend)
        .map(PyokoLipSync)
        .map_err(|_| PyokoStatus::InvalidSampleRate)
}

/// # Safety
/// A non-null status pointer must be aligned and writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_lip_sync_create(
    sample_rate: u32,
    frontend: u32,
    status: *mut PyokoStatus,
) -> *mut PyokoLipSync {
    let result = create_frontend(sample_rate, frontend)
        .and_then(|frontend| lip_sync_with(sample_rate, frontend));
    unsafe { report_creation(result, status) }
}

/// # Safety
/// Weights and status pointers follow the rules of pyoko_character_create_with_weights.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_lip_sync_create_with_weights(
    sample_rate: u32,
    weights: *const u8,
    len: usize,
    status: *mut PyokoStatus,
) -> *mut PyokoLipSync {
    let result = unsafe { load_weights(sample_rate, weights, len) }
        .and_then(|frontend| lip_sync_with(sample_rate, frontend));
    unsafe { report_creation(result, status) }
}

/// # Safety
/// A non-null handle must come from an acoustic constructor and be exclusively owned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_lip_sync_destroy(handle: *mut PyokoLipSync) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) });
    }
}

/// Returns the lookahead in 10 ms ticks.
/// # Safety
/// A non-null handle must be valid and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_lip_sync_lookahead_ticks(handle: *const PyokoLipSync) -> usize {
    unsafe { handle.as_ref() }.map_or(0, |handle| handle.0.lookahead_ticks())
}

/// # Safety
/// The handle, PCM and callback follow the rules of pyoko_character_push.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_lip_sync_push(
    handle: *mut PyokoLipSync,
    data: *const f32,
    len: usize,
    emit: PyokoLipSyncEmit,
    user: *mut std::ffi::c_void,
) -> PyokoStatus {
    unsafe {
        with_pcm(handle, data, len, |handle, pcm| {
            handle.0.push(pcm, |frame| {
                if let Some(emit) = emit {
                    emit(user, &frame.into());
                }
            });
        })
    }
}

/// # Safety
/// The handle and callback follow the rules of pyoko_character_flush.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_lip_sync_flush(
    handle: *mut PyokoLipSync,
    partial: u32,
    emit: PyokoLipSyncEmit,
    user: *mut std::ffi::c_void,
) -> PyokoStatus {
    let (Some(handle), Some(partial)) = (unsafe { handle.as_mut() }, partial_tick(partial)) else {
        return PyokoStatus::InvalidArgument;
    };
    handle.0.flush(partial, |frame| {
        if let Some(emit) = emit {
            unsafe { emit(user, &frame.into()) };
        }
    });
    PyokoStatus::Ok
}

/// # Safety
/// A non-null handle must be valid and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_lip_sync_reset(
    handle: *mut PyokoLipSync,
    preserve_cmvn: bool,
) -> PyokoStatus {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return PyokoStatus::InvalidArgument;
    };
    handle.0.reset(cmvn_mode(preserve_cmvn));
    PyokoStatus::Ok
}

/// # Safety
/// The handle and output follow the rules of pyoko_character_sample.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_lip_sync_sample(
    handle: *const PyokoLipSync,
    seconds: f64,
    output: *mut PyokoLipSyncFrame,
) -> PyokoStatus {
    unsafe {
        write_sample(handle, seconds, output, |handle, seconds| {
            handle.0.sample(seconds).into()
        })
    }
}

/// # Safety
/// A non-null status pointer must be aligned and writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_animator_create(
    persona: u32,
    status: *mut PyokoStatus,
) -> *mut PyokoAnimator {
    let result = Persona::try_from(persona)
        .map(|persona| PyokoAnimator(Animator::new(persona)))
        .map_err(|_| PyokoStatus::InvalidPersona);
    unsafe { report_creation(result, status) }
}

/// # Safety
/// A non-null handle must come from pyoko_animator_create and be exclusively owned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_animator_destroy(handle: *mut PyokoAnimator) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) });
    }
}

/// Advances performance by one 10 ms tick using caller-supplied acoustics.
/// # Safety
/// Non-null pointers must be valid, aligned and disjoint. The handle and output
/// must be exclusively accessible and the input readable for one frame.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_animator_step(
    handle: *mut PyokoAnimator,
    input: *const PyokoLipSyncFrame,
    output: *mut PyokoFrame,
) -> PyokoStatus {
    let (Some(handle), Some(input), Some(output)) = (
        unsafe { handle.as_mut() },
        unsafe { input.as_ref() },
        unsafe { output.as_mut() },
    ) else {
        return PyokoStatus::InvalidArgument;
    };
    *output = handle.0.step((*input).into()).into();
    PyokoStatus::Ok
}

/// # Safety
/// The handle and output follow the rules of pyoko_character_sample.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_animator_sample(
    handle: *const PyokoAnimator,
    seconds: f64,
    output: *mut PyokoFrame,
) -> PyokoStatus {
    unsafe {
        write_sample(handle, seconds, output, |handle, seconds| {
            handle.0.frames().sample(seconds).into()
        })
    }
}

/// # Safety
/// A non-null handle must be valid and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_animator_event(
    handle: *mut PyokoAnimator,
    event: u32,
) -> PyokoStatus {
    let (Some(handle), Ok(event)) = (unsafe { handle.as_mut() }, DialogueEvent::try_from(event))
    else {
        return PyokoStatus::InvalidArgument;
    };
    handle.0.event(event);
    PyokoStatus::Ok
}

/// # Safety
/// A non-null handle must be valid and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_animator_emotion(
    handle: *mut PyokoAnimator,
    warmth: f32,
    tension: f32,
    surprise: f32,
) -> PyokoStatus {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return PyokoStatus::InvalidArgument;
    };
    handle.0.set_emotion(Emotion {
        warmth,
        tension,
        surprise,
    });
    PyokoStatus::Ok
}

/// # Safety
/// A non-null handle must be valid and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_animator_reset(handle: *mut PyokoAnimator) -> PyokoStatus {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return PyokoStatus::InvalidArgument;
    };
    handle.0.reset();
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
    unsafe {
        apply_profile(
            &handle.profile,
            bits,
            output,
            len,
            |profile, mask, output| {
                profile.apply(
                    Frame {
                        values: frame.values,
                        ..Frame::default()
                    },
                    mask,
                    output,
                );
            },
        )
    }
}

/// Applies a lip-sync frame to the selected mouth tracks.
/// # Safety
/// The arguments follow the rules of pyoko_profile_apply.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_profile_apply_lip_sync(
    handle: *const PyokoProfile,
    frame: *const PyokoLipSyncFrame,
    bits: u8,
    output: *mut f32,
    len: usize,
) -> PyokoStatus {
    let (Some(handle), Some(frame)) = (unsafe { (handle.as_ref(), frame.as_ref()) }) else {
        return PyokoStatus::InvalidArgument;
    };
    unsafe {
        apply_profile(
            &handle.profile,
            bits,
            output,
            len,
            |profile, mask, output| {
                profile.apply_lip_sync((*frame).into(), mask, output);
            },
        )
    }
}

unsafe fn apply_profile(
    profile: &Profile,
    bits: u8,
    output: *mut f32,
    len: usize,
    apply: impl FnOnce(&Profile, TrackMask, &mut [f32]),
) -> PyokoStatus {
    let count = profile.mappings().len();
    if len < count || (count != 0 && output.is_null()) {
        return PyokoStatus::InvalidArgument;
    }
    if count != 0 {
        let output = unsafe { std::slice::from_raw_parts_mut(output, count) };
        apply(profile, TrackMask::from_bits_truncate(bits), output);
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
        assert_eq!(pyoko_abi_version(), 4);
        let mut status = std::mem::MaybeUninit::<PyokoStatus>::uninit();
        unsafe {
            for (rate, frontend, persona, expected) in [
                (4_000, 1, 0, PyokoStatus::InvalidSampleRate),
                (16_000, 9, 0, PyokoStatus::InvalidFrontend),
                (16_000, 1, 9, PyokoStatus::InvalidPersona),
            ] {
                assert!(
                    pyoko_character_create(rate, frontend, persona, status.as_mut_ptr()).is_null()
                );
                assert_eq!(status.assume_init(), expected);
            }
            #[cfg(not(feature = "bundled-weights"))]
            {
                assert!(pyoko_character_create(16_000, 0, 0, status.as_mut_ptr()).is_null());
                assert_eq!(status.assume_init(), PyokoStatus::MissingWeights);
            }
            assert!(
                pyoko_character_create_with_weights(
                    16_000,
                    b"PYKO".as_ptr(),
                    4,
                    0,
                    status.as_mut_ptr()
                )
                .is_null()
            );
            assert_eq!(status.assume_init(), PyokoStatus::InvalidWeights);

            let handle = pyoko_character_create(16_000, 1, 0, status.as_mut_ptr());
            assert!(!handle.is_null());
            assert_eq!(status.assume_init(), PyokoStatus::Ok);
            let pcm = [0.0; 80];
            assert_eq!(
                pyoko_character_push(handle, pcm.as_ptr(), pcm.len(), None, std::ptr::null_mut()),
                PyokoStatus::Ok
            );
            assert_eq!(pyoko_character_event_at(handle, 1, 2), PyokoStatus::Ok);
            assert_eq!(
                pyoko_character_flush(handle, 1, None, std::ptr::null_mut()),
                PyokoStatus::Ok
            );
            let mut frame = PyokoFrame::default();
            assert_eq!(
                pyoko_character_sample(handle, 0.01, &raw mut frame),
                PyokoStatus::Ok
            );
            assert_eq!((frame.tick, frame.dialogue), (1, 1));
            assert_eq!(
                pyoko_character_push(handle, pcm.as_ptr(), pcm.len(), None, std::ptr::null_mut()),
                PyokoStatus::Ok
            );
            pyoko_character_destroy(handle);
        }
    }

    #[test]
    fn character_c_abi_lifecycle_and_guards() {
        for payload in [b"".as_slice(), b"PYK4", b"PYK5", b"PYK6", b"PYKO"] {
            assert!(
                unsafe {
                    pyoko_character_create_with_weights(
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
                pyoko_character_create_with_weights(
                    16_000,
                    std::ptr::null(),
                    0,
                    0,
                    std::ptr::null_mut(),
                )
            }
            .is_null()
        );
        assert_eq!(
            unsafe { pyoko_character_flush(std::ptr::null_mut(), 0, None, std::ptr::null_mut()) },
            PyokoStatus::InvalidArgument
        );

        let handle = unsafe { pyoko_character_create(16_000, 1, 0, std::ptr::null_mut()) };
        assert!(!handle.is_null());
        unsafe {
            assert_eq!(
                pyoko_character_event(std::ptr::null_mut(), 0),
                PyokoStatus::InvalidArgument
            );
            assert_eq!(
                pyoko_character_event(handle, 99),
                PyokoStatus::InvalidArgument
            );
            assert_eq!(pyoko_character_event(handle, 2), PyokoStatus::Ok);
            assert_eq!(
                pyoko_character_emotion(handle, 0.5, 0.2, 0.1),
                PyokoStatus::Ok
            );

            let pcm = [0.1_f32; 320];
            let mut ticks = 0_usize;
            unsafe extern "C" fn on_frame(user: *mut std::ffi::c_void, frame: *const PyokoFrame) {
                let count = unsafe { &mut *(user as *mut usize) };
                let frame = unsafe { &*frame };
                assert!(frame.tick > 0);
                *count += 1;
            }
            assert_eq!(
                pyoko_character_push(
                    handle,
                    pcm.as_ptr(),
                    pcm.len(),
                    Some(on_frame),
                    (&raw mut ticks).cast()
                ),
                PyokoStatus::Ok
            );
            assert_eq!(
                pyoko_character_flush(handle, 0, Some(on_frame), (&raw mut ticks).cast()),
                PyokoStatus::Ok
            );
            assert_eq!(ticks, 2);

            let mut sampled = PyokoFrame::default();
            assert_eq!(
                pyoko_character_sample(handle, 0.015, &raw mut sampled),
                PyokoStatus::Ok
            );
            assert_eq!(sampled.tick, 1);
            assert_eq!(
                pyoko_character_sample(handle, 0.015, std::ptr::null_mut()),
                PyokoStatus::InvalidArgument
            );
            assert_eq!(
                pyoko_character_sample(handle, f64::NAN, &raw mut sampled),
                PyokoStatus::InvalidArgument
            );
            assert_eq!(
                pyoko_character_event_at(handle, 2, 0),
                PyokoStatus::ControlLate
            );
            for _ in 0..64 {
                assert_eq!(
                    pyoko_character_emotion_at(handle, 3, 0.5, 0.2, 0.1),
                    PyokoStatus::Ok
                );
            }
            assert_eq!(
                pyoko_character_event(handle, 0),
                PyokoStatus::ControlQueueFull
            );
            assert_eq!(pyoko_character_reset(handle, true), PyokoStatus::Ok);
            assert_eq!(pyoko_character_event(handle, 0), PyokoStatus::Ok);
            pyoko_character_destroy(handle);
        }
    }

    #[test]
    fn custom_weights_and_profile_c_abi_work() {
        let bytes = include_bytes!("../../../assets/acoustic.pyk");
        let handle = unsafe {
            pyoko_character_create_with_weights(
                16_000,
                bytes.as_ptr(),
                bytes.len(),
                1,
                std::ptr::null_mut(),
            )
        };
        assert!(!handle.is_null());
        unsafe {
            let pcm = [0.15_f32; 640];
            let mut ticks = 0_usize;
            unsafe extern "C" fn on_frame(user: *mut std::ffi::c_void, _: *const PyokoFrame) {
                unsafe { *(user as *mut usize) += 1 };
            }
            assert_eq!(
                pyoko_character_push(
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
                pyoko_character_flush(handle, 0, Some(on_frame), (&raw mut ticks).cast()),
                PyokoStatus::Ok
            );
            assert_eq!(ticks, 4);
            pyoko_character_destroy(handle);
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
    fn lip_sync_callbacks_can_drive_a_standalone_animator() {
        let weights = include_bytes!("../../../assets/acoustic.pyk");
        let pcm: Vec<_> = (0..560).map(|i| 0.3 * (i as f32 * 0.1).sin()).collect();
        let mut frames = Vec::<PyokoLipSyncFrame>::new();
        unsafe extern "C" fn collect(user: *mut std::ffi::c_void, frame: *const PyokoLipSyncFrame) {
            unsafe { (*user.cast::<Vec<PyokoLipSyncFrame>>()).push(*frame) };
        }
        let user = (&raw mut frames).cast();
        unsafe {
            let stream = pyoko_lip_sync_create_with_weights(
                16_000,
                weights.as_ptr(),
                weights.len(),
                std::ptr::null_mut(),
            );
            assert!(!stream.is_null());
            assert_eq!(pyoko_lip_sync_lookahead_ticks(stream), 3);
            assert_eq!(
                pyoko_lip_sync_push(stream, pcm.as_ptr(), pcm.len(), Some(collect), user),
                PyokoStatus::Ok
            );
            assert!(frames.is_empty());
            assert_eq!(
                pyoko_lip_sync_flush(stream, 1, Some(collect), user),
                PyokoStatus::Ok
            );
            assert_eq!(
                frames.iter().map(|f| f.tick).collect::<Vec<_>>(),
                [1, 2, 3, 4]
            );
            assert!(frames.iter().all(|f| f.level > 0.5));
            let mut sampled = PyokoLipSyncFrame::default();
            assert_eq!(
                pyoko_lip_sync_sample(stream, 0.035, &raw mut sampled),
                PyokoStatus::Ok
            );
            assert_eq!(sampled.tick, 3);
            assert!((sampled.level - (frames[2].level + frames[3].level) / 2.0).abs() < 1e-6);
            let performance = pyoko_animator_create(0, std::ptr::null_mut());
            assert!(!performance.is_null());
            assert_eq!(pyoko_animator_event(performance, 2), PyokoStatus::Ok);
            let mut output = PyokoFrame::default();
            for raw in &frames {
                assert_eq!(
                    pyoko_animator_step(performance, raw, &raw mut output),
                    PyokoStatus::Ok
                );
                assert_eq!(
                    (output.tick, output.level, output.dialogue),
                    (raw.tick, raw.level, 1)
                );
            }
            sampled.tick = 42;
            assert_eq!(
                pyoko_animator_step(performance, &raw const sampled, &raw mut output),
                PyokoStatus::Ok
            );
            assert_eq!(output.tick, 42);
            assert_eq!(
                pyoko_animator_sample(performance, 1.0, &raw mut output),
                PyokoStatus::Ok
            );
            assert_eq!(output.tick, 42);
            assert_eq!(pyoko_animator_reset(performance), PyokoStatus::Ok);
            assert_eq!(pyoko_lip_sync_reset(stream, true), PyokoStatus::Ok);
            pyoko_lip_sync_destroy(stream);
            pyoko_animator_destroy(performance);
        }
    }

    #[test]
    fn profile_accepts_a_lip_sync_frame() {
        let profile = pyoko_profile_create(0);
        let raw = PyokoLipSyncFrame {
            vowels: [0.5, 0.4, 0.2, 0.3, 0.25],
            voice: 0.75,
            closure: 0.25,
            breath: 0.2,
            ..PyokoLipSyncFrame::default()
        };
        unsafe {
            let mut values = vec![-1.0; pyoko_profile_count(profile)];
            assert_eq!(
                pyoko_profile_apply_lip_sync(
                    profile,
                    &raw const raw,
                    7,
                    values.as_mut_ptr(),
                    values.len()
                ),
                PyokoStatus::Ok
            );
            assert!((values[0] - 0.6417).abs() < 1e-6);
            assert!((values[1] - 0.1775).abs() < 1e-6);
            assert!(values[2..].iter().all(|&value| value == -1.0));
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
    fn batch_feature_cmvn_and_dsp_c_abi_match_frontend() {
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
