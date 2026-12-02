//! Native C ABI for streaming lip sync, optional animation and retargeting.

use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr::{null, null_mut};

use pyoko::{
    Animator, AnimatorFrame, Cmvn, ControlError, DialogueMode, Emotion, FlushMode, Frame, LipSync,
    Persona, ProfileOutputError, SampleRateError,
    frontend::{Dsp, Frontend, Micro},
    profile::{Profile, TrackMask},
};

#[cfg(feature = "training")]
use pyoko::frontend::{FEATURE_COUNT, PcmAnalyzer};

pub use pyoko::rig::PARAMETER_COUNT as PYOKO_PARAMETER_COUNT;
#[cfg(feature = "training")]
pub const PYOKO_FEATURE_COUNT: usize = FEATURE_COUNT;

/// cbindgen:no-export
pub type PyokoFrontend = u32;
/// cbindgen:no-export
pub type PyokoPersona = u32;
/// cbindgen:no-export
pub type PyokoFlushMode = u32;
/// cbindgen:no-export
pub type PyokoDialogueMode = u32;
/// cbindgen:no-export
pub type PyokoDialogue = u32;
/// cbindgen:no-export
pub type PyokoMouth = u32;
/// cbindgen:no-export
pub type PyokoProfileKind = u32;
/// cbindgen:no-export
pub type PyokoTrack = u32;

type Estimator = Box<dyn Frontend + Send + Sync>;

pub struct Pyoko(LipSync<Estimator>);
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
    InvalidProfileKind = 9,
    InvalidProfile = 10,
}

#[unsafe(no_mangle)]
/// Returns the native ABI version used by this library.
pub extern "C" fn pyoko_abi_version() -> u32 {
    7
}

unsafe fn report_creation<T>(result: Result<T, PyokoStatus>, status: *mut PyokoStatus) -> *mut T {
    if !status.is_null() {
        unsafe { status.write(result.as_ref().err().copied().unwrap_or(PyokoStatus::Ok)) };
    }
    result.map_or(null_mut(), |value| Box::into_raw(Box::new(value)))
}

/// Returns a static, NUL-terminated English description, including for unknown status codes.
#[unsafe(no_mangle)]
pub extern "C" fn pyoko_status_message(status: u32) -> *const c_char {
    // Match the integer so callers can pass values outside the Rust enum.
    match status {
        x if x == PyokoStatus::Ok as u32 => c"success",
        x if x == PyokoStatus::InvalidSampleRate as u32 => c"invalid sample rate",
        x if x == PyokoStatus::InvalidFrontend as u32 => c"invalid frontend",
        x if x == PyokoStatus::InvalidPersona as u32 => c"invalid persona",
        x if x == PyokoStatus::MissingWeights as u32 => c"no bundled weights",
        x if x == PyokoStatus::InvalidWeights as u32 => c"invalid model weights",
        x if x == PyokoStatus::InvalidArgument as u32 => c"invalid argument",
        x if x == PyokoStatus::ControlLate as u32 => c"the control tick has already been emitted",
        x if x == PyokoStatus::ControlQueueFull as u32 => c"the animation control queue is full",
        x if x == PyokoStatus::InvalidProfileKind as u32 => c"invalid profile kind",
        x if x == PyokoStatus::InvalidProfile as u32 => c"invalid retargeting profile",
        _ => c"unknown status",
    }
    .as_ptr()
}

/// Zero initialization selects the bundled Micro frontend at 16 kHz and unity gain.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PyokoConfig {
    /// Sample rate in Hz, or 0 for 16 kHz.
    pub sample_rate: u32,
    pub frontend: PyokoFrontend,
    /// Optional PYKO model bytes. When absent, set both weights and weights_len to 0.
    pub weights: *const c_void,
    pub weights_len: usize,
    /// PCM multiplier from 0 to 16. A zero-initialized field uses unity gain.
    pub input_gain: f32,
    /// Set true to use an explicit gain of zero (mute).
    pub has_input_gain: bool,
}

impl PyokoConfig {
    unsafe fn create(self) -> Result<Pyoko, PyokoStatus> {
        let rate = if self.sample_rate == 0 {
            pyoko::frontend::SAMPLE_RATE
        } else {
            self.sample_rate
        };
        SampleRateError::check(rate).map_err(|_| PyokoStatus::InvalidSampleRate)?;
        let frontend: Estimator = match (self.frontend, self.weights.is_null(), self.weights_len) {
            (0 | 1, false, 0) | (0 | 1, true, 1..) => return Err(PyokoStatus::InvalidWeights),
            (0, true, 0) => {
                #[cfg(feature = "bundled-weights")]
                {
                    Box::new(Micro::default())
                }
                #[cfg(not(feature = "bundled-weights"))]
                {
                    return Err(PyokoStatus::MissingWeights);
                }
            }
            (0, false, len) if len <= isize::MAX as usize => {
                let bytes = unsafe { std::slice::from_raw_parts(self.weights.cast::<u8>(), len) };
                Box::new(Micro::from_bytes(bytes).map_err(|_| PyokoStatus::InvalidWeights)?)
            }
            (0, false, _) => return Err(PyokoStatus::InvalidWeights),
            (1, true, 0) => Box::new(Dsp),
            (1, false, _) => return Err(PyokoStatus::InvalidArgument),
            _ => return Err(PyokoStatus::InvalidFrontend),
        };
        let gain = if self.input_gain == 0.0 && !self.has_input_gain {
            1.0
        } else {
            self.input_gain
        };
        LipSync::with_frontend(rate, frontend)
            .map_err(|_| PyokoStatus::InvalidSampleRate)?
            .with_input_gain(gain)
            .map(Pyoko)
            .map_err(|_| PyokoStatus::InvalidArgument)
    }
}

/// Creates a lip-sync stream. NULL config selects the defaults. The library
/// copies any model data it needs before returning. Status is optional.
/// # Safety
/// A non-null config must be aligned and readable. Non-null weights with a
/// nonzero length must be readable for weights_len bytes. A non-null status
/// must be aligned, writable and disjoint from the config and weights.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_create(
    config: *const PyokoConfig,
    status: *mut PyokoStatus,
) -> *mut Pyoko {
    let config = unsafe { config.as_ref() }.copied().unwrap_or_default();
    unsafe { report_creation(config.create(), status) }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PyokoFrame {
    pub tick: u64,
    /// A, I, U, E and O, in that order.
    pub vowels: [f32; 5],
    pub voice: f32,
    pub closure: f32,
    pub accent: f32,
    pub breath: f32,
    pub level: f32,
}

impl From<Frame> for PyokoFrame {
    fn from(frame: Frame) -> Self {
        let Frame {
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

impl From<PyokoFrame> for Frame {
    fn from(frame: PyokoFrame) -> Self {
        let PyokoFrame {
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

/// Optional callback. The frame is valid only during the call.
pub type PyokoFrameEmit = Option<unsafe extern "C" fn(user: *mut c_void, frame: *const PyokoFrame)>;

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

fn cmvn_mode(preserve: bool) -> Cmvn {
    if preserve {
        Cmvn::Preserve
    } else {
        Cmvn::Clear
    }
}

unsafe fn write_frame<T, U>(
    handle: *const T,
    output: *mut U,
    frame: impl FnOnce(&T) -> U,
) -> PyokoStatus {
    let Some(handle) = (unsafe { handle.as_ref() }) else {
        return PyokoStatus::InvalidArgument;
    };
    if output.is_null() {
        return PyokoStatus::InvalidArgument;
    }
    unsafe { output.write(frame(handle)) };
    PyokoStatus::Ok
}

/// # Safety
/// A non-null handle must come from pyoko_create and be exclusively owned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_destroy(handle: *mut Pyoko) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) });
    }
}

/// Returns the lookahead in 10 ms ticks.
/// # Safety
/// A non-null handle must be valid and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_lookahead_ticks(handle: *const Pyoko) -> usize {
    unsafe { handle.as_ref() }.map_or(0, |handle| handle.0.lookahead_ticks())
}

/// Returns the input sample rate in Hz, or 0 for a NULL handle.
/// # Safety
/// A non-null handle must be live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_sample_rate(handle: *const Pyoko) -> u32 {
    unsafe { handle.as_ref() }.map_or(0, |handle| handle.0.sample_rate())
}

/// Sets the PCM multiplier applied before analysis. Zero mutes the stream.
/// # Safety
/// A non-null handle must be live and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_set_input_gain(handle: *mut Pyoko, gain: f32) -> PyokoStatus {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return PyokoStatus::InvalidArgument;
    };
    if handle.0.set_input_gain(gain).is_err() {
        return PyokoStatus::InvalidArgument;
    }
    PyokoStatus::Ok
}

/// An optional callback receives each newly emitted tick. Pass NULL to read later.
/// # Safety
/// The handle must be live and exclusively accessible. Data must be readable
/// for len floats, or may be NULL when len is zero. If provided, the callback
/// must not access the handle or change the PCM while push is in progress.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_push(
    handle: *mut Pyoko,
    data: *const f32,
    len: usize,
    emit: PyokoFrameEmit,
    user: *mut c_void,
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

/// Drains the stream. PYOKO_FLUSH_MODE_PAD (0) pads an incomplete final tick.
/// # Safety
/// The handle must be live and exclusively accessible. An optional callback
/// must not access the handle while flush is in progress.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_flush(
    handle: *mut Pyoko,
    mode: PyokoFlushMode,
    emit: PyokoFrameEmit,
    user: *mut c_void,
) -> PyokoStatus {
    let (Some(handle), Ok(mode)) = (unsafe { handle.as_mut() }, FlushMode::try_from(mode)) else {
        return PyokoStatus::InvalidArgument;
    };
    handle.0.flush(mode, |frame| {
        if let Some(emit) = emit {
            unsafe { emit(user, &frame.into()) };
        }
    });
    PyokoStatus::Ok
}

/// # Safety
/// A non-null handle must be valid and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_reset(handle: *mut Pyoko, preserve_cmvn: bool) -> PyokoStatus {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return PyokoStatus::InvalidArgument;
    };
    handle.0.reset(cmvn_mode(preserve_cmvn));
    PyokoStatus::Ok
}

/// Copies the latest frame, or the tick-zero frame before any audio is emitted.
/// # Safety
/// The handle must be live. Output must be writable for one frame and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_read(handle: *const Pyoko, output: *mut PyokoFrame) -> PyokoStatus {
    unsafe { write_frame(handle, output, |handle| handle.0.read().into()) }
}

/// # Safety
/// The handle and output follow the rules of pyoko_read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_sample(
    handle: *const Pyoko,
    seconds: f64,
    output: *mut PyokoFrame,
) -> PyokoStatus {
    if !seconds.is_finite() {
        return PyokoStatus::InvalidArgument;
    }
    unsafe { write_frame(handle, output, |handle| handle.0.sample(seconds).into()) }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PyokoAnimatorFrame {
    pub tick: u64,
    pub values: [f32; PYOKO_PARAMETER_COUNT],
    pub mouth: PyokoMouth,
    pub eyes_closed: bool,
    pub dialogue: PyokoDialogue,
    pub level: f32,
}

impl From<AnimatorFrame> for PyokoAnimatorFrame {
    fn from(frame: AnimatorFrame) -> Self {
        Self {
            tick: frame.tick,
            values: frame.values,
            mouth: frame.sprite.mouth as u32,
            eyes_closed: frame.sprite.eyes_closed,
            dialogue: frame.sprite.dialogue as u32,
            level: frame.level,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PyokoEmotion {
    pub warmth: f32,
    pub tension: f32,
    pub surprise: f32,
}

impl From<PyokoEmotion> for Emotion {
    fn from(value: PyokoEmotion) -> Self {
        Self {
            warmth: value.warmth,
            tension: value.tension,
            surprise: value.surprise,
        }
    }
}

/// Zero initialization selects the balanced persona with mouth smoothing disabled.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PyokoAnimatorConfig {
    pub persona: PyokoPersona,
    /// Time constant in seconds from 0 to 1. Zero disables smoothing.
    pub mouth_smoothing: f32,
}

/// Creates an animator. NULL config selects the defaults. Status is optional.
/// # Safety
/// A non-null config must be aligned and readable. A non-null status pointer
/// must be aligned, writable and disjoint from the config.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_animator_create(
    config: *const PyokoAnimatorConfig,
    status: *mut PyokoStatus,
) -> *mut PyokoAnimator {
    let config = unsafe { config.as_ref() }.copied().unwrap_or_default();
    let result = Persona::try_from(config.persona)
        .map_err(|_| PyokoStatus::InvalidPersona)
        .and_then(|persona| {
            Animator::new(persona)
                .with_mouth_smoothing(config.mouth_smoothing)
                .map(PyokoAnimator)
                .map_err(|_| PyokoStatus::InvalidArgument)
        });
    unsafe { report_creation(result, status) }
}

/// Sets the mouth smoothing time constant in seconds. Zero disables smoothing.
/// # Safety
/// A non-null handle must be live and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_animator_set_mouth_smoothing(
    handle: *mut PyokoAnimator,
    seconds: f32,
) -> PyokoStatus {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return PyokoStatus::InvalidArgument;
    };
    if handle.0.set_mouth_smoothing(seconds).is_err() {
        return PyokoStatus::InvalidArgument;
    }
    PyokoStatus::Ok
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
    input: *const PyokoFrame,
    output: *mut PyokoAnimatorFrame,
) -> PyokoStatus {
    let (Some(handle), Some(input)) = (unsafe { handle.as_mut() }, unsafe { input.as_ref() })
    else {
        return PyokoStatus::InvalidArgument;
    };
    if output.is_null() {
        return PyokoStatus::InvalidArgument;
    }
    unsafe { output.write(handle.0.step((*input).into()).into()) };
    PyokoStatus::Ok
}

/// Copies the latest animation frame, including the initial tick-zero frame.
/// # Safety
/// The handle must be live. Output must be writable for one frame and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_animator_read(
    handle: *const PyokoAnimator,
    output: *mut PyokoAnimatorFrame,
) -> PyokoStatus {
    unsafe { write_frame(handle, output, |handle| handle.0.read().into()) }
}

/// # Safety
/// The handle and output follow the rules of pyoko_animator_read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_animator_sample(
    handle: *const PyokoAnimator,
    seconds: f64,
    output: *mut PyokoAnimatorFrame,
) -> PyokoStatus {
    if !seconds.is_finite() {
        return PyokoStatus::InvalidArgument;
    }
    unsafe { write_frame(handle, output, |handle| handle.0.sample(seconds).into()) }
}

/// # Safety
/// A non-null handle must be valid and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_animator_set_dialogue(
    handle: *mut PyokoAnimator,
    mode: PyokoDialogueMode,
) -> PyokoStatus {
    let (Some(handle), Ok(mode)) = (unsafe { handle.as_mut() }, DialogueMode::try_from(mode))
    else {
        return PyokoStatus::InvalidArgument;
    };
    handle.0.set_dialogue(mode);
    PyokoStatus::Ok
}

/// # Safety
/// A non-null handle must be live and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_animator_set_partner_speaking(
    handle: *mut PyokoAnimator,
    speaking: bool,
) -> PyokoStatus {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return PyokoStatus::InvalidArgument;
    };
    handle.0.set_partner_speaking(speaking);
    PyokoStatus::Ok
}

/// # Safety
/// A non-null handle must be valid and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_animator_set_emotion(
    handle: *mut PyokoAnimator,
    emotion: PyokoEmotion,
) -> PyokoStatus {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return PyokoStatus::InvalidArgument;
    };
    handle.0.set_emotion(emotion.into());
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

fn control_status(result: Result<(), ControlError>) -> PyokoStatus {
    match result {
        Ok(()) => PyokoStatus::Ok,
        Err(ControlError::Late) => PyokoStatus::ControlLate,
        Err(ControlError::Full) => PyokoStatus::ControlQueueFull,
        Err(_) => PyokoStatus::InvalidArgument,
    }
}

/// Schedules a dialogue mode on a future audio tick.
/// # Safety
/// A non-null handle must be live and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_animator_set_dialogue_at(
    handle: *mut PyokoAnimator,
    tick: u64,
    mode: PyokoDialogueMode,
) -> PyokoStatus {
    let (Some(handle), Ok(mode)) = (unsafe { handle.as_mut() }, DialogueMode::try_from(mode))
    else {
        return PyokoStatus::InvalidArgument;
    };
    control_status(handle.0.set_dialogue_at(tick, mode))
}

/// Schedules a partner speaking change on a future audio tick.
/// # Safety
/// A non-null handle must be live and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_animator_set_partner_speaking_at(
    handle: *mut PyokoAnimator,
    tick: u64,
    speaking: bool,
) -> PyokoStatus {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return PyokoStatus::InvalidArgument;
    };
    control_status(handle.0.set_partner_speaking_at(tick, speaking))
}

/// Schedules an emotion baseline on a future audio tick.
/// # Safety
/// A non-null handle must be live and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_animator_set_emotion_at(
    handle: *mut PyokoAnimator,
    tick: u64,
    emotion: PyokoEmotion,
) -> PyokoStatus {
    let Some(handle) = (unsafe { handle.as_mut() }) else {
        return PyokoStatus::InvalidArgument;
    };
    control_status(handle.0.set_emotion_at(tick, emotion.into()))
}

pub struct PyokoProfile {
    profile: Profile,
    ids: Vec<CString>,
}

impl PyokoProfile {
    fn new(profile: Profile) -> Result<Self, PyokoStatus> {
        let ids = profile
            .mappings()
            .iter()
            .map(|m| CString::new(m.id.as_str()))
            .collect::<Result<_, _>>()
            .map_err(|_| PyokoStatus::InvalidProfile)?;
        Ok(Self { profile, ids })
    }
}

/// Creates a built-in retargeting profile. Status is optional.
/// # Safety
/// A non-null status pointer must be aligned and writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_profile_create(
    kind: PyokoProfileKind,
    status: *mut PyokoStatus,
) -> *mut PyokoProfile {
    let result = match kind {
        0 => PyokoProfile::new(Profile::live2d()),
        1 => PyokoProfile::new(Profile::vrm0()),
        2 => PyokoProfile::new(Profile::vrm1()),
        _ => Err(PyokoStatus::InvalidProfileKind),
    };
    unsafe { report_creation(result, status) }
}

/// Loads a profile from UTF-8 JSON. Destination IDs cannot contain NUL.
/// Status is optional.
/// # Safety
/// Non-null JSON must be readable up to and including its terminating NUL.
/// A non-null status pointer must be aligned, writable and disjoint from JSON.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_profile_from_json(
    json: *const c_char,
    status: *mut PyokoStatus,
) -> *mut PyokoProfile {
    let result = if json.is_null() {
        Err(PyokoStatus::InvalidArgument)
    } else {
        let bytes = unsafe { CStr::from_ptr(json) }.to_bytes();
        Profile::from_json(bytes)
            .map_err(|_| PyokoStatus::InvalidProfile)
            .and_then(PyokoProfile::new)
    };
    unsafe { report_creation(result, status) }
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
    unsafe { handle.as_ref() }.map_or(0, |h| h.ids.len())
}

/// Returns a NUL-terminated UTF-8 ID valid until the profile is destroyed,
/// or NULL if the profile or index is invalid.
/// # Safety
/// A non-null handle must point to a live profile.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_profile_id(
    handle: *const PyokoProfile,
    index: usize,
) -> *const c_char {
    unsafe { handle.as_ref() }
        .and_then(|h| h.ids.get(index))
        .map_or(null(), |id| id.as_ptr())
}

/// Applies a lip-sync frame to the profile's mouth slots.
/// # Safety
/// All non-null arguments must be valid and non-aliasing. Output must have
/// len initialized, writable float slots and len must be at least pyoko_profile_count.
/// Slots outside the mouth track are left untouched.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_profile_apply(
    handle: *const PyokoProfile,
    frame: *const PyokoFrame,
    output: *mut f32,
    len: usize,
) -> PyokoStatus {
    let (Some(handle), Some(frame)) = (unsafe { (handle.as_ref(), frame.as_ref()) }) else {
        return PyokoStatus::InvalidArgument;
    };
    unsafe {
        apply_profile(handle, output, len, |profile, output| {
            profile.apply((*frame).into(), output)
        })
    }
}

/// Applies an animation frame with a mask composed of PYOKO_TRACK flags.
/// # Safety
/// Arguments follow the rules of pyoko_profile_apply. Masked slots are left untouched.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pyoko_profile_apply_animator(
    handle: *const PyokoProfile,
    frame: *const PyokoAnimatorFrame,
    tracks: PyokoTrack,
    output: *mut f32,
    len: usize,
) -> PyokoStatus {
    let (Some(handle), Some(frame)) = (unsafe { (handle.as_ref(), frame.as_ref()) }) else {
        return PyokoStatus::InvalidArgument;
    };
    let frame = AnimatorFrame {
        values: frame.values,
        ..AnimatorFrame::default()
    };
    let mask = TrackMask::from_bits_truncate(tracks as u8);
    unsafe {
        apply_profile(handle, output, len, |profile, output| {
            profile.apply_animator(frame, mask, output)
        })
    }
}

unsafe fn apply_profile(
    handle: &PyokoProfile,
    output: *mut f32,
    len: usize,
    apply: impl FnOnce(&Profile, &mut [f32]) -> Result<(), ProfileOutputError>,
) -> PyokoStatus {
    let count = len.min(handle.ids.len());
    if count != 0 && output.is_null() {
        return PyokoStatus::InvalidArgument;
    }
    let output = if count == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(output, count) }
    };
    match apply(&handle.profile, output) {
        Ok(()) => PyokoStatus::Ok,
        Err(_) => PyokoStatus::InvalidArgument,
    }
}

/// Returns the number of rows written, or -1 for invalid input or insufficient output space.
/// # Safety
/// `pcm` must point to `pcm_len` readable floats (or be null when `pcm_len == 0`).
/// `out_features` must point to `max_rows * PYOKO_FEATURE_COUNT` writable floats without aliasing.
#[cfg(feature = "training")]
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
#[cfg(feature = "training")]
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
    fn creation_validates_config_and_accepts_explicit_weights() {
        let weights = include_bytes!("../../../assets/acoustic.pyk");
        let mut status = PyokoStatus::Ok;
        unsafe {
            for (config, expected) in [
                (
                    PyokoConfig {
                        sample_rate: 4_000,
                        ..PyokoConfig::default()
                    },
                    PyokoStatus::InvalidSampleRate,
                ),
                (
                    PyokoConfig {
                        frontend: 42,
                        ..PyokoConfig::default()
                    },
                    PyokoStatus::InvalidFrontend,
                ),
                (
                    PyokoConfig {
                        weights_len: 1,
                        ..PyokoConfig::default()
                    },
                    PyokoStatus::InvalidWeights,
                ),
                (
                    PyokoConfig {
                        weights: weights.as_ptr().cast(),
                        weights_len: 1,
                        ..PyokoConfig::default()
                    },
                    PyokoStatus::InvalidWeights,
                ),
                (
                    PyokoConfig {
                        frontend: 1,
                        weights: weights.as_ptr().cast(),
                        weights_len: weights.len(),
                        ..PyokoConfig::default()
                    },
                    PyokoStatus::InvalidArgument,
                ),
            ] {
                assert!(pyoko_create(&config, &mut status).is_null());
                assert_eq!(status, expected);
            }
            let invalid_persona = PyokoAnimatorConfig {
                persona: 42,
                ..Default::default()
            };
            assert!(pyoko_animator_create(&invalid_persona, &mut status).is_null());
            assert_eq!(status, PyokoStatus::InvalidPersona);
            assert_eq!(
                CStr::from_ptr(pyoko_status_message(status as u32)),
                c"invalid persona"
            );
            assert_eq!(
                CStr::from_ptr(pyoko_status_message(u32::MAX)),
                c"unknown status"
            );

            let stream = pyoko_create(null(), &mut status);
            #[cfg(feature = "bundled-weights")]
            {
                assert_eq!(status, PyokoStatus::Ok);
                assert_eq!(pyoko_sample_rate(stream), 16_000);
                pyoko_destroy(stream);
            }
            #[cfg(not(feature = "bundled-weights"))]
            {
                assert!(stream.is_null());
                assert_eq!(status, PyokoStatus::MissingWeights);
            }

            let config = PyokoConfig {
                sample_rate: 22_050,
                weights: weights.as_ptr().cast(),
                weights_len: weights.len(),
                ..PyokoConfig::default()
            };
            let stream = pyoko_create(&config, null_mut());
            assert!(!stream.is_null());
            assert_eq!(pyoko_sample_rate(stream), 22_050);
            assert_eq!(pyoko_lookahead_ticks(stream), 3);
            pyoko_destroy(stream);
        }
    }

    #[test]
    fn stream_and_animator_lifecycle() {
        let config = PyokoConfig {
            frontend: 1,
            ..PyokoConfig::default()
        };
        let mut frames = Vec::<PyokoFrame>::new();
        let pcm = [0.0; 400];
        let mut frame = PyokoFrame::default();
        unsafe extern "C" fn collect(user: *mut c_void, frame: *const PyokoFrame) {
            unsafe { (*user.cast::<Vec<PyokoFrame>>()).push(*frame) };
        }
        let user = (&raw mut frames).cast();
        unsafe {
            let stream = pyoko_create(&config, null_mut());
            assert_eq!(pyoko_read(stream, &mut frame), PyokoStatus::Ok);
            assert_eq!(frame.tick, 0);
            assert_eq!(
                pyoko_push(null_mut(), null(), 0, None, null_mut()),
                PyokoStatus::InvalidArgument
            );
            assert_eq!(
                pyoko_push(stream, null(), 1, None, null_mut()),
                PyokoStatus::InvalidArgument
            );
            assert_eq!(
                pyoko_flush(stream, 9, None, null_mut()),
                PyokoStatus::InvalidArgument
            );
            assert_eq!(
                pyoko_push(stream, pcm.as_ptr(), pcm.len(), Some(collect), user),
                PyokoStatus::Ok
            );
            assert_eq!(pyoko_flush(stream, 0, Some(collect), user), PyokoStatus::Ok);
            assert_eq!(frames.iter().map(|f| f.tick).collect::<Vec<_>>(), [1, 2, 3]);
            assert_eq!(
                pyoko_push(stream, pcm.as_ptr(), 160, None, null_mut()),
                PyokoStatus::Ok
            );
            assert_eq!(pyoko_read(stream, &mut frame), PyokoStatus::Ok);
            assert_eq!(frame.tick, 4);
            assert_eq!(
                pyoko_sample(stream, f64::NAN, &mut frame),
                PyokoStatus::InvalidArgument
            );

            let animator = pyoko_animator_create(null(), null_mut());
            assert_eq!(
                pyoko_animator_set_dialogue_at(animator, 2, 2),
                PyokoStatus::Ok
            );
            assert_eq!(
                pyoko_animator_set_partner_speaking_at(animator, 2, true),
                PyokoStatus::Ok
            );
            let emotion = PyokoEmotion {
                surprise: 1.0,
                ..PyokoEmotion::default()
            };
            assert_eq!(
                pyoko_animator_set_emotion_at(animator, 2, emotion),
                PyokoStatus::Ok
            );
            let mut output = PyokoAnimatorFrame::default();
            assert_eq!(
                pyoko_animator_step(animator, &frames[0], &mut output),
                PyokoStatus::Ok
            );
            assert_eq!(output.dialogue, 0);
            assert_eq!(
                pyoko_animator_step(animator, &frames[1], &mut output),
                PyokoStatus::Ok
            );
            assert_eq!(output.dialogue, 1);
            assert_eq!(
                pyoko_animator_set_dialogue_at(animator, 2, 1),
                PyokoStatus::ControlLate
            );
            for tick in 3..67 {
                assert_eq!(
                    pyoko_animator_set_dialogue_at(animator, tick, 1),
                    PyokoStatus::Ok
                );
            }
            assert_eq!(
                pyoko_animator_set_dialogue_at(animator, 67, 1),
                PyokoStatus::ControlQueueFull
            );
            assert_eq!(
                pyoko_animator_sample(animator, 0.02, &mut output),
                PyokoStatus::Ok
            );
            assert_eq!(output.tick, 2);
            assert_eq!(pyoko_animator_read(animator, &mut output), PyokoStatus::Ok);
            assert_eq!(output.tick, 2);
            let profile = pyoko_profile_create(0, null_mut());
            let mut mapped = [-1.0; 32];
            assert_eq!(
                pyoko_profile_apply_animator(profile, &output, 7, mapped.as_mut_ptr(), 1),
                PyokoStatus::InvalidArgument
            );
            assert_eq!(
                pyoko_profile_apply_animator(
                    profile,
                    &output,
                    7,
                    mapped.as_mut_ptr(),
                    mapped.len()
                ),
                PyokoStatus::Ok
            );
            assert!(mapped[2] >= 0.0);
            pyoko_profile_destroy(profile);
            assert_eq!(pyoko_animator_reset(animator), PyokoStatus::Ok);
            assert_eq!(pyoko_reset(stream, true), PyokoStatus::Ok);
            assert_eq!(pyoko_sample(stream, 1.0, &mut frame), PyokoStatus::Ok);
            assert_eq!(frame.tick, 0);
            pyoko_animator_destroy(animator);
            pyoko_destroy(stream);
        }
    }

    #[test]
    fn gain_configuration_supports_default_and_explicit_mute() {
        let mut config = PyokoConfig {
            frontend: 1,
            ..PyokoConfig::default()
        };
        let pcm = [0.1_f32; 320];
        let mut out = PyokoFrame::default();
        unsafe {
            let stream = pyoko_create(&config, null_mut());
            assert_eq!(
                pyoko_push(stream, pcm.as_ptr(), pcm.len(), None, null_mut()),
                PyokoStatus::Ok
            );
            assert_eq!(pyoko_read(stream, &mut out), PyokoStatus::Ok);
            let unity = out.level;
            assert!(unity > 0.0);
            pyoko_destroy(stream);

            config.has_input_gain = true;
            let stream = pyoko_create(&config, null_mut());
            assert_eq!(
                pyoko_push(stream, pcm.as_ptr(), pcm.len(), None, null_mut()),
                PyokoStatus::Ok
            );
            assert_eq!(pyoko_read(stream, &mut out), PyokoStatus::Ok);
            assert_eq!(out.level, 0.0);
            assert_eq!(pyoko_set_input_gain(stream, 2.0), PyokoStatus::Ok);
            assert_eq!(
                pyoko_set_input_gain(stream, f32::NAN),
                PyokoStatus::InvalidArgument
            );
            assert_eq!(pyoko_reset(stream, false), PyokoStatus::Ok);
            assert_eq!(
                pyoko_push(stream, pcm.as_ptr(), pcm.len(), None, null_mut()),
                PyokoStatus::Ok
            );
            assert_eq!(pyoko_read(stream, &mut out), PyokoStatus::Ok);
            assert!(out.level > unity);
            pyoko_destroy(stream);
        }
    }

    #[test]
    fn profile_ids_are_c_strings_and_acoustic_mapping_writes_only_mouth() {
        let mut output = [-1.0; 32];
        let raw = PyokoFrame {
            vowels: [0.5, 0.4, 0.2, 0.3, 0.25],
            voice: 0.75,
            closure: 0.25,
            breath: 0.2,
            ..PyokoFrame::default()
        };
        unsafe {
            let live2d = pyoko_profile_create(0, null_mut());
            assert_eq!(
                CStr::from_ptr(pyoko_profile_id(live2d, 0)),
                c"ParamMouthOpenY"
            );
            assert!(pyoko_profile_id(live2d, pyoko_profile_count(live2d)).is_null());
            assert_eq!(
                pyoko_profile_apply(live2d, &raw, output.as_mut_ptr(), output.len()),
                PyokoStatus::Ok
            );
            assert!((output[0] - 0.6417).abs() < 1e-6);
            assert!(output[2..].iter().all(|&value| value == -1.0));
            pyoko_profile_destroy(live2d);

            let vrm0 = pyoko_profile_create(1, null_mut());
            assert_eq!(CStr::from_ptr(pyoko_profile_id(vrm0, 0)), c"a");
            assert_eq!(CStr::from_ptr(pyoko_profile_id(vrm0, 6)), c"joy");
            pyoko_profile_destroy(vrm0);

            let json = cr#"{"mappings":[{"id":"mouth","track":"mouth","terms":[],"offset":0,"min":0,"max":1}]}"#;
            let mut status = PyokoStatus::InvalidArgument;
            let custom = pyoko_profile_from_json(json.as_ptr(), &mut status);
            assert_eq!(status, PyokoStatus::Ok);
            assert_eq!(CStr::from_ptr(pyoko_profile_id(custom, 0)), c"mouth");
            pyoko_profile_destroy(custom);
            let interior = cr#"{"mappings":[{"id":"a\u0000b","track":"mouth","terms":[],"offset":0,"min":0,"max":1}]}"#;
            assert!(pyoko_profile_from_json(interior.as_ptr(), &mut status).is_null());
            assert_eq!(status, PyokoStatus::InvalidProfile);
            assert!(pyoko_profile_from_json(c"{".as_ptr(), &mut status).is_null());
            assert_eq!(status, PyokoStatus::InvalidProfile);
            assert!(pyoko_profile_from_json(null(), &mut status).is_null());
            assert_eq!(status, PyokoStatus::InvalidArgument);
            assert!(pyoko_profile_create(u32::MAX, &mut status).is_null());
            assert_eq!(status, PyokoStatus::InvalidProfileKind);
            assert_eq!(
                CStr::from_ptr(pyoko_status_message(status as u32)),
                c"invalid profile kind"
            );
            let builtin = pyoko_profile_create(2, &mut status);
            assert_eq!(status, PyokoStatus::Ok);
            assert!(!builtin.is_null());
            pyoko_profile_destroy(builtin);
        }
    }

    #[cfg(feature = "training")]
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
