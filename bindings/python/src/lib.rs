//! Python bindings for the pyoko engine and character retargeting profiles.

use pyo3::{
    buffer::PyUntypedBuffer,
    exceptions::{PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyBytes, PyDict, PyMemoryView, PyTuple},
};
use pyoko::{
    Cmvn, Dialogue, DialogueMode, Emotion, FlushMode, Mouth, Parameter, Persona,
    frontend::{Dsp, Frontend, Micro},
    profile::{Track, TrackMask},
};

type Estimator = Box<dyn Frontend + Send + Sync>;

fn load_frontend(frontend: &str, weights: Option<&Bound<'_, PyAny>>) -> PyResult<Estimator> {
    match (frontend, weights) {
        ("micro", Some(weights)) => {
            let bytes = match weights.cast::<PyBytes>() {
                Ok(bytes) => bytes.clone(),
                Err(_) => PyMemoryView::from(weights)?
                    .call_method0("tobytes")?
                    .cast_into::<PyBytes>()?,
            };
            Micro::from_bytes(bytes.as_bytes())
                .map(|micro| Box::new(micro) as Estimator)
                .map_err(|err| PyValueError::new_err(err.to_string()))
        }
        ("micro", None) => Ok(Box::new(Micro::default())),
        ("dsp", None) => Ok(Box::new(Dsp)),
        ("dsp", Some(_)) => Err(PyValueError::new_err(
            "model weights require the micro frontend",
        )),
        _ => Err(PyValueError::new_err("unknown frontend")),
    }
}

fn parse_persona(persona: &str) -> PyResult<Persona> {
    match persona {
        "balanced" => Ok(Persona::Balanced),
        "lively" => Ok(Persona::Lively),
        "reserved" => Ok(Persona::Reserved),
        _ => Err(PyValueError::new_err("unknown persona")),
    }
}

fn flush_mode(value: &str) -> PyResult<FlushMode> {
    match value {
        "keep" => Ok(FlushMode::Keep),
        "pad" => Ok(FlushMode::Pad),
        "discard" => Ok(FlushMode::Discard),
        _ => Err(PyValueError::new_err(
            "flush_mode must be 'pad', 'keep' or 'discard'",
        )),
    }
}

fn cmvn_mode(preserve: bool) -> Cmvn {
    if preserve {
        Cmvn::Preserve
    } else {
        Cmvn::Clear
    }
}

fn pcm_samples(py: Python<'_>, pcm: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
    match PyUntypedBuffer::get(pcm) {
        Ok(buffer) => {
            if buffer.dimensions() != 1 {
                return Err(PyValueError::new_err("PCM buffer must be one-dimensional"));
            }
            buffer.into_typed::<f32>()?.to_vec(py)
        }
        Err(err) if err.is_instance_of::<PyTypeError>(py) => pcm.extract::<Vec<f32>>(),
        Err(err) => Err(err),
    }
}

fn dialogue_mode(mode: &str) -> PyResult<DialogueMode> {
    match mode {
        "automatic" => Ok(DialogueMode::Automatic),
        "listen" => Ok(DialogueMode::Listen),
        "think" => Ok(DialogueMode::Think),
        "speak" => Ok(DialogueMode::Speak),
        "interrupt" => Ok(DialogueMode::Interrupt),
        _ => Err(PyValueError::new_err("unknown dialogue mode")),
    }
}

#[pyclass(frozen, eq, module = "pyoko")]
#[derive(PartialEq)]
struct Frame(pyoko::Frame);

#[pymethods]
impl Frame {
    fn __repr__(&self) -> String {
        format!(
            "Frame(tick={}, vowels={:?}, voice={:.3}, level={:.3})",
            self.0.tick, self.0.vowels, self.0.voice, self.0.level
        )
    }

    #[new]
    #[pyo3(signature = (*, tick = 0, vowels = [0.0; 5], voice = 0.0, closure = 0.0, accent = 0.0, breath = 0.0, level = 0.0))]
    fn new(
        tick: u64,
        vowels: [f32; 5],
        voice: f32,
        closure: f32,
        accent: f32,
        breath: f32,
        level: f32,
    ) -> Self {
        Self(pyoko::Frame {
            tick,
            vowels,
            voice,
            closure,
            accent,
            breath,
            level,
        })
    }

    #[getter]
    fn tick(&self) -> u64 {
        self.0.tick
    }

    #[getter]
    fn seconds(&self) -> f64 {
        self.0.seconds()
    }

    #[getter]
    fn vowels(&self) -> (f32, f32, f32, f32, f32) {
        let [a, i, u, e, o] = self.0.vowels;
        (a, i, u, e, o)
    }

    #[getter]
    fn voice(&self) -> f32 {
        self.0.voice
    }

    #[getter]
    fn closure(&self) -> f32 {
        self.0.closure
    }

    #[getter]
    fn accent(&self) -> f32 {
        self.0.accent
    }

    #[getter]
    fn breath(&self) -> f32 {
        self.0.breath
    }

    #[getter]
    fn level(&self) -> f32 {
        self.0.level
    }
}

#[pyclass(module = "pyoko")]
struct LipSync(pyoko::LipSync<Estimator>);

#[pymethods]
impl LipSync {
    #[new]
    #[pyo3(signature = (sample_rate, *, frontend = "micro", weights = None, input_gain = 1.0))]
    fn new(
        sample_rate: u32,
        frontend: &str,
        weights: Option<&Bound<'_, PyAny>>,
        input_gain: f32,
    ) -> PyResult<Self> {
        let stream = pyoko::LipSync::with_frontend(sample_rate, load_frontend(frontend, weights)?)
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        stream
            .with_input_gain(input_gain)
            .map(Self)
            .map_err(|err| PyValueError::new_err(err.to_string()))
    }

    #[pyo3(signature = (*, input_gain = None))]
    fn configure(&mut self, input_gain: Option<f32>) -> PyResult<()> {
        if let Some(value) = input_gain {
            self.0
                .set_input_gain(value)
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
        }
        Ok(())
    }

    fn read(&self) -> Frame {
        Frame(self.0.read())
    }

    fn __repr__(&self) -> String {
        format!(
            "LipSync(sample_rate={}, lookahead_ticks={})",
            self.sample_rate(),
            self.lookahead_ticks()
        )
    }

    #[getter]
    fn sample_rate(&self) -> u32 {
        self.0.sample_rate()
    }

    #[getter]
    fn lookahead_ticks(&self) -> usize {
        self.0.lookahead_ticks()
    }

    fn sample(&self, seconds: f64) -> Frame {
        Frame(self.0.sample(seconds))
    }

    fn push(&mut self, py: Python<'_>, pcm: &Bound<'_, PyAny>) -> PyResult<Vec<Frame>> {
        let pcm = pcm_samples(py, pcm)?;
        Ok(py.detach(|| {
            let mut frames = Vec::new();
            self.0.push(&pcm, |frame| frames.push(Frame(frame)));
            frames
        }))
    }

    #[pyo3(signature = (*, flush_mode = "pad"))]
    fn flush(&mut self, py: Python<'_>, flush_mode: &str) -> PyResult<Vec<Frame>> {
        let mode = self::flush_mode(flush_mode)?;
        Ok(py.detach(|| {
            let mut frames = Vec::new();
            self.0.flush(mode, |frame| frames.push(Frame(frame)));
            frames
        }))
    }

    #[pyo3(signature = (*, preserve_cmvn = false))]
    fn reset(&mut self, preserve_cmvn: bool) {
        self.0.reset(cmvn_mode(preserve_cmvn));
    }
}

/// A snapshot of the canonical weights and sprite state.
#[pyclass(frozen, eq, module = "pyoko")]
#[derive(PartialEq)]
struct AnimatorFrame(pyoko::AnimatorFrame);

#[pymethods]
impl AnimatorFrame {
    fn __repr__(&self) -> String {
        format!(
            "AnimatorFrame(tick={}, mouth={:?}, dialogue={:?}, level={:.3})",
            self.tick(),
            self.mouth(),
            self.dialogue(),
            self.level()
        )
    }

    #[getter]
    fn tick(&self) -> u64 {
        self.0.tick
    }

    #[getter]
    fn seconds(&self) -> f64 {
        self.0.seconds()
    }

    #[getter]
    fn level(&self) -> f32 {
        self.0.level
    }

    #[getter]
    fn weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let weights = PyDict::new(py);
        for (name, value) in Parameter::NAMES.into_iter().zip(self.0.values) {
            weights.set_item(name, value)?;
        }
        Ok(weights)
    }

    #[getter]
    fn mouth(&self) -> &'static str {
        match self.0.sprite.mouth {
            Mouth::Closed => "closed",
            Mouth::NeutralOpen => "neutral_open",
            Mouth::A => "a",
            Mouth::I => "i",
            Mouth::U => "u",
            Mouth::E => "e",
            Mouth::O => "o",
        }
    }

    #[getter]
    fn eyes_closed(&self) -> bool {
        self.0.sprite.eyes_closed
    }

    #[getter]
    fn dialogue(&self) -> &'static str {
        match self.0.sprite.dialogue {
            Dialogue::Listening => "listening",
            Dialogue::Thinking => "thinking",
            Dialogue::Speaking => "speaking",
            Dialogue::Recovering => "recovering",
        }
    }
}

#[pyclass(module = "pyoko")]
struct Animator(pyoko::Animator);

#[pymethods]
impl Animator {
    #[new]
    #[pyo3(signature = (*, persona = "balanced", mouth_smoothing = 0.0))]
    fn new(persona: &str, mouth_smoothing: f32) -> PyResult<Self> {
        pyoko::Animator::new(parse_persona(persona)?)
            .with_mouth_smoothing(mouth_smoothing)
            .map(Self)
            .map_err(|err| PyValueError::new_err(err.to_string()))
    }

    #[pyo3(signature = (*, mouth_smoothing = None))]
    fn configure(&mut self, mouth_smoothing: Option<f32>) -> PyResult<()> {
        if let Some(value) = mouth_smoothing {
            self.0
                .set_mouth_smoothing(value)
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
        }
        Ok(())
    }

    fn read(&self) -> AnimatorFrame {
        AnimatorFrame(self.0.read())
    }

    fn step(&mut self, acoustic: &Frame) -> AnimatorFrame {
        AnimatorFrame(self.0.step(acoustic.0))
    }

    fn sample(&self, seconds: f64) -> AnimatorFrame {
        AnimatorFrame(self.0.sample(seconds))
    }

    fn __repr__(&self) -> String {
        let persona = match self.0.persona() {
            Persona::Balanced => "balanced",
            Persona::Lively => "lively",
            Persona::Reserved => "reserved",
        };
        format!(
            "Animator(persona={persona:?}, tick={})",
            self.0.frames().current.tick
        )
    }

    #[pyo3(signature = (mode, *, tick = None))]
    fn set_dialogue(&mut self, mode: &str, tick: Option<u64>) -> PyResult<()> {
        let mode = dialogue_mode(mode)?;
        if let Some(tick) = tick {
            return self
                .0
                .set_dialogue_at(tick, mode)
                .map_err(|err| PyRuntimeError::new_err(err.to_string()));
        }
        self.0.set_dialogue(mode);
        Ok(())
    }

    #[pyo3(signature = (speaking, *, tick = None))]
    fn set_partner_speaking(&mut self, speaking: bool, tick: Option<u64>) -> PyResult<()> {
        if let Some(tick) = tick {
            return self
                .0
                .set_partner_speaking_at(tick, speaking)
                .map_err(|err| PyRuntimeError::new_err(err.to_string()));
        }
        self.0.set_partner_speaking(speaking);
        Ok(())
    }

    #[pyo3(signature = (*, warmth = 0.0, tension = 0.0, surprise = 0.0, tick = None))]
    fn set_emotion(
        &mut self,
        warmth: f32,
        tension: f32,
        surprise: f32,
        tick: Option<u64>,
    ) -> PyResult<()> {
        let emotion = Emotion {
            warmth,
            tension,
            surprise,
        };
        if let Some(tick) = tick {
            self.0
                .set_emotion_at(tick, emotion)
                .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        } else {
            self.0.set_emotion(emotion);
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.0.reset();
    }
}

/// A prepared retargeting profile for a set of destination rig tracks.
#[pyclass(frozen, module = "pyoko")]
struct Profile {
    profile: pyoko::profile::Profile,
    mask: TrackMask,
}

impl Profile {
    fn new(profile: pyoko::profile::Profile, tracks: Option<Vec<String>>) -> PyResult<Self> {
        let mut mask = TrackMask::ALL;
        if let Some(tracks) = tracks {
            mask = TrackMask::NONE;
            for track in &tracks {
                mask = mask.with(match track.as_str() {
                    "mouth" => Track::Mouth,
                    "face" => Track::Face,
                    "body" => Track::Body,
                    _ => return Err(PyValueError::new_err(format!("unknown track {track:?}"))),
                });
            }
        }
        Ok(Self { profile, mask })
    }
}

#[pymethods]
impl Profile {
    fn __repr__(&self) -> String {
        let destinations = self
            .profile
            .mappings()
            .iter()
            .filter(|m| self.mask.contains(m.track))
            .count();
        format!("Profile(destinations={destinations})")
    }

    #[getter]
    fn ids<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let ids: Vec<_> = self
            .profile
            .mappings()
            .iter()
            .filter(|mapping| self.mask.contains(mapping.track))
            .map(|mapping| mapping.id.as_str())
            .collect();
        PyTuple::new(py, ids)
    }

    #[staticmethod]
    #[pyo3(signature = (*, tracks = None))]
    fn live2d(tracks: Option<Vec<String>>) -> PyResult<Self> {
        Self::new(pyoko::profile::Profile::live2d(), tracks)
    }

    #[staticmethod]
    #[pyo3(signature = (*, tracks = None))]
    fn vrm0(tracks: Option<Vec<String>>) -> PyResult<Self> {
        Self::new(pyoko::profile::Profile::vrm0(), tracks)
    }

    #[staticmethod]
    #[pyo3(signature = (*, tracks = None))]
    fn vrm1(tracks: Option<Vec<String>>) -> PyResult<Self> {
        Self::new(pyoko::profile::Profile::vrm1(), tracks)
    }

    #[staticmethod]
    #[pyo3(signature = (json, *, tracks = None))]
    fn from_json(json: &str, tracks: Option<Vec<String>>) -> PyResult<Self> {
        let profile = pyoko::profile::Profile::from_json(json.as_bytes())
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        Self::new(profile, tracks)
    }

    /// Map a frame to destination values in profile order.
    fn map<'py>(&self, py: Python<'py>, frame: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
        let mappings = self.profile.mappings();
        let mut values = vec![0.0; mappings.len()];
        let lip_sync = if let Ok(frame) = frame.cast::<Frame>() {
            self.profile
                .apply(frame.get().0, &mut values)
                .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
            true
        } else if let Ok(frame) = frame.cast::<AnimatorFrame>() {
            self.profile
                .apply_animator(frame.get().0, self.mask, &mut values)
                .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
            false
        } else {
            return Err(PyTypeError::new_err("expected a Frame or AnimatorFrame"));
        };

        let output = PyDict::new(py);
        for (mapping, value) in mappings.iter().zip(values) {
            if self.mask.contains(mapping.track) && (!lip_sync || mapping.track == Track::Mouth) {
                output.set_item(&mapping.id, value)?;
            }
        }
        Ok(output)
    }
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<LipSync>()?;
    module.add_class::<Frame>()?;
    module.add_class::<AnimatorFrame>()?;
    module.add_class::<Animator>()?;
    module.add_class::<Profile>()?;
    Ok(())
}
