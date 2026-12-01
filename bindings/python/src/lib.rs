//! Python bindings for the pyoko engine and character retargeting profiles.

use pyo3::{
    buffer::PyUntypedBuffer,
    exceptions::{PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
    types::PyDict,
};
use pyoko::{
    Cmvn, Dialogue, DialogueEvent, Emotion, Mouth, Parameter, PartialTick, Persona,
    frontend::{Dsp, Frontend, Micro},
    profile::{Track, TrackMask},
};

type Estimator = Box<dyn Frontend + Send + Sync>;

fn load_frontend(frontend: &str, weights: Option<&[u8]>) -> PyResult<Estimator> {
    match (frontend, weights) {
        ("micro", Some(weights)) => Micro::from_bytes(weights)
            .map(|micro| Box::new(micro) as Estimator)
            .map_err(|err| PyValueError::new_err(err.to_string())),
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

fn partial_tick(value: &str) -> PyResult<PartialTick> {
    match value {
        "keep" => Ok(PartialTick::Keep),
        "pad" => Ok(PartialTick::Pad),
        "discard" => Ok(PartialTick::Discard),
        _ => Err(PyValueError::new_err(
            "partial_tick must be 'keep', 'pad' or 'discard'",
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

fn dialogue_event(mode: &str) -> PyResult<DialogueEvent> {
    match mode {
        "automatic" => Ok(DialogueEvent::Automatic),
        "listen" => Ok(DialogueEvent::Listen),
        "think" => Ok(DialogueEvent::Think),
        "speak" => Ok(DialogueEvent::Speak),
        "interrupt" => Ok(DialogueEvent::Interrupt),
        _ => Err(PyValueError::new_err("unknown dialogue mode")),
    }
}

fn partner_event(speaking: bool) -> DialogueEvent {
    if speaking {
        DialogueEvent::PartnerStarted
    } else {
        DialogueEvent::PartnerStopped
    }
}

#[pyclass(frozen, module = "pyoko")]
struct LipSyncFrame(pyoko::LipSyncFrame);

#[pymethods]
impl LipSyncFrame {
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
        Self(pyoko::LipSyncFrame {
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
    #[pyo3(signature = (sample_rate, *, frontend = "micro", weights = None))]
    fn new(sample_rate: u32, frontend: &str, weights: Option<&[u8]>) -> PyResult<Self> {
        pyoko::LipSync::with_frontend(sample_rate, load_frontend(frontend, weights)?)
            .map(Self)
            .map_err(|err| PyValueError::new_err(err.to_string()))
    }

    #[getter]
    fn lookahead_ticks(&self) -> usize {
        self.0.lookahead_ticks()
    }

    fn sample(&self, seconds: f64) -> LipSyncFrame {
        LipSyncFrame(self.0.sample(seconds))
    }

    fn push(&mut self, py: Python<'_>, pcm: &Bound<'_, PyAny>) -> PyResult<Vec<LipSyncFrame>> {
        let pcm = pcm_samples(py, pcm)?;
        Ok(py.detach(|| {
            let mut frames = Vec::new();
            self.0.push(&pcm, |frame| frames.push(LipSyncFrame(frame)));
            frames
        }))
    }

    #[pyo3(signature = (*, partial_tick = "keep"))]
    fn flush(&mut self, py: Python<'_>, partial_tick: &str) -> PyResult<Vec<LipSyncFrame>> {
        let partial = self::partial_tick(partial_tick)?;
        Ok(py.detach(|| {
            let mut frames = Vec::new();
            self.0
                .flush(partial, |frame| frames.push(LipSyncFrame(frame)));
            frames
        }))
    }

    #[pyo3(signature = (*, preserve_cmvn = false))]
    fn reset(&mut self, preserve_cmvn: bool) {
        self.0.reset(cmvn_mode(preserve_cmvn));
    }
}

/// A snapshot of the canonical weights and sprite state.
#[pyclass(frozen, module = "pyoko")]
struct Frame(pyoko::Frame);

#[pymethods]
impl Frame {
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

/// Streaming analysis of mono PCM with 100 Hz output.
#[pyclass(module = "pyoko")]
struct Character(pyoko::Character<Estimator>);

impl Character {
    fn schedule_event(&mut self, event: DialogueEvent, tick: Option<u64>) -> PyResult<()> {
        match tick {
            Some(tick) => self.0.event_at(tick, event),
            None => self.0.event(event),
        }
        .map_err(|err| PyRuntimeError::new_err(err.to_string()))
    }
}

#[pymethods]
impl Character {
    #[new]
    #[pyo3(signature = (sample_rate, *, frontend = "micro", persona = "balanced", weights = None))]
    fn new(
        sample_rate: u32,
        frontend: &str,
        persona: &str,
        weights: Option<&[u8]>,
    ) -> PyResult<Self> {
        let persona = parse_persona(persona)?;
        let frontend = load_frontend(frontend, weights)?;
        pyoko::Character::with_frontend(sample_rate, frontend, persona)
            .map(Self)
            .map_err(|err| PyValueError::new_err(err.to_string()))
    }

    /// Analyze PCM and return newly emitted frames.
    fn push(&mut self, py: Python<'_>, pcm: &Bound<'_, PyAny>) -> PyResult<Vec<Frame>> {
        let pcm = pcm_samples(py, pcm)?;
        Ok(py.detach(|| {
            let mut frames = Vec::new();
            self.0.push(&pcm, |frame| frames.push(Frame(frame)));
            frames
        }))
    }

    #[getter]
    fn lookahead_ticks(&self) -> usize {
        self.0.lookahead_ticks()
    }

    /// Drain lookahead while keeping the stream reusable.
    #[pyo3(signature = (*, partial_tick = "keep"))]
    fn flush(&mut self, py: Python<'_>, partial_tick: &str) -> PyResult<Vec<Frame>> {
        let partial = self::partial_tick(partial_tick)?;
        Ok(py.detach(|| {
            let mut frames = Vec::new();
            self.0.flush(partial, |frame| frames.push(Frame(frame)));
            frames
        }))
    }

    #[pyo3(signature = (*, preserve_cmvn = false))]
    fn reset(&mut self, preserve_cmvn: bool) {
        self.0.reset(cmvn_mode(preserve_cmvn));
    }

    /// Interpolate continuous weights between the two latest frames.
    fn sample(&self, seconds: f64) -> Frame {
        Frame(self.0.frames().sample(seconds))
    }

    #[pyo3(signature = (mode, *, tick = None))]
    fn set_dialogue(&mut self, mode: &str, tick: Option<u64>) -> PyResult<()> {
        self.schedule_event(dialogue_event(mode)?, tick)
    }

    #[pyo3(signature = (speaking, *, tick = None))]
    fn set_partner_speaking(&mut self, speaking: bool, tick: Option<u64>) -> PyResult<()> {
        self.schedule_event(partner_event(speaking), tick)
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
        match tick {
            Some(tick) => self.0.set_emotion_at(tick, emotion),
            None => self.0.set_emotion(emotion),
        }
        .map_err(|err| PyRuntimeError::new_err(err.to_string()))
    }
}

#[pyclass(module = "pyoko")]
struct Animator(pyoko::Animator);

#[pymethods]
impl Animator {
    #[new]
    #[pyo3(signature = (*, persona = "balanced"))]
    fn new(persona: &str) -> PyResult<Self> {
        Ok(Self(pyoko::Animator::new(parse_persona(persona)?)))
    }

    fn step(&mut self, acoustic: &LipSyncFrame) -> Frame {
        Frame(self.0.step(acoustic.0))
    }

    fn sample(&self, seconds: f64) -> Frame {
        Frame(self.0.frames().sample(seconds))
    }

    fn set_dialogue(&mut self, mode: &str) -> PyResult<()> {
        self.0.event(dialogue_event(mode)?);
        Ok(())
    }

    fn set_partner_speaking(&mut self, speaking: bool) {
        self.0.event(partner_event(speaking));
    }

    #[pyo3(signature = (*, warmth = 0.0, tension = 0.0, surprise = 0.0))]
    fn set_emotion(&mut self, warmth: f32, tension: f32, surprise: f32) {
        self.0.set_emotion(Emotion {
            warmth,
            tension,
            surprise,
        });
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
        let lip_sync = if let Ok(frame) = frame.cast::<LipSyncFrame>() {
            self.profile
                .apply_lip_sync(frame.get().0, self.mask, &mut values);
            true
        } else if let Ok(frame) = frame.cast::<Frame>() {
            self.profile.apply(frame.get().0, self.mask, &mut values);
            false
        } else {
            return Err(PyTypeError::new_err("expected a Frame or LipSyncFrame"));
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
    module.add_class::<LipSyncFrame>()?;
    module.add_class::<Character>()?;
    module.add_class::<Frame>()?;
    module.add_class::<Animator>()?;
    module.add_class::<Profile>()?;
    Ok(())
}
