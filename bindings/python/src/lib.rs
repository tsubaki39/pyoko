//! Python bindings for the pyoko engine and character retargeting profiles.

use pyo3::{
    buffer::PyUntypedBuffer,
    exceptions::{PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
    types::PyDict,
};
use pyoko::{
    Dialogue, DialogueEvent, Dsp, Emotion, Frontend, Micro, Mouth, Parameter, PartialTick, Persona,
    profile::{Track, TrackMask},
};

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
struct Engine(pyoko::Engine<Box<dyn Frontend + Send + Sync>>);

impl Engine {
    fn schedule_event(&mut self, event: DialogueEvent, tick: Option<u64>) -> PyResult<()> {
        match tick {
            Some(tick) => self.0.event_at(tick, event),
            None => self.0.event(event),
        }
        .map_err(|err| PyRuntimeError::new_err(err.to_string()))
    }
}

#[pymethods]
impl Engine {
    #[new]
    #[pyo3(signature = (sample_rate, *, frontend = "micro", persona = "balanced", weights = None))]
    fn new(
        sample_rate: u32,
        frontend: &str,
        persona: &str,
        weights: Option<&[u8]>,
    ) -> PyResult<Self> {
        let persona = match persona {
            "balanced" => Persona::Balanced,
            "lively" => Persona::Lively,
            "reserved" => Persona::Reserved,
            _ => return Err(PyValueError::new_err("unknown persona")),
        };
        let frontend: Box<dyn Frontend + Send + Sync> = match frontend {
            "micro" => Box::new(match weights {
                Some(weights) => Micro::from_bytes(weights)
                    .map_err(|err| PyValueError::new_err(err.to_string()))?,
                None => Micro::default(),
            }),
            "dsp" => Box::new(Dsp),
            _ => return Err(PyValueError::new_err("unknown frontend")),
        };
        pyoko::Engine::with_frontend(sample_rate, frontend, persona)
            .map(Self)
            .map_err(|err| PyValueError::new_err(err.to_string()))
    }

    /// Analyze PCM and return newly emitted frames.
    fn push(&mut self, py: Python<'_>, pcm: &Bound<'_, PyAny>) -> PyResult<Vec<Frame>> {
        let pcm = match PyUntypedBuffer::get(pcm) {
            Ok(buffer) => {
                if buffer.dimensions() != 1 {
                    return Err(PyValueError::new_err("PCM buffer must be one-dimensional"));
                }
                buffer.into_typed::<f32>()?.to_vec(py)?
            }
            Err(err) if err.is_instance_of::<PyTypeError>(py) => pcm.extract::<Vec<f32>>()?,
            Err(err) => return Err(err),
        };
        py.detach(|| {
            let mut frames = Vec::new();
            self.0
                .push(&pcm, |frame| frames.push(Frame(frame)))
                .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
            Ok(frames)
        })
    }

    /// Drain lookahead for complete ticks while keeping the stream open.
    fn flush(&mut self, py: Python<'_>) -> Vec<Frame> {
        py.detach(|| {
            let mut frames = Vec::new();
            self.0.flush(|frame| frames.push(Frame(frame)));
            frames
        })
    }

    /// End the stream and return the remaining frames.
    #[pyo3(signature = (*, partial_tick = "pad"))]
    fn finish(&mut self, py: Python<'_>, partial_tick: &str) -> PyResult<Vec<Frame>> {
        let partial_tick = match partial_tick {
            "pad" => PartialTick::Pad,
            "discard" => PartialTick::Discard,
            _ => {
                return Err(PyValueError::new_err(
                    "partial_tick must be 'pad' or 'discard'",
                ));
            }
        };
        Ok(py.detach(|| {
            let mut frames = Vec::new();
            self.0
                .finish(partial_tick, |frame| frames.push(Frame(frame)));
            frames
        }))
    }

    /// Interpolate continuous weights between the two latest frames.
    fn sample(&self, seconds: f64) -> Frame {
        Frame(self.0.frames().sample(seconds))
    }

    #[pyo3(signature = (mode, *, tick = None))]
    fn set_dialogue(&mut self, mode: &str, tick: Option<u64>) -> PyResult<()> {
        let event = match mode {
            "automatic" => DialogueEvent::Automatic,
            "listen" => DialogueEvent::Listen,
            "think" => DialogueEvent::Think,
            "speak" => DialogueEvent::Speak,
            "interrupt" => DialogueEvent::Interrupt,
            _ => return Err(PyValueError::new_err("unknown dialogue mode")),
        };
        self.schedule_event(event, tick)
    }

    #[pyo3(signature = (speaking, *, tick = None))]
    fn set_partner_speaking(&mut self, speaking: bool, tick: Option<u64>) -> PyResult<()> {
        let event = if speaking {
            DialogueEvent::PartnerStarted
        } else {
            DialogueEvent::PartnerStopped
        };
        self.schedule_event(event, tick)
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
    fn map<'py>(&self, py: Python<'py>, frame: &Frame) -> PyResult<Bound<'py, PyDict>> {
        let mappings = self.profile.mappings();
        let mut values = vec![0.0; mappings.len()];
        self.profile.apply(frame.0, self.mask, &mut values);

        let output = PyDict::new(py);
        for (mapping, value) in mappings.iter().zip(values) {
            if self.mask.contains(mapping.track) {
                output.set_item(&mapping.id, value)?;
            }
        }
        Ok(output)
    }
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Engine>()?;
    module.add_class::<Frame>()?;
    module.add_class::<Profile>()?;
    Ok(())
}
