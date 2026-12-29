use crate::audio::{BANDS, HOP, RATE};
use crate::{Error, Stream};
use paperhako::gguf::{Value, Weight};
use paperhako::nn::{CausalConv1dState, Conv1d, Norm, Window};
use paperhako::{Activation, Error as InferenceError, Gguf, Linear, PackedMatrix, Result};
use std::{fmt, sync::Arc};

const OUTPUTS: usize = 8;

/// Immutable TonePrism weights. Clones and streams share the same packed matrices.
///
/// Load once outside the audio callback. A stream owns a reference to its model,
/// so the original model handle and the GGUF input buffer can both be dropped.
#[derive(Clone)]
pub struct Model(Arc<Network>);

impl fmt::Debug for Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Model")
            .field("width", &self.0.input.bias.len())
            .field("blocks", &self.0.blocks.len())
            .field("lookahead", &self.lookahead())
            .finish_non_exhaustive()
    }
}

impl Model {
    /// Loads TonePrism v1 from a GGUF byte slice.
    ///
    /// Quantized matrices stay in their encoded form. This function validates
    /// the model and copies the weights, so keep it off the real-time thread.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Model`] for invalid metadata, incompatible layers or
    /// invalid tensor values.
    pub fn from_gguf(bytes: &[u8]) -> std::result::Result<Self, Error> {
        let file = Gguf::parse(bytes)?;
        Ok(Self(Arc::new(Network::load(&file)?)))
    }

    /// Returns a shared copy of the model included with the `bundled` feature.
    ///
    /// The first call loads the weights. Later calls only clone a reference.
    #[cfg(feature = "bundled")]
    #[must_use]
    pub fn bundled() -> Self {
        static MODEL: std::sync::LazyLock<Model> = std::sync::LazyLock::new(|| {
            Model::from_gguf(include_bytes!("../assets/toneprism.gguf"))
                .expect("invalid bundled TonePrism model")
        });
        MODEL.clone()
    }

    /// Future audio required for each output, in 10 ms ticks.
    #[must_use]
    pub fn lookahead(&self) -> usize {
        self.0.lookahead
    }

    /// Opens an independent mono stream at `sample_rate` Hz (8,000–192,000).
    ///
    /// Allocates the resampler, convolution history and all inference scratch space.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SampleRate`] for an unsupported rate, or [`Error::Model`]
    /// if the inference state cannot be created.
    pub fn stream(&self, sample_rate: u32) -> std::result::Result<Stream, Error> {
        Stream::new(self, sample_rate)
    }
}

struct Network {
    input: Affine,
    blocks: Vec<Block>,
    norm: Affine,
    output: Affine,
    lookahead: usize,
}

struct Block {
    norm: Affine,
    conv: Affine,
    window: Window<1>,
}

impl Block {
    fn layer(&self) -> Result<Conv1d<'_>> {
        Conv1d::new(
            self.conv.linear()?.with_activation(Activation::Silu),
            self.window,
        )
    }
}

struct Affine {
    weight: PackedMatrix,
    bias: Vec<f32>,
}

impl Affine {
    fn load(file: &Gguf<'_>, name: &str, shape: &[usize]) -> Result<Self> {
        let weight = checked(file, &format!("{name}.weight"), shape)?;
        let mut bias = vec![0.0; shape[0]];
        checked(file, &format!("{name}.bias"), &[shape[0]])?.copy_to(&mut bias)?;
        Ok(Self {
            weight: weight.to_packed()?,
            bias,
        })
    }

    fn linear(&self) -> Result<Linear<'_>> {
        Linear::new(&self.weight).with_bias(&self.bias)
    }

    fn norm(&self) -> Result<Norm<'_>> {
        Norm::layer_matrix(&self.weight, 1e-5)?.with_bias(&self.bias)
    }
}

// Verify a row at a time so validation never allocates a dense copy of the model.
fn checked<'a>(file: &Gguf<'a>, name: &str, shape: &[usize]) -> Result<Weight<'a>> {
    let weight = file.weight(name)?;
    if weight.shape().dims() != shape || (shape.len() == 1 && weight.dtype().is_quantized()) {
        return Err(InferenceError::Shape);
    }
    let matrix = weight.as_matrix();
    let mut row = vec![0.0; matrix.cols()];
    for i in 0..matrix.rows() {
        matrix.copy_row_to(i, &mut row)?;
        if !row.iter().all(|x| x.abs() <= 1e4) {
            return Err(InferenceError::Format("invalid TonePrism tensor values"));
        }
    }
    Ok(weight)
}

impl Network {
    fn load(file: &Gguf<'_>) -> Result<Self> {
        let number = |key| file.value(key).and_then(Value::as_usize);
        if file.value("general.architecture").and_then(Value::as_str) != Some("toneprism")
            || number("toneprism.version") != Some(1)
            || number("toneprism.sample_rate") != Some(RATE as usize)
            || number("toneprism.hop_length") != Some(HOP)
        {
            return Err(InferenceError::Format("expected TonePrism v1"));
        }
        let lookahead = number("toneprism.lookahead")
            .filter(|&n| n <= 8)
            .ok_or(InferenceError::Format("invalid lookahead"))?;
        let dilations = file
            .value("toneprism.dilations")
            .and_then(Value::as_array)
            .filter(|values| (1..=16).contains(&values.len()))
            .ok_or(InferenceError::Format("invalid convolution count"))?;
        let width = file.weight("input.weight")?.as_matrix().rows();
        if width > 512 {
            return Err(InferenceError::Format("invalid hidden width"));
        }
        let input = Affine::load(file, "input", &[width, BANDS])?;
        let mut blocks = Vec::with_capacity(dilations.len());
        for (i, value) in dilations.into_iter().enumerate() {
            let d = value
                .as_usize()
                .filter(|&d| (1..=64).contains(&d))
                .ok_or(InferenceError::Format("invalid dilation"))?;
            blocks.push(Block {
                norm: Affine::load(file, &format!("blocks.{i}.norm"), &[width])?,
                conv: Affine::load(file, &format!("blocks.{i}.conv"), &[width, 3 * width])?,
                window: Window::new([3]).with_dilation([d]).causal()?,
            });
        }
        Ok(Self {
            input,
            blocks,
            lookahead,
            norm: Affine::load(file, "norm", &[width])?,
            output: Affine::load(file, "output", &[OUTPUTS, width])?,
        })
    }
}

pub(crate) struct State {
    model: Model,
    warmup: usize,
    quiet: usize,
    history: Vec<CausalConv1dState>,
    hidden: Vec<f32>,
    normalized: Vec<f32>,
    residual: Vec<f32>,
}

impl State {
    pub fn new(model: &Model) -> Result<Self> {
        let width = model.0.input.bias.len();
        let history = model
            .0
            .blocks
            .iter()
            .map(|b| b.layer()?.stream_state())
            .collect::<Result<_>>()?;
        Ok(Self {
            model: model.clone(),
            warmup: model.lookahead(),
            quiet: model.lookahead() + 1,
            history,
            hidden: vec![0.0; width],
            normalized: vec![0.0; width],
            residual: vec![0.0; width],
        })
    }

    pub fn lookahead(&self) -> usize {
        self.model.lookahead()
    }

    pub fn reset(&mut self) {
        self.warmup = self.lookahead();
        self.quiet = self.lookahead() + 1;
        for state in &mut self.history {
            state.reset();
        }
    }

    pub fn infer(&mut self, mel: Option<[f32; BANDS]>) -> Result<Option<[f32; OUTPUTS]>> {
        // Drain the last speech predictions once, then skip inference during silence.
        let mel = match mel {
            Some(mel) => {
                self.quiet = 0;
                mel
            }
            None if self.quiet < self.lookahead() => {
                self.quiet += 1;
                [1e-10_f32.ln(); BANDS]
            }
            None => {
                if self.quiet == self.lookahead() {
                    self.reset();
                }
                return Ok(None);
            }
        };
        let net = &self.model.0;
        let peak = mel.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let features = mel.map(|x| (x + 7.0 - 0.5 * peak) * 0.25);
        net.input
            .linear()?
            .forward_into(&features, &mut self.hidden)?;
        for (block, state) in net.blocks.iter().zip(&mut self.history) {
            block
                .norm
                .norm()?
                .forward_into(&self.hidden, &mut self.normalized)?;
            state.push(block.layer()?, &self.normalized, &mut self.residual)?;
            for (x, r) in self.hidden.iter_mut().zip(&self.residual) {
                *x += r;
            }
        }
        // The first outputs after a reset have no training targets. In a live
        // stream the audio clock keeps running through this silent prefix.
        if self.warmup > 0 {
            self.warmup -= 1;
            return Ok(None);
        }
        net.norm.norm()?.apply(&mut self.hidden)?;
        let mut scores = [0.0; OUTPUTS];
        net.output
            .linear()?
            .forward_into(&self.hidden, &mut scores)?;
        paperhako::ops::softmax(&mut scores[..5], 5)?;
        Activation::Sigmoid.apply(&mut scores[5..]);
        Ok(Some(scores))
    }
}
