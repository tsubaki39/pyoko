//! Shared causal feature extraction and interchangeable acoustic estimators.

use crate::rig::TICK_HZ;
use biquad::{Biquad, Coefficients, DirectForm2Transposed, Q_BUTTERWORTH_F32, ToHertz, Type};
use half::f16;
use realfft::{RealFftPlanner, RealToComplex, num_complex::Complex32};
use std::sync::{Arc, OnceLock};

pub const SAMPLE_RATE: u32 = 16_000;
const WINDOW: usize = 400;
const HOP: usize = 160;
const FFT: usize = 1_024;
const SPECTRUM_BINS: usize = FFT / 2 + 1;
pub const BANDS: usize = 32;
pub const CEPSTRAL_DIMS: usize = 16;
pub const DELTA_CEPSTRAL_DIMS: usize = CEPSTRAL_DIMS;
pub const SCALAR_COUNT: usize = 6;
const SCALAR_START: usize = BANDS + CEPSTRAL_DIMS + DELTA_CEPSTRAL_DIMS;
pub const FEATURE_COUNT: usize = SCALAR_START + SCALAR_COUNT;
pub const TCN_CHANNELS: usize = 192;
pub const TCN_BLOCKS: usize = 5;
pub const TCN_KERNEL: usize = 3;
pub const TCN_DILATIONS: [usize; TCN_BLOCKS] = [1, 2, 4, 8, 16];
pub const OUTPUTS: usize = 9;
pub const MAX_LOOKAHEAD: usize = 8;
pub const DEFAULT_LOOKAHEAD: usize = 3;
const HIGH_BIN_START: usize = 240;
const EMA_ALPHA_SPEECH: f32 = 0.025;
const MEL_MIN_HZ: f32 = 60.0;
const MEL_MAX_HZ: f32 = 7_600.0;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AcousticFrame {
    /// Activation of A, I, U, E and O, in that order.
    pub vowels: [f32; 5],
    pub voice: f32,
    pub closure: f32,
    pub accent: f32,
    pub breath: f32,
}

pub trait Frontend {
    /// Number of future 10 ms feature frames buffered before emitting each frame.
    fn lookahead(&self) -> usize {
        0
    }

    /// Called once per 10 ms with a 25 ms trailing analysis window.
    ///
    /// Features `0..32` are speech-gated EMA-CMVN centered Log-Mel bands (`60–7600 Hz`, 1024-FFT),
    /// `32..48` are orthonormal DCT-II vocal-tract cepstral coefficients (`c1..c16`),
    /// `48..64` are causal cepstral velocity deltas (`0.5 * (c[t] - c[t-2])`),
    /// and `64..70` are `[level, zcr, periodicity, delta_level, high_ratio, drop]`.
    fn infer(&mut self, features: &[f32; FEATURE_COUNT]) -> AcousticFrame;
}

impl Frontend for Box<dyn Frontend + Send + Sync> {
    fn lookahead(&self) -> usize {
        (**self).lookahead()
    }

    fn infer(&mut self, features: &[f32; FEATURE_COUNT]) -> AcousticFrame {
        (**self).infer(features)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("sample rate {0} Hz is outside 8,000–192,000 Hz")]
pub struct SampleRateError(pub u32);

impl SampleRateError {
    pub fn check(sample_rate: u32) -> Result<(), Self> {
        if (8_000..=192_000).contains(&sample_rate) {
            Ok(())
        } else {
            Err(Self(sample_rate))
        }
    }
}

/// Handling of the final incomplete 10 ms audio tick.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "offline", derive(clap::ValueEnum))]
pub enum PartialTick {
    /// Pad the tick to its boundary with silence.
    #[default]
    Pad,
    /// Emit only complete ticks.
    Discard,
}

pub(crate) fn complete_ticks(samples: u64, rate: u32) -> u64 {
    samples * u64::from(TICK_HZ) / u64::from(rate)
}

pub(crate) fn samples_for_tick(tick: u64, rate: u32) -> u64 {
    (tick * u64::from(rate)).div_ceil(u64::from(TICK_HZ))
}

struct SpectralBasis {
    mel_bins: [(usize, usize); BANDS],
    mel_weights: Vec<f32>,
    mel_offsets: [usize; BANDS],
    mel_centers_hz: [f32; BANDS],
    dct: [[f32; BANDS]; CEPSTRAL_DIMS],
}

fn hz_to_mel(hz: f32) -> f32 {
    2_595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0_f32.powf(mel / 2_595.0) - 1.0)
}

fn spectral_basis() -> &'static SpectralBasis {
    static BASIS: OnceLock<SpectralBasis> = OnceLock::new();
    BASIS.get_or_init(|| {
        let min_mel = hz_to_mel(MEL_MIN_HZ);
        let max_mel = hz_to_mel(MEL_MAX_HZ);
        let edges: [usize; BANDS + 2] = std::array::from_fn(|m| {
            let mel = min_mel + (max_mel - min_mel) * m as f32 / (BANDS + 1) as f32;
            let bin = ((FFT + 1) as f32 * mel_to_hz(mel) / SAMPLE_RATE as f32).floor() as usize;
            bin.clamp(1, SPECTRUM_BINS - 1)
        });

        let mut mel_bins = [(0, 0); BANDS];
        let mut mel_offsets = [0; BANDS];
        let mut mel_weights = Vec::with_capacity(512);
        let mut mel_centers_hz = [0.0; BANDS];

        for m in 0..BANDS {
            let f0 = edges[m];
            let f1 = edges[m + 1].max(f0 + 1).min(SPECTRUM_BINS - 1);
            let f2 = edges[m + 2].max(f1 + 1).min(SPECTRUM_BINS);
            mel_bins[m] = (f0, f2);
            mel_offsets[m] = mel_weights.len();
            mel_centers_hz[m] = f1 as f32 * (SAMPLE_RATE as f32 / FFT as f32);

            let start = mel_weights.len();
            let mut sum = 0.0_f32;
            for bin in f0..f2 {
                let w = if bin < f1 {
                    (bin - f0) as f32 / (f1 - f0) as f32
                } else {
                    (f2 - bin) as f32 / (f2 - f1) as f32
                };
                mel_weights.push(w);
                sum += w;
            }
            let inv = 1.0 / sum.max(1e-9);
            for w in &mut mel_weights[start..] {
                *w *= inv;
            }
        }

        let dct = std::array::from_fn(|k| {
            let order = (k + 1) as f32;
            let scale = (2.0 / BANDS as f32).sqrt();
            std::array::from_fn(|n| {
                scale * (std::f32::consts::PI * order * (n as f32 + 0.5) / BANDS as f32).cos()
            })
        });

        SpectralBasis {
            mel_bins,
            mel_weights,
            mel_offsets,
            mel_centers_hz,
            dct,
        }
    })
}

pub struct Acoustic<F> {
    analyzer: PcmAnalyzer,
    frontend: F,
    last_features: [f32; FEATURE_COUNT],
    pushed_frames: usize,
    input_samples: u64,
}

impl<F: Frontend> Acoustic<F> {
    pub fn new(sample_rate: u32, frontend: F) -> Result<Self, SampleRateError> {
        Ok(Self {
            analyzer: PcmAnalyzer::new(sample_rate)?,
            frontend,
            last_features: [0.0; FEATURE_COUNT],
            pushed_frames: 0,
            input_samples: 0,
        })
    }

    pub fn push(&mut self, pcm: &[f32], mut emit: impl FnMut(AcousticFrame)) {
        self.input_samples += pcm.len() as u64;
        let lookahead = self.frontend.lookahead();
        let frontend = &mut self.frontend;
        let last = &mut self.last_features;
        let pushed = &mut self.pushed_frames;
        self.analyzer.push(pcm, |row| {
            *last = *row;
            let frame = frontend.infer(row);
            *pushed += 1;
            if *pushed > lookahead {
                emit(frame);
            }
        });
    }

    pub(crate) fn lookahead_ticks(&self) -> usize {
        self.frontend.lookahead()
    }

    pub(crate) fn input_ticks(&self) -> u64 {
        complete_ticks(self.input_samples, self.analyzer.input_rate)
    }

    pub(crate) fn pad_to_tick(&mut self, extra_ticks: u16, mut emit: impl FnMut(AcousticFrame)) {
        let rate = self.analyzer.input_rate;
        // For rates not divisible by TICK_HZ, a complete tick ends at the next sample.
        let rounded_down = samples_for_tick(self.input_ticks(), rate);
        let ticks = self.input_ticks()
            + u64::from(self.input_samples != rounded_down)
            + u64::from(extra_ticks);
        let mut remaining = samples_for_tick(ticks, rate) - self.input_samples;
        let silence = [0.0; 1024];
        while remaining != 0 {
            let count = remaining.min(silence.len() as u64) as usize;
            self.push(&silence[..count], &mut emit);
            remaining -= count as u64;
        }
    }

    /// Flushes any pending lookahead frames at the end of a stream.
    pub fn flush(&mut self, mut emit: impl FnMut(AcousticFrame)) {
        let lookahead = self.frontend.lookahead();
        if self.pushed_frames == 0 || lookahead == 0 {
            return;
        }
        let tail = self.last_features;
        for _ in 0..lookahead {
            let frame = self.frontend.infer(&tail);
            self.pushed_frames += 1;
            if self.pushed_frames > lookahead {
                emit(frame);
            }
        }
        self.pushed_frames = 0;
    }
}

/// Shared with the offline training extractor so features match bit for bit.
pub struct PcmAnalyzer {
    basis: &'static SpectralBasis,
    input_rate: u32,
    decimate: u32,
    decimate_left: u32,
    phase: u32,
    last: f32,
    filter: Option<DirectForm2Transposed<f32>>,
    samples: [f32; WINDOW],
    head: usize,
    since_tick: usize,
    hann: [f32; WINDOW],
    fft: Arc<dyn RealToComplex<f32>>,
    fft_input: Vec<f32>,
    spectrum: Vec<Complex32>,
    fft_scratch: Vec<Complex32>,
    previous_level: f32,
    recent_level: f32,
    ema_mel: [f32; BANDS],
    var_mel: [f32; BANDS],
    ema_initialized: bool,
    prev_cep: [[f32; CEPSTRAL_DIMS]; 2],
    cep_initialized: bool,
}

impl PcmAnalyzer {
    pub fn new(sample_rate: u32) -> Result<Self, SampleRateError> {
        SampleRateError::check(sample_rate)?;
        let basis = spectral_basis();
        let tau = std::f32::consts::TAU;
        let fft = RealFftPlanner::<f32>::new().plan_fft_forward(FFT);
        let decimate = if sample_rate > SAMPLE_RATE && sample_rate.is_multiple_of(SAMPLE_RATE) {
            sample_rate / SAMPLE_RATE
        } else {
            0
        };
        let filter = (sample_rate > SAMPLE_RATE).then(|| {
            let coeffs = Coefficients::<f32>::from_params(
                Type::LowPass,
                sample_rate.hz(),
                6_400_u32.hz(),
                Q_BUTTERWORTH_F32,
            )
            .expect("sample rate above 16 kHz is above 6.4 kHz Nyquist");
            DirectForm2Transposed::<f32>::new(coeffs)
        });
        Ok(Self {
            basis,
            input_rate: sample_rate,
            decimate,
            decimate_left: decimate,
            phase: 0,
            last: 0.0,
            filter,
            samples: [0.0; WINDOW],
            head: 0,
            since_tick: 0,
            hann: std::array::from_fn(|i| 0.5 - 0.5 * (tau * i as f32 / (WINDOW - 1) as f32).cos()),
            fft_input: fft.make_input_vec(),
            spectrum: fft.make_output_vec(),
            fft_scratch: fft.make_scratch_vec(),
            fft,
            previous_level: 0.0,
            recent_level: 0.0,
            ema_mel: [0.0; BANDS],
            var_mel: [0.5; BANDS],
            ema_initialized: false,
            prev_cep: [[0.0; CEPSTRAL_DIMS]; 2],
            cep_initialized: false,
        })
    }

    pub fn push(&mut self, pcm: &[f32], mut emit: impl FnMut(&[f32; FEATURE_COUNT])) {
        for &input in pcm {
            let mut sample = if input.is_finite() {
                input.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            if self.input_rate == SAMPLE_RATE {
                self.add(sample, &mut emit);
                continue;
            }
            if let Some(filter) = &mut self.filter {
                sample = filter.run(sample);
            }
            if self.decimate != 0 {
                self.decimate_left -= 1;
                if self.decimate_left == 0 {
                    self.decimate_left = self.decimate;
                    self.add(sample, &mut emit);
                }
                continue;
            }
            let mut crossing = self.input_rate - self.phase;
            while crossing <= SAMPLE_RATE {
                let fraction = crossing as f32 / SAMPLE_RATE as f32;
                self.add(self.last + (sample - self.last) * fraction, &mut emit);
                crossing += self.input_rate;
            }
            self.phase += SAMPLE_RATE;
            while self.phase >= self.input_rate {
                self.phase -= self.input_rate;
            }
            self.last = sample;
        }
    }

    fn add(&mut self, sample: f32, emit: &mut impl FnMut(&[f32; FEATURE_COUNT])) {
        self.samples[self.head] = sample;
        self.head += 1;
        if self.head == WINDOW {
            self.head = 0;
        }
        self.since_tick += 1;
        if self.since_tick == HOP {
            self.since_tick = 0;
            emit(&self.measure());
        }
    }

    fn measure(&mut self) -> [f32; FEATURE_COUNT] {
        let mut signal = [0.0_f32; WINDOW];
        let tail = WINDOW - self.head;
        signal[..tail].copy_from_slice(&self.samples[self.head..]);
        signal[tail..].copy_from_slice(&self.samples[..self.head]);
        let mean = signal.iter().sum::<f32>() / WINDOW as f32;
        let centered: [f32; WINDOW] = std::array::from_fn(|i| signal[i] - mean);
        for ((input, &sample), &window) in self.fft_input.iter_mut().zip(&centered).zip(&self.hann)
        {
            *input = sample * window;
        }
        self.fft_input[WINDOW..].fill(0.0);
        self.fft
            .process_with_scratch(
                &mut self.fft_input,
                &mut self.spectrum,
                &mut self.fft_scratch,
            )
            .expect("FFT buffers were created for this plan");

        let mut pwr = [0.0_f32; SPECTRUM_BINS];
        for (dst, bin) in pwr.iter_mut().zip(&self.spectrum) {
            *dst = bin.norm_sqr();
        }
        let total_pwr: f32 = pwr[1..].iter().sum();
        let high_pwr: f32 = pwr[HIGH_BIN_START..].iter().sum();

        let mut mel = [0.0_f32; BANDS];
        for (m, &(start, end)) in self.basis.mel_bins.iter().enumerate() {
            let weights = &self.basis.mel_weights[self.basis.mel_offsets[m]..];
            let mut sum = 0.0_f32;
            for (&p, &w) in pwr[start..end].iter().zip(weights) {
                sum += p * w;
            }
            mel[m] = (sum + 1e-7).ln();
        }
        let mel_mean = mel.iter().sum::<f32>() / BANDS as f32;
        let mel_shape: [f32; BANDS] = std::array::from_fn(|i| mel[i] - mel_mean);

        let rms =
            (centered[WINDOW - HOP..].iter().map(|&s| s * s).sum::<f32>() / HOP as f32).sqrt();
        let level = ((20.0 * rms.max(1e-6).log10() + 68.0) / 60.0).clamp(0.0, 1.0);
        let crosses = centered
            .windows(2)
            .filter(|w| (w[0] > 0.0) != (w[1] > 0.0))
            .count();

        let mut periodicity: f32 = 0.0;
        if level > 0.08 {
            let a: f32 = centered[196..WINDOW]
                .iter()
                .step_by(4)
                .map(|&x| x * x)
                .sum();
            let mut best_sq: f32 = 0.0;
            let mut best_lag: usize = 20;
            for lag in (20..=194).step_by(4) {
                let sq = autocorr_sq(&centered, a, lag);
                if sq > best_sq {
                    best_sq = sq;
                    best_lag = lag;
                }
            }
            for lag in [best_lag.saturating_sub(2), best_lag + 2] {
                if (20..=196).contains(&lag) {
                    best_sq = best_sq.max(autocorr_sq(&centered, a, lag));
                }
            }
            periodicity = best_sq.sqrt();
        }

        self.recent_level = level.max(self.recent_level * 0.96);
        let delta_level = level - self.previous_level;
        let drop = self.recent_level - level;
        self.previous_level = level;

        if level > 0.22 {
            if !self.ema_initialized {
                self.ema_mel = mel_shape;
                self.ema_initialized = true;
            } else {
                for i in 0..BANDS {
                    let diff = mel_shape[i] - self.ema_mel[i];
                    self.ema_mel[i] += EMA_ALPHA_SPEECH * diff;
                    self.var_mel[i] += EMA_ALPHA_SPEECH * (diff * diff - self.var_mel[i]);
                }
            }
        }

        let mut row = [0.0_f32; FEATURE_COUNT];
        for i in 0..BANDS {
            row[i] = if self.ema_initialized {
                ((mel_shape[i] - self.ema_mel[i]) / (self.var_mel[i] + 2e-2).sqrt())
                    .clamp(-4.0, 4.0)
            } else {
                mel_shape[i].clamp(-4.0, 4.0)
            };
        }
        let mut cep = [0.0_f32; CEPSTRAL_DIMS];
        for (k, basis_row) in self.basis.dct.iter().enumerate() {
            let mut acc = 0.0_f32;
            for (&x, &c) in row[..BANDS].iter().zip(basis_row) {
                acc += x * c;
            }
            cep[k] = acc;
            row[BANDS + k] = acc;
        }
        if !self.cep_initialized {
            self.prev_cep = [cep; 2];
            self.cep_initialized = true;
        }
        for (k, (&cur_c, &old_c)) in cep.iter().zip(&self.prev_cep[0]).enumerate() {
            row[BANDS + CEPSTRAL_DIMS + k] = 0.5 * (cur_c - old_c);
        }
        self.prev_cep[0] = self.prev_cep[1];
        self.prev_cep[1] = cep;
        row[SCALAR_START..].copy_from_slice(&[
            level,
            crosses as f32 / (WINDOW - 1) as f32,
            periodicity.clamp(0.0, 1.0),
            delta_level,
            high_pwr / total_pwr.max(1e-9),
            drop,
        ]);
        row
    }
}

/// Analytic formant and transient estimates requiring no trained weights.
#[derive(Clone, Copy, Debug, Default)]
pub struct Dsp;

impl Dsp {
    /// Evaluates normalized 5-vowel formant softmax scores on one 42-D feature frame.
    pub fn vowels(f: &[f32; FEATURE_COUNT]) -> [f32; 5] {
        let centers = &spectral_basis().mel_centers_hz;
        let formants = [
            (750., 1350.),
            (310., 2450.),
            (340., 950.),
            (480., 2050.),
            (520., 1100.),
        ];
        let local_peak = |hz: f32| {
            let mut best: f32 = 0.0;
            for (i, &center) in centers.iter().enumerate().skip(1) {
                let norm = (f[i] * 0.16 + 0.5).clamp(0.0, 1.0);
                let penalty = (center / hz).log2().abs() * 0.65;
                best = best.max(norm - penalty);
            }
            best
        };
        let scores = formants.map(|(first, second)| {
            (8.0 * (0.58 * local_peak(first) + 0.42 * local_peak(second))).exp()
        });
        let total = scores.iter().sum::<f32>();
        scores.map(|v| v / total)
    }

    /// Returns the winning vowel index in `0..5` for one feature frame.
    pub fn vowel_class(f: &[f32; FEATURE_COUNT]) -> u8 {
        Self::vowels(f)
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0, |(i, _)| i as u8)
    }
}

impl Frontend for Dsp {
    fn infer(&mut self, f: &[f32; FEATURE_COUNT]) -> AcousticFrame {
        let scalars = f[SCALAR_START..].try_into().unwrap();
        controls(&scalars, Self::vowels(f), None)
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

struct TcnBlockWeights {
    // [TCN_KERNEL][TCN_CHANNELS][2 * TCN_CHANNELS] flattened for SwiGLU causal TCN inner loop.
    weight: Box<[f32; TCN_KERNEL * TCN_CHANNELS * (2 * TCN_CHANNELS)]>,
    bias: [f32; 2 * TCN_CHANNELS],
}

/// 70-D spectral/cepstral+velocity input, 5 dilated causal SwiGLU-TCN residual blocks + LayerNorm, 9 logits, 30 ms lookahead.
pub struct Micro {
    proj_w: Box<[f32; FEATURE_COUNT * TCN_CHANNELS]>,
    proj_b: [f32; TCN_CHANNELS],
    blocks: [TcnBlockWeights; TCN_BLOCKS],
    ln_w: [f32; TCN_CHANNELS],
    ln_b: [f32; TCN_CHANNELS],
    head_w: Box<[f32; TCN_CHANNELS * OUTPUTS]>,
    head_b: [f32; OUTPUTS],
    lookahead: usize,
    // Ring history for causal dilated convolutions: dilations 1, 2, 4, 8, 16 -> sizes 2, 4, 8, 16, 32.
    hist_b0: [[f32; TCN_CHANNELS]; 2],
    hist_b1: [[f32; TCN_CHANNELS]; 4],
    hist_b2: [[f32; TCN_CHANNELS]; 8],
    hist_b3: [[f32; TCN_CHANNELS]; 16],
    hist_b4: [[f32; TCN_CHANNELS]; 32],
    hist_pos: [usize; TCN_BLOCKS],
    scalar_ring: [[f32; SCALAR_COUNT]; MAX_LOOKAHEAD],
    scalar_pos: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("invalid PYKO acoustic weights")]
pub struct WeightError;

#[cfg(feature = "bundled-weights")]
impl Default for Micro {
    fn default() -> Self {
        Self::from_bytes(include_bytes!("../assets/acoustic.pyk")).expect("valid bundled model")
    }
}

const PROJ_LEN: usize = FEATURE_COUNT * TCN_CHANNELS;
const BLOCK_GATE_CHANNELS: usize = 2 * TCN_CHANNELS;
const BLOCK_TAP_STRIDE: usize = TCN_CHANNELS * BLOCK_GATE_CHANNELS;
const BLOCK_W_LEN: usize = TCN_KERNEL * BLOCK_TAP_STRIDE;
const LN_LEN: usize = 2 * TCN_CHANNELS;
const HEAD_LEN: usize = TCN_CHANNELS * OUTPUTS;
const MODEL_FORMAT_VERSION: u8 = 1;
const WEIGHT_GROUP_SIZE: usize = 32;
const MODEL_HEADER_BYTES: usize = 18;

const fn quantized_matrix_bytes(rows: usize, cols: usize) -> usize {
    let group = if cols < WEIGHT_GROUP_SIZE {
        cols
    } else {
        WEIGHT_GROUP_SIZE
    };
    let total = rows * cols;
    (total / group) * 2 + total
}

const MODEL_PAYLOAD_BYTES: usize = quantized_matrix_bytes(FEATURE_COUNT, TCN_CHANNELS)
    + TCN_CHANNELS * 4
    + TCN_BLOCKS
        * (quantized_matrix_bytes(TCN_KERNEL * TCN_CHANNELS, BLOCK_GATE_CHANNELS)
            + BLOCK_GATE_CHANNELS * 4)
    + LN_LEN * 4
    + quantized_matrix_bytes(TCN_CHANNELS, OUTPUTS)
    + OUTPUTS * 4;

fn take_f32_array<const N: usize>(
    bytes: &[u8],
    cursor: &mut usize,
) -> Result<[f32; N], WeightError> {
    let end = *cursor + N * 4;
    let mut out = [0.0_f32; N];
    for (dst, &raw) in out.iter_mut().zip(bytes[*cursor..end].as_chunks::<4>().0) {
        let value = f32::from_le_bytes(raw);
        if !value.is_finite() || value.abs() > 1_000.0 {
            return Err(WeightError);
        }
        *dst = value;
    }
    *cursor = end;
    Ok(out)
}

fn take_i8_group_matrix<const LEN: usize>(
    bytes: &[u8],
    cursor: &mut usize,
    cols: usize,
) -> Result<Box<[f32; LEN]>, WeightError> {
    let group = cols.min(WEIGHT_GROUP_SIZE);
    let groups = LEN / group;
    let scales_end = *cursor + groups * 2;
    let quants_end = scales_end + LEN;
    let scales = &bytes[*cursor..scales_end];
    let quants = &bytes[scales_end..quants_end];
    *cursor = quants_end;

    let mut out = vec![0.0_f32; LEN];
    for ((dst_chunk, &raw_scale), q_chunk) in out
        .chunks_exact_mut(group)
        .zip(scales.as_chunks::<2>().0)
        .zip(quants.chunks_exact(group))
    {
        let scale = f16::from_le_bytes(raw_scale).to_f32();
        if !scale.is_finite() || scale <= 0.0 || scale > 100.0 {
            return Err(WeightError);
        }
        for (dst, &q) in dst_chunk.iter_mut().zip(q_chunk) {
            *dst = f32::from(q as i8) * scale;
        }
    }
    out.into_boxed_slice().try_into().map_err(|_| WeightError)
}

impl Micro {
    /// Reads a `PYKO` causal SwiGLU-TCN export with versioned header, group-32 `int8` matrices, and `f32` vectors.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, WeightError> {
        let mut expected = [0_u8; 10];
        expected[0..2].copy_from_slice(&(FEATURE_COUNT as u16).to_le_bytes());
        expected[2..4].copy_from_slice(&(TCN_CHANNELS as u16).to_le_bytes());
        expected[4..6].copy_from_slice(&(TCN_BLOCKS as u16).to_le_bytes());
        expected[6..8].copy_from_slice(&(TCN_KERNEL as u16).to_le_bytes());
        expected[8..10].copy_from_slice(&(OUTPUTS as u16).to_le_bytes());

        if bytes.len() != MODEL_HEADER_BYTES + MODEL_PAYLOAD_BYTES
            || &bytes[..4] != b"PYKO"
            || bytes[4] != MODEL_FORMAT_VERSION
            || bytes[5] != WEIGHT_GROUP_SIZE as u8
            || bytes[6..16] != expected
        {
            return Err(WeightError);
        }
        let lookahead = usize::from(u16::from_le_bytes(bytes[16..18].try_into().unwrap()));
        if lookahead > MAX_LOOKAHEAD {
            return Err(WeightError);
        }

        let mut cursor = MODEL_HEADER_BYTES;
        let proj_w: Box<[f32; PROJ_LEN]> = take_i8_group_matrix(bytes, &mut cursor, TCN_CHANNELS)?;
        let proj_b: [f32; TCN_CHANNELS] = take_f32_array(bytes, &mut cursor)?;

        let mut blocks = Vec::with_capacity(TCN_BLOCKS);
        for _ in 0..TCN_BLOCKS {
            let w: Box<[f32; BLOCK_W_LEN]> =
                take_i8_group_matrix(bytes, &mut cursor, BLOCK_GATE_CHANNELS)?;
            let b: [f32; BLOCK_GATE_CHANNELS] = take_f32_array(bytes, &mut cursor)?;
            blocks.push(TcnBlockWeights { weight: w, bias: b });
        }
        let blocks: [TcnBlockWeights; TCN_BLOCKS] = blocks.try_into().map_err(|_| WeightError)?;

        let ln_w: [f32; TCN_CHANNELS] = take_f32_array(bytes, &mut cursor)?;
        let ln_b: [f32; TCN_CHANNELS] = take_f32_array(bytes, &mut cursor)?;
        let head_w: Box<[f32; HEAD_LEN]> = take_i8_group_matrix(bytes, &mut cursor, OUTPUTS)?;
        let head_b: [f32; OUTPUTS] = take_f32_array(bytes, &mut cursor)?;

        Ok(Self {
            proj_w,
            proj_b,
            blocks,
            ln_w,
            ln_b,
            head_w,
            head_b,
            lookahead,
            hist_b0: [[0.0; TCN_CHANNELS]; 2],
            hist_b1: [[0.0; TCN_CHANNELS]; 4],
            hist_b2: [[0.0; TCN_CHANNELS]; 8],
            hist_b3: [[0.0; TCN_CHANNELS]; 16],
            hist_b4: [[0.0; TCN_CHANNELS]; 32],
            hist_pos: [0; TCN_BLOCKS],
            scalar_ring: [[0.0; SCALAR_COUNT]; MAX_LOOKAHEAD],
            scalar_pos: 0,
        })
    }
}

fn eval_tcn_block<const RING: usize>(
    x: &mut [f32; TCN_CHANNELS],
    weights: &TcnBlockWeights,
    ring: &mut [[f32; TCN_CHANNELS]; RING],
    pos: &mut usize,
) {
    let cur = *x;
    let d = RING / 2;
    let older = &ring[*pos];
    let mid = &ring[(*pos + d) % RING];

    let mut out = weights.bias;
    let tap0 = &weights.weight[..BLOCK_TAP_STRIDE];
    let tap1 = &weights.weight[BLOCK_TAP_STRIDE..2 * BLOCK_TAP_STRIDE];
    let tap2 = &weights.weight[2 * BLOCK_TAP_STRIDE..];

    for (tap_src, tap_w) in [(older, tap0), (mid, tap1), (&cur, tap2)] {
        for (i, &val) in tap_src.iter().enumerate() {
            if val != 0.0 {
                let row = &tap_w[i * BLOCK_GATE_CHANNELS..(i + 1) * BLOCK_GATE_CHANNELS];
                for (acc, &w) in out.iter_mut().zip(row) {
                    *acc += val * w;
                }
            }
        }
    }

    ring[*pos] = cur;
    *pos = (*pos + 1) % RING;

    let (u_slice, v_slice) = out.split_at(TCN_CHANNELS);
    for ((dst, &u), &v) in x.iter_mut().zip(u_slice).zip(v_slice) {
        *dst += u * silu(v);
    }
}

impl Frontend for Micro {
    fn lookahead(&self) -> usize {
        self.lookahead
    }

    fn infer(&mut self, f: &[f32; FEATURE_COUNT]) -> AcousticFrame {
        let mut h = self.proj_b;
        for (i, &val) in f.iter().enumerate() {
            if val != 0.0 {
                let row = &self.proj_w[i * TCN_CHANNELS..(i + 1) * TCN_CHANNELS];
                for (acc, &w) in h.iter_mut().zip(row) {
                    *acc += val * w;
                }
            }
        }
        for v in &mut h {
            *v = silu(*v);
        }

        eval_tcn_block(
            &mut h,
            &self.blocks[0],
            &mut self.hist_b0,
            &mut self.hist_pos[0],
        );
        eval_tcn_block(
            &mut h,
            &self.blocks[1],
            &mut self.hist_b1,
            &mut self.hist_pos[1],
        );
        eval_tcn_block(
            &mut h,
            &self.blocks[2],
            &mut self.hist_b2,
            &mut self.hist_pos[2],
        );
        eval_tcn_block(
            &mut h,
            &self.blocks[3],
            &mut self.hist_b3,
            &mut self.hist_pos[3],
        );
        eval_tcn_block(
            &mut h,
            &self.blocks[4],
            &mut self.hist_b4,
            &mut self.hist_pos[4],
        );

        let mean = h.iter().sum::<f32>() / TCN_CHANNELS as f32;
        let var = h
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f32>()
            / TCN_CHANNELS as f32;
        let inv_std = 1.0 / (var + 1e-5_f32).sqrt();
        for ((dst, &g), &b) in h.iter_mut().zip(&self.ln_w).zip(&self.ln_b) {
            *dst = (*dst - mean) * inv_std * g + b;
        }

        let mut logits = self.head_b;
        for (i, &val) in h.iter().enumerate() {
            if val != 0.0 {
                let row = &self.head_w[i * OUTPUTS..(i + 1) * OUTPUTS];
                for (acc, &w) in logits.iter_mut().zip(row) {
                    *acc += val * w;
                }
            }
        }

        let incoming: [f32; SCALAR_COUNT] = f[SCALAR_START..].try_into().unwrap();
        let aligned_scalars = if self.lookahead == 0 {
            incoming
        } else {
            let old = self.scalar_ring[self.scalar_pos];
            self.scalar_ring[self.scalar_pos] = incoming;
            self.scalar_pos = (self.scalar_pos + 1) % self.lookahead;
            old
        };

        let peak = logits[..5]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let scores: [f32; 5] = std::array::from_fn(|i| (logits[i] - peak).exp());
        let total = scores.iter().sum::<f32>();
        let learned = std::array::from_fn(|i| 1.0 / (1.0 + (-logits[i + 5]).exp()));
        controls(&aligned_scalars, scores.map(|v| v / total), Some(learned))
    }
}

#[inline]
fn autocorr_sq(centered: &[f32; WINDOW], a: f32, lag: usize) -> f32 {
    let (mut cross, mut b) = (0.0_f32, 0.0_f32);
    for (&x, &y) in centered[196..WINDOW]
        .iter()
        .step_by(4)
        .zip(centered[196 - lag..WINDOW - lag].iter().step_by(4))
    {
        cross += x * y;
        b += y * y;
    }
    if cross > 0.0 {
        (cross * cross) / (a * b + 1e-16)
    } else {
        0.0
    }
}

fn controls(
    scalars: &[f32; SCALAR_COUNT],
    vowels: [f32; 5],
    learned: Option<[f32; 4]>,
) -> AcousticFrame {
    let [level, crossings, periodicity, delta, high, drop] = *scalars;
    let activity = ((level - 0.14) * 2.4_f32).clamp(0.0, 1.0);
    let heur_voice = activity * (0.35 + 0.65 * periodicity);
    let heur_closure = (3.4_f32 * drop + 2.0 * (-delta).max(0.0) - 0.25).clamp(0.0, 1.0);
    let heur_accent = (activity * (0.45 * periodicity + 1.6 * delta.max(0.0))).clamp(0.0, 1.0);
    let heur_breath = ((crossings + high * 3.0) * (1.0 - periodicity) * 1.8).clamp(0.0, 1.0)
        * activity
        * (1.0 - 0.65 * activity);

    let (voice, closure, accent, breath) = match learned {
        Some([est_closure, est_voice, est_accent, est_breath]) => (
            (est_voice * (0.20 + 0.80 * activity.sqrt())).clamp(0.0, 1.0),
            ((0.90 * est_closure + 0.10 * heur_closure) * (activity + drop).min(1.0))
                .clamp(0.0, 1.0),
            (0.25 * heur_accent + 0.75 * est_accent * activity).clamp(0.0, 1.0),
            (0.25 * heur_breath + 0.75 * est_breath * activity * (1.0 - 0.6 * periodicity))
                .clamp(0.0, 1.0),
        ),
        None => (heur_voice, heur_closure, heur_accent, heur_breath),
    };

    let vowel_gain =
        (0.35 * voice + 0.65 * voice * periodicity.sqrt()).clamp(0.0, 1.0) * (1.0 - 0.8 * closure);
    AcousticFrame {
        vowels: vowels.map(|v| v * vowel_gain),
        voice,
        closure,
        accent,
        breath,
    }
}
