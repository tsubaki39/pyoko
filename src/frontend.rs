//! Shared causal feature extraction and interchangeable acoustic estimators.

use biquad::{Biquad, Coefficients, DirectForm2Transposed, Q_BUTTERWORTH_F32, ToHertz, Type};
use realfft::{RealFftPlanner, RealToComplex, num_complex::Complex32};
use std::sync::Arc;

pub const SAMPLE_RATE: u32 = 16_000;
const WINDOW: usize = 400;
const HOP: usize = 160;
const FFT: usize = 512;
const BANDS: usize = 24;
pub const FEATURE_COUNT: usize = 30;
const STRIDED_LAGS: [usize; 5] = [6, 4, 2, 1, 0];
const CONTEXT: usize = STRIDED_LAGS.len();
const MAX_LAG: usize = 6;
pub const INPUT_COUNT: usize = FEATURE_COUNT * CONTEXT;
const INPUTS: usize = INPUT_COUNT;
const HIDDEN1: usize = 96;
const HIDDEN2: usize = 48;
const OUTPUTS: usize = 8;
const WEIGHT_COUNT: usize =
    INPUTS * HIDDEN1 + HIDDEN1 + HIDDEN1 * HIDDEN2 + HIDDEN2 + HIDDEN2 * OUTPUTS + OUTPUTS;
const EMA_ALPHA_ACTIVE: f32 = 0.015;
const EMA_ALPHA_IDLE: f32 = 0.001;
const LOG10_2_DIV_6: f32 = std::f32::consts::LOG10_2 / 6.0;
/// Band boundaries as indices of a 512-point FFT at 16 kHz. Upper edges are exclusive.
pub const SPECTRUM_BIN_EDGES: [usize; BANDS + 1] = [
    1, 4, 6, 8, 10, 12, 14, 16, 19, 22, 26, 31, 37, 44, 51, 59, 68, 78, 90, 104, 120, 140, 162,
    194, 257,
];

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
    /// Called exactly once per 10 ms, with a 25 ms trailing analysis window.
    ///
    /// Features 0–23 are band powers relative to the strongest band, mapped
    /// from -60–0 dB onto [0, 1]. The final six values are normalized RMS level,
    /// zero crossing rate, periodicity, signed change in level since the last
    /// tick, high-band energy share, and the drop from the recent peak level.
    fn infer(&mut self, features: &[f32; FEATURE_COUNT]) -> AcousticFrame;
}

impl Frontend for Box<dyn Frontend + Send + Sync> {
    fn infer(&mut self, features: &[f32; FEATURE_COUNT]) -> AcousticFrame {
        (**self).infer(features)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("sample rate {0} Hz is outside 8,000–192,000 Hz")]
pub struct SampleRateError(pub u32);

pub struct Acoustic<F> {
    analyzer: PcmAnalyzer,
    frontend: F,
}

impl<F: Frontend> Acoustic<F> {
    pub fn new(sample_rate: u32, frontend: F) -> Result<Self, SampleRateError> {
        Ok(Self {
            analyzer: PcmAnalyzer::new(sample_rate)?,
            frontend,
        })
    }

    pub fn push(&mut self, pcm: &[f32], mut emit: impl FnMut(AcousticFrame)) {
        let frontend = &mut self.frontend;
        self.analyzer.push(pcm, |row| emit(frontend.infer(row)));
    }
}

/// Shared with the offline training extractor so features match bit for bit.
pub struct PcmAnalyzer {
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
}

impl PcmAnalyzer {
    pub fn new(sample_rate: u32) -> Result<Self, SampleRateError> {
        if !(8_000..=192_000).contains(&sample_rate) {
            return Err(SampleRateError(sample_rate));
        }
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
        for ((input, &sample), &window) in self.fft_input.iter_mut().zip(&centered).zip(&self.hann) {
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
        let mut band_power = [0.0; BANDS];
        for (i, bins) in SPECTRUM_BIN_EDGES.windows(2).enumerate() {
            let chunk = &self.spectrum[bins[0]..bins[1]];
            band_power[i] =
                chunk.iter().map(|bin| bin.norm_sqr()).sum::<f32>() / chunk.len() as f32;
        }
        let peak = band_power.iter().copied().fold(1e-9, f32::max);
        let total = band_power.iter().sum::<f32>();
        let rms = (centered[WINDOW - HOP..]
            .iter()
            .map(|&s| s * s)
            .sum::<f32>()
            / HOP as f32)
            .sqrt();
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
            let mut best_lag: usize = 26;
            for lag in (26..=194).step_by(4) {
                let sq = autocorr_sq(&centered, a, lag);
                if sq > best_sq {
                    best_sq = sq;
                    best_lag = lag;
                }
            }
            for lag in [best_lag.saturating_sub(2), best_lag + 2] {
                if (26..=196).contains(&lag) {
                    best_sq = best_sq.max(autocorr_sq(&centered, a, lag));
                }
            }
            periodicity = best_sq.sqrt();
        }
        self.recent_level = level.max(self.recent_level * 0.96);
        let inv_peak = 1.0 / peak;
        let mut row = [0.0; FEATURE_COUNT];
        for (i, &power) in band_power.iter().enumerate() {
            row[i] = ((power * inv_peak).max(1e-6).log2() * LOG10_2_DIV_6 + 1.0).clamp(0.0, 1.0);
        }
        row[BANDS..].copy_from_slice(&[
            level,
            crosses as f32 / (WINDOW - 1) as f32,
            periodicity.clamp(0.0, 1.0),
            level - self.previous_level,
            band_power[19..].iter().sum::<f32>() / total.max(1e-9),
            self.recent_level - level,
        ]);
        self.previous_level = level;
        row
    }
}

/// Analytic formant and transient estimates requiring no trained weights.
#[derive(Clone, Copy, Debug, Default)]
pub struct Dsp;

impl Dsp {
    /// Evaluates normalized 5-vowel formant softmax scores on one feature frame.
    pub fn vowels(f: &[f32; FEATURE_COUNT]) -> [f32; 5] {
        // Broad formant bands in Hz for Japanese and Mandarin viseme groups.
        let formants = [
            (750., 1350.),
            (310., 2450.),
            (340., 950.),
            (480., 2050.),
            (520., 1100.),
        ];
        let local_peak = |hz: f32| {
            let mut best: f32 = 0.0;
            for (i, bins) in SPECTRUM_BIN_EDGES.windows(2).enumerate().skip(3) {
                let center = 31.25 * ((bins[0] * bins[1]) as f32).sqrt();
                let penalty = (center / hz).log2().abs() * 0.67;
                best = best.max(f[i] - penalty);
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
        controls(f, Self::vowels(f), None)
    }
}

/// Causal utterance-level EMA-CMVN state paired with strided context `[t-6, t-4, t-2, t-1, t]`.
#[derive(Clone, Debug)]
pub struct CausalContext {
    history: [[f32; FEATURE_COUNT]; MAX_LAG],
    ema: [f32; BANDS],
    var: [f32; BANDS],
    ema_initialized: bool,
}

impl Default for CausalContext {
    fn default() -> Self {
        Self {
            history: [[0.0; FEATURE_COUNT]; MAX_LAG],
            ema: [0.0; BANDS],
            var: [0.02; BANDS],
            ema_initialized: false,
        }
    }
}

impl CausalContext {
    /// Applies causal speech-gated EMA mean and variance normalization to one frame.
    pub fn normalize(&mut self, f: &[f32; FEATURE_COUNT]) -> [f32; FEATURE_COUNT] {
        let mut current = [0.0_f32; FEATURE_COUNT];
        if !self.ema_initialized {
            self.ema.copy_from_slice(&f[..BANDS]);
            self.ema_initialized = true;
        } else {
            let alpha = if f[BANDS] > 0.25 {
                EMA_ALPHA_ACTIVE
            } else {
                EMA_ALPHA_IDLE
            };
            for i in 0..BANDS {
                let diff = f[i] - self.ema[i];
                self.ema[i] += alpha * diff;
                self.var[i] += alpha * (diff * diff - self.var[i]);
                current[i] =
                    ((f[i] - self.ema[i]) / (self.var[i] + 2e-3).sqrt()).clamp(-4.0, 4.0);
            }
        }
        current[BANDS..].copy_from_slice(&f[BANDS..]);
        current
    }

    /// Returns the strided lags `[t-6, t-4, t-2, t-1, t]` for a normalized `current` frame.
    pub fn window<'a>(
        &'a self,
        current: &'a [f32; FEATURE_COUNT],
    ) -> [&'a [f32; FEATURE_COUNT]; CONTEXT] {
        [
            &self.history[0],
            &self.history[2],
            &self.history[4],
            &self.history[5],
            current,
        ]
    }

    /// Pushes a normalized `current` frame into the trailing causal history buffer.
    pub fn commit(&mut self, current: [f32; FEATURE_COUNT]) {
        self.history.copy_within(1.., 0);
        self.history[MAX_LAG - 1] = current;
    }

    /// Encodes one raw feature row into its 150-element strided EMA-CMVN vector and advances state.
    pub fn push(&mut self, f: &[f32; FEATURE_COUNT], out: &mut [f32; INPUT_COUNT]) {
        let current = self.normalize(f);
        for (slot, src) in out
            .as_chunks_mut::<FEATURE_COUNT>()
            .0
            .iter_mut()
            .zip(self.window(&current))
        {
            slot.copy_from_slice(src);
        }
        self.commit(current);
    }
}

/// Five strided EMA-CMVN frames (150 inputs), 96 -> 48 ReLU MLP, 8 logits.
pub struct Micro {
    weights: [f32; WEIGHT_COUNT],
    context: CausalContext,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("invalid PYK2 acoustic weights")]
pub struct WeightError;

impl Default for Micro {
    fn default() -> Self {
        Self::from_bytes(include_bytes!("../assets/acoustic.pyk")).expect("valid bundled model")
    }
}

impl Micro {
    /// Reads a PYK2 export with little-endian f32 column-broadcast dense matrices.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, WeightError> {
        let mut expected_header = [0_u8; 8];
        expected_header[0..2].copy_from_slice(&(INPUTS as u16).to_le_bytes());
        expected_header[2..4].copy_from_slice(&(HIDDEN1 as u16).to_le_bytes());
        expected_header[4..6].copy_from_slice(&(HIDDEN2 as u16).to_le_bytes());
        expected_header[6..8].copy_from_slice(&(OUTPUTS as u16).to_le_bytes());
        if bytes.len() != 12 + WEIGHT_COUNT * 4
            || &bytes[..4] != b"PYK2"
            || bytes[4..12] != expected_header
        {
            return Err(WeightError);
        }
        let mut weights = [0.0; WEIGHT_COUNT];
        for (value, &raw) in weights.iter_mut().zip(bytes[12..].as_chunks::<4>().0) {
            *value = f32::from_le_bytes(raw);
            if !value.is_finite() || value.abs() > 1_000.0 {
                return Err(WeightError);
            }
        }
        Ok(Self {
            weights,
            context: CausalContext::default(),
        })
    }
}

impl Frontend for Micro {
    fn infer(&mut self, f: &[f32; FEATURE_COUNT]) -> AcousticFrame {
        let current = self.context.normalize(f);

        let (w1, tail) = self.weights.split_at(INPUTS * HIDDEN1);
        let (b1, tail) = tail.split_at(HIDDEN1);
        let (w2, tail) = tail.split_at(HIDDEN1 * HIDDEN2);
        let (b2, tail) = tail.split_at(HIDDEN2);
        let (w3, b3) = tail.split_at(HIDDEN2 * OUTPUTS);

        let mut h1 = [0.0_f32; HIDDEN1];
        h1.copy_from_slice(b1);
        for (frame_idx, frame) in self.context.window(&current).into_iter().enumerate() {
            let block = &w1[frame_idx * FEATURE_COUNT * HIDDEN1..];
            for (k, &x) in frame.iter().enumerate() {
                if x != 0.0 {
                    let row = &block[k * HIDDEN1..(k + 1) * HIDDEN1];
                    for (acc, &w) in h1.iter_mut().zip(row) {
                        *acc += x * w;
                    }
                }
            }
        }

        let mut h2 = [0.0_f32; HIDDEN2];
        h2.copy_from_slice(b2);
        for (i, &val) in h1.iter().enumerate() {
            if val > 0.0 {
                let row = &w2[i * HIDDEN2..(i + 1) * HIDDEN2];
                for (acc, &w) in h2.iter_mut().zip(row) {
                    *acc += val * w;
                }
            }
        }

        let mut logits = [0.0_f32; OUTPUTS];
        logits.copy_from_slice(b3);
        for (i, &val) in h2.iter().enumerate() {
            if val > 0.0 {
                let row = &w3[i * OUTPUTS..(i + 1) * OUTPUTS];
                for (acc, &w) in logits.iter_mut().zip(row) {
                    *acc += val * w;
                }
            }
        }

        self.context.commit(current);

        let peak = logits[..5]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let scores: [f32; 5] = std::array::from_fn(|i| (logits[i] - peak).exp());
        let total = scores.iter().sum::<f32>();
        let learned = std::array::from_fn(|i| 1.0 / (1.0 + (-logits[i + 5]).exp()));
        controls(f, scores.map(|v| v / total), Some(learned))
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
    f: &[f32; FEATURE_COUNT],
    vowels: [f32; 5],
    learned: Option<[f32; 3]>,
) -> AcousticFrame {
    let [level, crossings, periodicity, delta, high, drop] = f[BANDS..].try_into().unwrap();
    let activity = ((level - 0.16) * 2.3_f32).clamp(0.0, 1.0);
    let voice = activity * (0.35 + 0.65 * periodicity);
    let closure = (3.4_f32 * drop + 2.0 * (-delta).max(0.0) - 0.25).clamp(0.0, 1.0);
    let accent = (activity * (0.45 * periodicity + 1.6 * delta.max(0.0))).clamp(0.0, 1.0);
    let breath = ((crossings + high * 3.0) * (1.0 - periodicity) * 1.8).clamp(0.0, 1.0)
        * activity
        * (1.0 - 0.65 * activity);
    let [closure, accent, breath] = learned.map_or([closure, accent, breath], |estimate| {
        [
            (0.55 * closure + 0.45 * estimate[0] * (activity + drop)).min(1.0),
            0.35 * accent + 0.65 * estimate[1] * activity,
            0.35 * breath + 0.65 * estimate[2] * activity * (1.0 - periodicity),
        ]
    });
    let vowel_gain = voice * (0.25 + 0.75 * periodicity) * (1.0 - 0.8 * closure);
    AcousticFrame {
        vowels: vowels.map(|v| v * vowel_gain),
        voice,
        closure,
        accent,
        breath,
    }
}
