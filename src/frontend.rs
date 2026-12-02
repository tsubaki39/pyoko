//! Shared causal feature extraction and interchangeable acoustic estimators.

use crate::{TICK_HZ, TICK_SECONDS, TuningError};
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
pub struct Frame {
    /// Audio tick assigned by the stream. The first emitted tick is 1.
    pub tick: u64,
    /// Activation of A, I, U, E and O, in that order.
    pub vowels: [f32; 5],
    pub voice: f32,
    pub closure: f32,
    pub accent: f32,
    pub breath: f32,
    pub level: f32,
}

impl Frame {
    #[must_use]
    pub fn seconds(self) -> f64 {
        self.tick as f64 * TICK_SECONDS
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FramePair {
    pub previous: Frame,
    pub current: Frame,
}

impl FramePair {
    /// Interpolates all acoustic channels between the two frame times.
    #[must_use]
    pub fn sample(self, seconds: f64) -> Frame {
        let fraction = crate::pair_fraction(self.previous.tick, self.current.tick, seconds);
        if fraction == 1.0 {
            return self.current;
        }
        if fraction == 0.0 {
            return self.previous;
        }
        let a = self.previous;
        let b = self.current;
        let mix = |previous, current| previous + (current - previous) * fraction as f32;
        Frame {
            tick: a.tick,
            vowels: std::array::from_fn(|i| mix(a.vowels[i], b.vowels[i])),
            voice: mix(a.voice, b.voice),
            closure: mix(a.closure, b.closure),
            accent: mix(a.accent, b.accent),
            breath: mix(a.breath, b.breath),
            level: mix(a.level, b.level),
        }
    }
}

pub trait Frontend {
    /// Number of future 10 ms feature frames buffered before emitting each frame.
    fn lookahead(&self) -> usize {
        0
    }

    /// Clears inference history. Stateless frontends can use the default.
    fn reset(&mut self) {}

    /// Called once per 10 ms with a 25 ms trailing analysis window.
    ///
    /// Features `0..32` are speech-gated EMA-CMVN centered Log-Mel bands (`60–7600 Hz`, 1024-FFT),
    /// `32..48` are orthonormal DCT-II vocal-tract cepstral coefficients (`c1..c16`),
    /// `48..64` are causal cepstral velocity deltas (`0.5 * (c[t] - c[t-2])`),
    /// and `64..70` are `[level, zcr, periodicity, delta_level, high_ratio, drop]`.
    fn infer(&mut self, features: &[f32; FEATURE_COUNT]) -> Frame;
}

impl<F: Frontend + ?Sized> Frontend for Box<F> {
    fn lookahead(&self) -> usize {
        (**self).lookahead()
    }

    fn reset(&mut self) {
        (**self).reset();
    }

    fn infer(&mut self, features: &[f32; FEATURE_COUNT]) -> Frame {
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

/// What to do with incomplete audio when flushing the stream.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "offline", derive(clap::ValueEnum))]
pub enum FlushMode {
    /// Pad the final tick with silence and close the segment.
    #[default]
    Pad = 0,
    /// Drain complete ticks and retain incomplete PCM for the next push.
    Keep = 1,
    /// Drop incomplete PCM and close the segment.
    Discard = 2,
}

impl TryFrom<u32> for FlushMode {
    type Error = ();

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Pad),
            1 => Ok(Self::Keep),
            2 => Ok(Self::Discard),
            _ => Err(()),
        }
    }
}

/// Treatment of the adaptive normalization statistics when resetting a stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Cmvn {
    #[default]
    Clear,
    Preserve,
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

/// Streaming acoustic inference from mono PCM at 100 Hz.
pub struct LipSync<F = Micro> {
    analyzer: PcmAnalyzer,
    frontend: F,
    input_gain: f32,
    input_samples: u64,
    input_tick_base: u64,
    output: LipSyncOutput,
}

struct LipSyncOutput {
    frames: FramePair,
    last_features: [f32; FEATURE_COUNT],
    // The stream owns the clock and level alignment even for a custom frontend.
    levels: Box<[f32]>,
    cursor: usize,
    primed: usize,
}

impl LipSyncOutput {
    fn step(
        &mut self,
        frontend: &mut impl Frontend,
        row: &[f32; FEATURE_COUNT],
        emit: &mut impl FnMut(Frame),
    ) {
        let level = row[SCALAR_START];
        let aligned_level = if self.levels.is_empty() {
            level
        } else {
            let old = std::mem::replace(&mut self.levels[self.cursor], level);
            self.cursor = (self.cursor + 1) % self.levels.len();
            old
        };
        let mut frame = frontend.infer(row);
        if self.primed == self.levels.len() {
            frame.tick = self.frames.current.tick + 1;
            frame.level = aligned_level;
            self.frames = FramePair {
                previous: self.frames.current,
                current: frame,
            };
            emit(frame);
        } else {
            self.primed += 1;
        }
    }

    fn reset_history(&mut self) {
        self.last_features.fill(0.0);
        self.levels.fill(0.0);
        self.cursor = 0;
        self.primed = 0;
    }
}

impl LipSync<Micro> {
    #[cfg(feature = "bundled-weights")]
    pub fn new(sample_rate: u32) -> Result<Self, SampleRateError> {
        SampleRateError::check(sample_rate)?;
        Self::with_frontend(sample_rate, Micro::default())
    }

    pub fn with_weights(sample_rate: u32, weights: &[u8]) -> Result<Self, LipSyncLoadError> {
        SampleRateError::check(sample_rate)?;
        Ok(Self::with_frontend(
            sample_rate,
            Micro::from_bytes(weights)?,
        )?)
    }
}

impl LipSync<Dsp> {
    pub fn dsp(sample_rate: u32) -> Result<Self, SampleRateError> {
        Self::with_frontend(sample_rate, Dsp)
    }
}

impl<F: Frontend> LipSync<F> {
    pub fn with_frontend(sample_rate: u32, frontend: F) -> Result<Self, SampleRateError> {
        let analyzer = PcmAnalyzer::new(sample_rate)?;
        let levels = vec![0.0; frontend.lookahead()].into_boxed_slice();
        Ok(Self {
            analyzer,
            frontend,
            input_gain: 1.0,
            input_samples: 0,
            input_tick_base: 0,
            output: LipSyncOutput {
                frames: FramePair::default(),
                last_features: [0.0; FEATURE_COUNT],
                levels,
                cursor: 0,
                primed: 0,
            },
        })
    }

    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.analyzer.input_rate
    }

    /// Sets the PCM multiplier applied before clipping and resampling.
    pub fn set_input_gain(&mut self, gain: f32) -> Result<(), TuningError> {
        if !(0.0..=16.0).contains(&gain) {
            return Err(TuningError::InputGain);
        }
        self.input_gain = gain;
        Ok(())
    }

    pub fn with_input_gain(mut self, gain: f32) -> Result<Self, TuningError> {
        self.set_input_gain(gain)?;
        Ok(self)
    }

    #[must_use]
    pub fn read(&self) -> Frame {
        self.output.frames.current
    }

    #[must_use]
    pub fn frames(&self) -> FramePair {
        self.output.frames
    }

    #[must_use]
    pub fn sample(&self, seconds: f64) -> Frame {
        self.frames().sample(seconds)
    }

    pub fn push(&mut self, pcm: &[f32], mut emit: impl FnMut(Frame)) {
        self.input_samples += pcm.len() as u64;
        let frontend = &mut self.frontend;
        let output = &mut self.output;
        self.analyzer.push_with_gain(pcm, self.input_gain, |row| {
            output.last_features = *row;
            output.step(frontend, row, &mut emit);
        });
    }

    #[must_use]
    pub fn lookahead_ticks(&self) -> usize {
        self.output.levels.len()
    }

    #[must_use]
    pub fn input_ticks(&self) -> u64 {
        self.input_tick_base + complete_ticks(self.input_samples, self.analyzer.input_rate)
    }

    pub(crate) fn pad_to_tick(&mut self, extra_ticks: u16, mut emit: impl FnMut(Frame)) {
        let rate = self.analyzer.input_rate;
        // For rates not divisible by TICK_HZ, a complete tick ends at the next sample.
        let complete = complete_ticks(self.input_samples, rate);
        let rounded_down = samples_for_tick(complete, rate);
        let ticks =
            complete + u64::from(self.input_samples != rounded_down) + u64::from(extra_ticks);
        let mut remaining = samples_for_tick(ticks, rate) - self.input_samples;
        let silence = [0.0; 1024];
        while remaining != 0 {
            let count = remaining.min(silence.len() as u64) as usize;
            self.push(&silence[..count], &mut emit);
            remaining -= count as u64;
        }
    }

    /// Drains lookahead. Tick numbering continues on the next push.
    /// Pad and Discard close the current segment and retain CMVN for the next one.
    /// Keep retains the PCM analysis history and any partial tick. Draining
    /// restarts model lookahead so synthetic tail features stay in this segment.
    pub fn flush(&mut self, mode: FlushMode, mut emit: impl FnMut(Frame)) {
        if mode == FlushMode::Pad {
            self.pad_to_tick(0, &mut emit);
        }
        let ticks = self.input_ticks();
        let pending = self.output.frames.current.tick < ticks;
        if pending {
            let tail = self.output.last_features;
            for _ in 0..self.lookahead_ticks() {
                self.output.step(&mut self.frontend, &tail, &mut emit);
            }
        }
        if pending || mode != FlushMode::Keep {
            self.frontend.reset();
            self.output.reset_history();
        }
        if mode != FlushMode::Keep {
            self.analyzer.reset(Cmvn::Preserve);
            self.input_tick_base = ticks;
            self.input_samples = 0;
        }
    }

    /// Discards pending PCM and restarts the clock at tick zero.
    pub fn reset(&mut self, cmvn: Cmvn) {
        self.analyzer.reset(cmvn);
        self.frontend.reset();
        self.output.reset_history();
        self.output.frames = FramePair::default();
        self.input_samples = 0;
        self.input_tick_base = 0;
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

    pub fn push(&mut self, pcm: &[f32], emit: impl FnMut(&[f32; FEATURE_COUNT])) {
        self.push_with_gain(pcm, 1.0, emit);
    }

    fn push_with_gain(
        &mut self,
        pcm: &[f32],
        gain: f32,
        mut emit: impl FnMut(&[f32; FEATURE_COUNT]),
    ) {
        for &input in pcm {
            let input = input * gain;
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

    pub fn reset(&mut self, cmvn: Cmvn) {
        self.decimate_left = self.decimate;
        self.phase = 0;
        self.last = 0.0;
        if let Some(filter) = &mut self.filter {
            filter.reset_state();
        }
        self.samples.fill(0.0);
        self.head = 0;
        self.since_tick = 0;
        self.previous_level = 0.0;
        self.recent_level = 0.0;
        self.prev_cep.fill([0.0; CEPSTRAL_DIMS]);
        self.cep_initialized = false;
        if cmvn == Cmvn::Clear {
            self.ema_mel.fill(0.0);
            self.var_mel.fill(0.5);
            self.ema_initialized = false;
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
    fn infer(&mut self, f: &[f32; FEATURE_COUNT]) -> Frame {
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
    quiet_ticks: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("invalid PYKO acoustic weights")]
pub struct WeightError;

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum LipSyncLoadError {
    #[error(transparent)]
    SampleRate(#[from] SampleRateError),
    #[error(transparent)]
    Weights(#[from] WeightError),
}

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
            quiet_ticks: 0,
        })
    }

    fn clear_convolution(&mut self) {
        self.hist_b0.fill([0.0; TCN_CHANNELS]);
        self.hist_b1.fill([0.0; TCN_CHANNELS]);
        self.hist_b2.fill([0.0; TCN_CHANNELS]);
        self.hist_b3.fill([0.0; TCN_CHANNELS]);
        self.hist_b4.fill([0.0; TCN_CHANNELS]);
        self.hist_pos.fill(0);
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

    fn reset(&mut self) {
        self.clear_convolution();
        self.scalar_ring.fill([0.0; SCALAR_COUNT]);
        self.scalar_pos = 0;
        self.quiet_ticks = 0;
    }

    fn infer(&mut self, f: &[f32; FEATURE_COUNT]) -> Frame {
        let incoming: [f32; SCALAR_COUNT] = f[SCALAR_START..].try_into().unwrap();
        let aligned_scalars = if self.lookahead == 0 {
            incoming
        } else {
            let old = self.scalar_ring[self.scalar_pos];
            self.scalar_ring[self.scalar_pos] = incoming;
            self.scalar_pos = (self.scalar_pos + 1) % self.lookahead;
            old
        };

        // Run the full 63-tick receptive field before sleeping. The scalar
        // clock keeps running while the convolution is asleep.
        let sleep_after = 64;
        if incoming[0] <= 0.04 {
            if self.quiet_ticks < sleep_after {
                self.quiet_ticks += 1;
                if self.quiet_ticks == sleep_after {
                    self.clear_convolution();
                }
            }
            if self.quiet_ticks == sleep_after {
                return Frame {
                    level: aligned_scalars[0],
                    ..Frame::default()
                };
            }
        } else {
            self.quiet_ticks = 0;
        }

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

fn controls(scalars: &[f32; SCALAR_COUNT], vowels: [f32; 5], learned: Option<[f32; 4]>) -> Frame {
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
    Frame {
        tick: 0,
        vowels: vowels.map(|v| v * vowel_gain),
        voice,
        closure,
        accent,
        breath,
        level,
    }
}

#[cfg(all(test, feature = "bundled-weights"))]
mod tests {
    use super::*;

    #[test]
    fn micro_sleeps_after_the_full_receptive_field_without_a_closure_spike() {
        let mut micro = Micro::default();
        let mut row = [0.0; FEATURE_COUNT];
        row[SCALAR_START] = 0.8;
        micro.infer(&row);
        micro.infer(&row);
        row[SCALAR_START] = 0.02;
        row[SCALAR_START + 5] = 0.20; // Residual energy drop would trigger heuristic closure.
        for quiet_ticks in 1..=63 {
            let frame = micro.infer(&row);
            assert_eq!(micro.hist_pos[4], (2 + quiet_ticks) % 32);
            if quiet_ticks == 63 {
                assert!(frame.closure > 0.0);
            }
        }
        let silent = Frame {
            level: 0.02,
            ..Frame::default()
        };
        for _ in 0..12 {
            assert_eq!(micro.infer(&row), silent);
            assert_eq!(micro.hist_pos, [0; TCN_BLOCKS]);
        }
        row[SCALAR_START] = 0.8;
        micro.infer(&row);
        assert_eq!(micro.hist_pos, [1; TCN_BLOCKS]);
        for _ in 0..micro.lookahead() - 1 {
            assert_eq!(micro.infer(&row).level, silent.level);
        }
        assert_eq!(micro.infer(&row).level, 0.8);
    }
}
