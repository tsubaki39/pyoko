use std::f64::consts::{PI, TAU};
use std::sync::LazyLock;

pub(crate) const RATE: u32 = 16_000;
pub(crate) const HOP: usize = 160;
pub(crate) const BANDS: usize = 64;
const WINDOW: usize = 400;
const FFT: usize = 512;

struct Band {
    first: usize,
    weights: Vec<f32>,
}

static MEL: LazyLock<[Band; BANDS]> = LazyLock::new(|| {
    let hz = RATE as f64 / FFT as f64;
    let edge = |i| (750.0 * (8300.0_f64 / 750.0).powf(i as f64 / (BANDS + 1) as f64) - 700.0) / hz;
    std::array::from_fn(|i| {
        let (lo, mid, hi) = (edge(i), edge(i + 1), edge(i + 2));
        let first = lo.ceil() as usize;
        let mut weights: Vec<_> = (first..hi.ceil() as usize)
            .map(|k| ((k as f64 - lo) / (mid - lo)).min((hi - k as f64) / (hi - mid)) as f32)
            .collect();
        let sum = weights.iter().sum::<f32>();
        weights.iter_mut().for_each(|w| *w /= sum);
        Band { first, weights }
    })
});

static HANN: LazyLock<[f32; WINDOW]> = LazyLock::new(|| {
    std::array::from_fn(|i| (0.5 - 0.5 * (TAU * i as f64 / (WINDOW - 1) as f64).cos()) as f32)
});

fn spectrum(window: &[f32; WINDOW]) -> [f32; BANDS] {
    let mean = window.iter().sum::<f32>() / WINDOW as f32;
    let mut input = [0.0; FFT];
    for ((v, s), w) in input.iter_mut().zip(window).zip(HANN.iter()) {
        *v = (s - mean) * w;
    }
    // The DC/Nyquist pair in bin zero is outside the 50–7600 Hz passband.
    let power = microfft::real::rfft_512(&mut input).map(|z| z.norm_sqr());
    std::array::from_fn(|i| {
        let band = &MEL[i];
        band.weights
            .iter()
            .zip(&power[band.first..])
            .map(|(w, p)| w * p)
            .sum::<f32>()
            .max(1e-10)
            .ln()
    })
}

// The integer clock keeps fractional input rates exact across arbitrarily small pushes.
// A causal windowed sinc suppresses aliases and delays the signal by about one millisecond.
struct Resampler {
    rate: u32,
    phase: u32,
    taps: Vec<Vec<f32>>,
    history: Vec<f32>,
    cursor: usize,
}

impl Resampler {
    fn new(rate: u32) -> Self {
        let ratio = (RATE as f64 / rate as f64).min(1.0);
        let radius = (16.0 / ratio).ceil() as usize;
        let len = 2 * radius;
        let phases = if rate.is_multiple_of(RATE) { 1 } else { 128 };
        let taps = (0..phases)
            .map(|phase| {
                let mut kernel: Vec<_> = (0..len)
                    .map(|i| {
                        let t = i as f64 - radius as f64 + phase as f64 / phases as f64;
                        let a = PI * t / radius as f64;
                        let w = 0.42 + 0.5 * a.cos() + 0.08 * (2.0 * a).cos();
                        let x = PI * t * ratio * 0.92;
                        (w * if x == 0.0 { 1.0 } else { x.sin() / x }) as f32
                    })
                    .collect();
                let sum = kernel.iter().sum::<f32>();
                kernel.iter_mut().for_each(|w| *w /= sum);
                kernel
            })
            .collect();
        Self {
            rate,
            phase: 0,
            taps,
            history: vec![0.0; 2 * len],
            cursor: 0,
        }
    }

    fn push(&mut self, sample: f32, mut emit: impl FnMut(f32)) {
        let len = self.history.len() / 2;
        self.history[self.cursor] = sample;
        self.history[self.cursor + len] = sample;
        self.cursor = (self.cursor + 1) % len;
        self.phase += RATE;
        while self.phase >= self.rate {
            self.phase -= self.rate;
            let kernel = &self.taps[self.phase as usize * self.taps.len() / RATE as usize];
            let buffer = &self.history[self.cursor..self.cursor + len];
            emit(buffer.iter().zip(kernel).map(|(x, w)| x * w).sum());
        }
    }

    fn reset(&mut self) {
        self.phase = 0;
        self.history.fill(0.0);
        self.cursor = 0;
    }
}

pub(crate) struct Audio {
    resampler: Option<Resampler>,
    window: [f32; WINDOW],
    filled: usize,
}

impl Audio {
    pub fn new(rate: u32) -> Self {
        LazyLock::force(&MEL);
        LazyLock::force(&HANN);
        Self {
            resampler: (rate != RATE).then(|| Resampler::new(rate)),
            window: [0.0; WINDOW],
            filled: 0,
        }
    }

    pub fn reset(&mut self) {
        if let Some(r) = &mut self.resampler {
            r.reset();
        }
        self.window.fill(0.0);
        self.filled = 0;
    }

    pub fn push(&mut self, pcm: &[f32], mut emit: impl FnMut(Option<[f32; BANDS]>)) {
        let mut add = |x| {
            self.window[WINDOW - HOP + self.filled] = x;
            self.filled += 1;
            if self.filled == HOP {
                let audible = self.window.iter().any(|x| x.abs() >= 1e-5);
                emit(audible.then(|| spectrum(&self.window)));
                self.window.copy_within(HOP.., 0);
                self.filled = 0;
            }
        };
        for &x in pcm {
            let sample = if x.is_finite() {
                x.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            if let Some(r) = &mut self.resampler {
                r.push(sample, &mut add);
            } else {
                add(sample);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downsampling_preserves_voice_and_rejects_aliases() {
        fn rms(hz: f64) -> f32 {
            let mut filter = Resampler::new(48_000);
            let mut power = 0.0;
            for n in 0..4800 {
                let x = (TAU * n as f64 * hz / 48_000.0).sin() as f32;
                filter.push(x, |y| {
                    if n >= 480 {
                        power += y * y;
                    }
                });
            }
            (power / 1440.0_f32).sqrt()
        }
        assert!((rms(1_000.0) - std::f32::consts::FRAC_1_SQRT_2).abs() < 0.001);
        assert!(rms(13_000.0) < 0.001);
    }
}
