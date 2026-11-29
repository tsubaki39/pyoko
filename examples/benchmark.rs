use pyoko::{Dsp, Engine, Frontend, Micro, Persona};
use std::time::Instant;

fn main() {
    let rate = 48_000;
    let pcm: Vec<_> = (0..rate)
        .map(|i| {
            let phase = i as f32 / rate as f32 * std::f32::consts::TAU;
            0.19 * (140.0 * phase).sin()
                + 0.21 * (640.0 * phase).sin()
                + 0.11 * (1_280.0 * phase).sin()
        })
        .collect();
    run("Micro", Micro::default(), &pcm, rate);
    run("DSP", Dsp, &pcm, rate);
}

fn run(name: &str, frontend: impl Frontend, pcm: &[f32], rate: u32) {
    let mut engine = Engine::with_frontend(rate, frontend, Persona::Balanced).unwrap();
    let mut elapsed = Vec::with_capacity(5_000);
    engine
        .push(pcm, |frame| {
            std::hint::black_box(frame);
        })
        .unwrap();
    for _ in 0..50 {
        for tick in pcm.chunks_exact(rate as usize / pyoko::rig::TICK_HZ as usize) {
            let start = Instant::now();
            engine
                .push(tick, |frame| {
                    std::hint::black_box(frame);
                })
                .unwrap();
            elapsed.push(start.elapsed().as_secs_f64() * 1e6);
        }
    }
    elapsed.sort_by(f64::total_cmp);
    println!(
        "{name} ({} ticks) median {:.2} μs, p99 {:.2} μs, max {:.2} μs",
        elapsed.len(),
        elapsed[elapsed.len() / 2],
        elapsed[elapsed.len() * 99 / 100],
        elapsed.last().unwrap()
    );
}
