use pyoko::{Error, Frame, Model, Stream, TICKS_PER_SECOND};

const FILE: &[u8] = include_bytes!("../assets/toneprism.gguf");

fn input(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 23 % 79) as f32 - 39.0) / 160.0)
        .collect()
}

fn render(stream: &mut Stream, pcm: &[f32], chunk: usize) -> Vec<Frame> {
    let mut frames = Vec::new();
    for samples in pcm.chunks(chunk) {
        let expected = frames.len() + stream.output_frames(samples.len());
        stream.push(samples, |f| frames.push(f));
        assert_eq!(frames.len(), expected);
    }
    let expected = frames.len() + stream.pending_frames();
    stream.flush(|f| frames.push(f));
    assert_eq!(frames.len(), expected);
    assert_eq!(stream.pending_frames(), 0);
    stream.flush(|_| panic!("double flush"));
    frames
}

#[test]
fn arbitrary_packets_preserve_the_audio_clock() {
    let model = Model::from_gguf(FILE).unwrap();
    for rate in [8_000, 11_025, 16_000, 22_050, 44_100, 48_000, 192_000] {
        let mut stream = model.stream(rate).unwrap();
        let pcm = input((rate as usize * 7).div_ceil(100));
        let whole = render(&mut stream, &pcm, pcm.len());
        assert_eq!(whole.len(), 7);
        assert_eq!(whole[6].seconds(), 0.07);
        assert_eq!(stream.latest(), whole[6]);
        stream.reset();
        assert_eq!(stream.latest(), Frame::default());
        assert_eq!(render(&mut stream, &pcm, 127), whole);
        let next = render(&mut stream, &[0.0], 1);
        assert_eq!(next.len(), 1);
        assert_eq!(next[0].tick, 8);
    }
}

#[test]
fn fractional_sample_boundaries_do_not_drift() {
    let model = Model::from_gguf(FILE).unwrap();
    for rate in [11_025, 44_101, 96_013] {
        let mut stream = model.stream(rate).unwrap();
        let samples = vec![0.0; (rate as usize * 207).div_ceil(100)];
        let frames = render(&mut stream, &samples, 113);
        assert_eq!(frames.len(), 207);
        assert_eq!(frames[206].tick, 207);
        let mut extra = samples;
        extra.push(0.0);
        assert_eq!(render(&mut stream, &extra, 1024).len(), 208);
    }
}

#[test]
fn lookahead_and_reset_are_per_stream() {
    let bytes = FILE.to_vec();
    let model = Model::from_gguf(&bytes).unwrap();
    drop(bytes);
    let delay = model.lookahead();
    let mut a = model.stream(16_000).unwrap();
    let mut b = model.stream(16_000).unwrap();
    drop(model);
    let n = (delay + 1) * 160;
    let pcm = input(2 * n);
    a.push(&pcm[..n - 1], |_| panic!("early output"));
    assert_eq!(a.latest(), Frame::default());
    b.push(&pcm, |_| {});
    a.push(&pcm[n - 1..n], |f| assert_eq!(f.tick, 1));
    a.push(&pcm[n..], |_| {});
    assert_eq!(a.latest(), b.latest());
    let last = a.latest();
    a.reset();
    assert_eq!(b.latest(), last);
    assert_eq!(a.pending_frames(), 0);
    a.push(&pcm, |_| {});
    assert_eq!(a.latest(), last);
}

#[test]
fn an_open_vowel_moves_the_mouth_then_silence_returns_it_to_rest() {
    use std::f64::consts::{PI, TAU};

    // A rising glottal pulse train with three /a/ formants. No voice recording needed.
    let pcm: Vec<_> = (0..6400)
        .map(|i| {
            let t = f64::from(i) / 16_000.0;
            let hz = 110.0 + 80.0 * t;
            let age = (t * hz).fract() / hz;
            let formant = |f: f64| (TAU * f * age).sin();
            let wave = 0.19 * formant(730.0) + 0.11 * formant(1090.0) + 0.05 * formant(2440.0);
            (wave * (-300.0 * age).exp() * (PI * t / 0.4).sin()) as f32
        })
        .collect();
    let model = Model::from_gguf(FILE).unwrap();
    let mut stream = model.stream(16_000).unwrap();
    let mut active = 0;
    stream.push(&pcm, |f| {
        if f.open > 0.3 && f.vowels[0] > 0.3 && f.speech > 0.5 {
            active += 1;
        }
    });
    assert!(active >= 10);
    let samples = [0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY].repeat(4000);
    let frames = render(&mut stream, &samples, 91);
    for frame in frames.iter().rev().take(80) {
        assert_eq!(
            *frame,
            Frame {
                tick: frame.tick,
                ..Frame::default()
            }
        );
    }
    assert_eq!(stream.latest().tick, u64::from(TICKS_PER_SECOND) + 40);
}

#[test]
fn restarting_after_silence_keeps_the_clock_but_discards_acoustic_history() {
    let model = Model::from_gguf(FILE).unwrap();
    let mut stream = model.stream(16_000).unwrap();
    let clip = input(160 * 12);
    let alone = render(&mut stream, &clip, 81);
    stream.reset();
    let mut spaced = clip.clone();
    spaced.extend([0.0; 160 * 24]);
    spaced.extend_from_slice(&clip);
    let frames = render(&mut stream, &spaced, 128);
    for frame in &frames[24..36] {
        assert_eq!(Frame { tick: 0, ..*frame }, Frame::default());
    }
    for (later, first) in frames[36..].iter().zip(alone) {
        assert_eq!(
            *later,
            Frame {
                tick: first.tick + 36,
                ..first
            }
        );
    }
}

#[test]
fn rejects_invalid_rate_and_gguf_before_audio() {
    let model = Model::from_gguf(FILE).unwrap();
    for rate in [0, 7999, 192_001, u32::MAX] {
        assert!(matches!(model.stream(rate), Err(Error::SampleRate(_))));
    }
    for len in [0, 24, FILE.len() / 2, FILE.len() - 1] {
        assert!(Model::from_gguf(&FILE[..len]).is_err());
    }
    let mut corrupt = FILE.to_vec();
    let file = paperhako::Gguf::parse(FILE).unwrap();
    let offset = file.weight("input.bias").unwrap().byte_range().start;
    corrupt[offset..offset + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(Model::from_gguf(&corrupt).is_err());
    let mut wrong = FILE.to_vec();
    let key = b"toneprism.version";
    let start = wrong.windows(key.len()).position(|s| s == key).unwrap();
    wrong[start] = b'_';
    assert!(Model::from_gguf(&wrong).is_err());
}
