//! Training transport. Reuses the exact streaming feature extractor.
use pyoko::{
    PcmAnalyzer,
    frontend::{FEATURE_COUNT, SAMPLE_RATE},
};
use std::io::{self, BufReader, BufWriter, Read, Write};

fn main() -> io::Result<()> {
    let mut input = BufReader::new(io::stdin().lock());
    let mut output = BufWriter::new(io::stdout().lock());
    loop {
        let mut size = [0; 4];
        if input.read(&mut size[..1])? == 0 {
            return Ok(());
        }
        input.read_exact(&mut size[1..])?;
        let count = u32::from_le_bytes(size) as usize;
        if count > 60 * SAMPLE_RATE as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "clip exceeds 60 seconds",
            ));
        }
        let mut bytes = vec![0; count * 4];
        input.read_exact(&mut bytes)?;
        let pcm: Vec<_> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&raw| f32::from_le_bytes(raw))
            .collect();
        let rows = count / (SAMPLE_RATE as usize / pyoko::rig::TICK_HZ as usize);
        output.write_all(&(rows as u32).to_le_bytes())?;
        let mut payload = Vec::with_capacity(rows * FEATURE_COUNT * 4);
        PcmAnalyzer::new(SAMPLE_RATE).unwrap().push(&pcm, |row| {
            for value in row {
                payload.extend(value.to_le_bytes());
            }
        });
        output.write_all(&payload)?;
        output.flush()?;
    }
}
