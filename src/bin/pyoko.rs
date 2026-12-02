use clap::{Args, CommandFactory, Parser, Subcommand, ValueEnum};
use pyoko::{
    FlushMode, Persona,
    frontend::{Dsp, Frontend, Micro},
    offline::{Alignment, CompileOptions, compile, read_wav},
    profile::{Profile, ProfileSpec, Track, TrackMask},
};
use std::{
    error::Error,
    fs,
    path::{Path, PathBuf},
};

#[derive(Parser)]
#[command(version, about = "Compile PCM-driven character performances")]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Compile a WAV file to motion3 JSON, VRMA, or animation IR JSON.
    #[command(args_override_self = true)]
    Compile(Box<CompileArgs>),
    /// Print a built-in retargeting profile.
    Profile { kind: ProfileKind },
}

#[derive(Args)]
struct CompileArgs {
    input: PathBuf,
    output: PathBuf,
    #[arg(long, conflicts_with = "weights")]
    dsp: bool,
    #[arg(long)]
    weights: Option<PathBuf>,
    #[arg(long, value_enum, default_value_t = CompileOptions::default().persona)]
    persona: Persona,
    /// Multiply input PCM before acoustic analysis (0 to 16).
    #[arg(long, default_value_t = CompileOptions::default().input_gain)]
    input_gain: f32,
    /// Smooth continuous mouth weights with a time constant in seconds (0 to 1).
    #[arg(long, default_value_t = CompileOptions::default().mouth_smoothing)]
    mouth_smoothing: f32,
    #[arg(long, default_value_t = CompileOptions::default().lookahead_ticks)]
    lookahead_ticks: u8,
    #[arg(long, default_value_t = CompileOptions::default().tail_ticks)]
    tail_ticks: u16,
    /// How to handle an incomplete final 10 ms audio tick.
    /// Keep retains it for a later push in streaming, so a standalone export emits only full ticks.
    #[arg(long, value_enum, default_value_t = CompileOptions::default().flush_mode)]
    flush_mode: FlushMode,
    #[arg(long, default_value_t = 0.012)]
    tolerance: f32,
    #[arg(long)]
    alignment: Option<PathBuf>,
    #[arg(long)]
    profile: Option<PathBuf>,
    #[arg(long, value_enum, value_delimiter = ',', action = clap::ArgAction::Set)]
    tracks: Vec<Track>,
    /// Write newline-delimited JSON compilation events to stderr after argument parsing.
    ///
    /// Emits {"type":"start"} followed by {"type":"success"} or
    /// {"type":"failure","reason":"..."}. Compilation failures exit with status 1.
    /// Argument errors use the regular CLI diagnostics and exit with status 2.
    #[arg(long)]
    machine_readable: bool,
}

#[derive(Clone, Copy, ValueEnum)]
enum ProfileKind {
    Live2d,
    Vrm0,
    /// VRM 1.0 preset.
    Vrm1,
}

enum Format {
    Motion3,
    Vrma,
    Ir,
}

impl Format {
    fn from_path(path: &Path) -> Result<Self, Box<dyn Error>> {
        let Some(name) = path.file_name() else {
            return Err("expected a valid output file name".into());
        };
        let name = name.as_encoded_bytes();
        if name.ends_with(b".motion3.json") {
            Ok(Self::Motion3)
        } else if name.ends_with(b".vrma") {
            Ok(Self::Vrma)
        } else if name.ends_with(b".json") {
            Ok(Self::Ir)
        } else {
            Err("output must end with .motion3.json, .vrma or .json".into())
        }
    }
}

fn main() {
    let cli = Cli::parse();
    let machine_readable =
        matches!(&cli.command, Some(Command::Compile(args)) if args.machine_readable);
    if machine_readable {
        eprintln!("{}", serde_json::json!({"type": "start"}));
    }
    if let Err(error) = run(cli) {
        if machine_readable {
            eprintln!(
                "{}",
                serde_json::json!({"type": "failure", "reason": error.to_string()})
            );
        } else {
            eprintln!("pyoko: {error}");
        }
        std::process::exit(1);
    }
    if machine_readable {
        eprintln!("{}", serde_json::json!({"type": "success"}));
    }
}

fn run(cli: Cli) -> Result<(), Box<dyn Error>> {
    match cli.command {
        Some(Command::Compile(args)) => compile_file(*args),
        Some(Command::Profile { kind }) => {
            let spec = match kind {
                ProfileKind::Live2d => ProfileSpec::live2d(),
                ProfileKind::Vrm0 => ProfileSpec::vrm0(),
                ProfileKind::Vrm1 => ProfileSpec::vrm1(),
            };
            println!("{}", serde_json::to_string_pretty(&spec)?);
            Ok(())
        }
        None => {
            Cli::command().print_help()?;
            println!();
            Ok(())
        }
    }
}

fn compile_file(args: CompileArgs) -> Result<(), Box<dyn Error>> {
    let CompileArgs {
        input,
        output,
        dsp,
        weights,
        persona,
        input_gain,
        mouth_smoothing,
        lookahead_ticks,
        tail_ticks,
        flush_mode,
        tolerance,
        alignment,
        profile,
        tracks,
        machine_readable: _,
    } = args;

    let format = Format::from_path(&output)?;
    if matches!(format, Format::Ir) && (profile.is_some() || !tracks.is_empty()) {
        return Err("profiles and track masks apply to motion3 and VRMA output".into());
    }
    let alignment = match alignment {
        Some(path) => serde_json::from_slice(&fs::read(path)?)?,
        None => Alignment::default(),
    };
    let profile = profile
        .map(|path| -> Result<_, Box<dyn Error>> { Ok(Profile::from_json(&fs::read(path)?)?) })
        .transpose()?;
    let mask = if tracks.is_empty() {
        TrackMask::ALL
    } else {
        tracks.into_iter().fold(TrackMask::NONE, TrackMask::with)
    };
    let frontend: Box<dyn Frontend + Send + Sync> = match weights {
        Some(path) => Box::new(Micro::from_bytes(&fs::read(path)?)?),
        None if dsp => Box::new(Dsp),
        None => {
            #[cfg(feature = "bundled-weights")]
            {
                Box::new(Micro::default())
            }
            #[cfg(not(feature = "bundled-weights"))]
            {
                return Err("bundled weights are disabled; pass --weights or --dsp".into());
            }
        }
    };
    let (pcm, rate) = read_wav(input)?;
    let clip = compile(
        &pcm,
        rate,
        frontend,
        CompileOptions {
            persona,
            input_gain,
            mouth_smoothing,
            lookahead_ticks,
            tail_ticks,
            flush_mode,
        },
        alignment,
    )?;
    let bytes = match format {
        Format::Motion3 => serde_json::to_vec_pretty(&clip.motion3_document(
            &profile.unwrap_or_else(Profile::live2d),
            mask,
            tolerance,
        )?)?,
        Format::Vrma => clip.vrma(&profile.unwrap_or_else(Profile::vrm1), mask, tolerance)?,
        Format::Ir => serde_json::to_vec_pretty(&clip.ir(tolerance)?)?,
    };
    fs::write(output, bytes)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derives_defaults_and_parses_comma_separated_tracks() {
        let cli = Cli::try_parse_from([
            "pyoko",
            "compile",
            "台詞.wav",
            "演技.vrma",
            "--tracks",
            "mouth,face",
        ])
        .unwrap();
        let Some(Command::Compile(args)) = cli.command else {
            panic!("expected compile")
        };
        let defaults = CompileOptions::default();
        assert_eq!(args.lookahead_ticks, defaults.lookahead_ticks);
        assert_eq!(args.tail_ticks, defaults.tail_ticks);
        assert_eq!(args.persona, defaults.persona);
        assert_eq!(args.flush_mode, FlushMode::Pad);
        assert_eq!(args.input_gain, 1.0);
        assert_eq!(args.mouth_smoothing, 0.0);
        assert_eq!(args.tracks, [Track::Mouth, Track::Face]);
    }

    #[test]
    fn accepts_explicit_flush_mode_and_tuning() {
        let cli = Cli::try_parse_from([
            "pyoko",
            "compile",
            "input.wav",
            "output.json",
            "--flush-mode",
            "keep",
            "--input-gain",
            "0",
            "--mouth-smoothing",
            "0.25",
        ])
        .unwrap();
        let Some(Command::Compile(args)) = cli.command else {
            panic!("expected compile");
        };
        assert_eq!(args.flush_mode, FlushMode::Keep);
        assert_eq!(args.input_gain, 0.0);
        assert_eq!(args.mouth_smoothing, 0.25);
    }

    #[test]
    fn rejects_conflicting_frontend_options() {
        let result = Cli::try_parse_from([
            "pyoko",
            "compile",
            "voice.wav",
            "take.json",
            "--dsp",
            "--weights",
            "model.pyk",
        ]);
        assert_eq!(
            result.err().unwrap().kind(),
            clap::error::ErrorKind::ArgumentConflict
        );
    }
}
