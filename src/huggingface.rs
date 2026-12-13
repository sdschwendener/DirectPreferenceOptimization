use clap::{Args, Parser, Subcommand, ValueEnum};
use serde::Serialize;
use serde_json::json;
use std::error::Error;
use std::process::{Command, Stdio};

#[derive(Clone, Copy, Serialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
enum Device {
    Cuda,
    Cpu,
}

#[derive(Args, Serialize)]
struct ModelArgs {
    /// Hub repository ID or local Safetensors checkpoint directory.
    #[arg(long)]
    model: String,
    #[arg(long)]
    revision: Option<String>,
    /// Allow checkpoint-supplied Python. Hub use requires a commit SHA.
    #[arg(long)]
    trust_remote_code: bool,
}

#[derive(Args, Serialize)]
struct DataArgs {
    /// Preference pairs in JSONL format.
    #[arg(long)]
    data: String,
    /// Preserve literal text instead of applying a chat template.
    #[arg(long)]
    raw: bool,
    #[arg(long, default_value_t = 1024, value_parser = clap::value_parser!(u32).range(2..))]
    max_length: u32,
}

#[derive(Args, Serialize)]
struct Training {
    #[command(flatten)]
    #[serde(flatten)]
    model: ModelArgs,
    #[command(flatten)]
    #[serde(flatten)]
    data: DataArgs,
    #[arg(long)]
    output: String,
    #[arg(long)]
    eval_data: Option<String>,
    #[arg(long)]
    run_dir: Option<String>,
    #[arg(long)]
    resume_from: Option<String>,
    /// Start from a local LoRA adapter.
    #[arg(long)]
    adapter: Option<String>,
    /// Frozen DPO reference when warm-starting.
    #[arg(long, requires="adapter", value_parser=["base", "initial-adapter"])]
    reference: Option<String>,
    /// Update all language model weights.
    #[arg(long, conflicts_with = "adapter")]
    full: bool,
    #[arg(long)]
    precompute_reference: bool,
    /// Load base weights in NF4 with bitsandbytes for QLoRA.
    #[arg(long, conflicts_with = "full")]
    nf4: bool,
    #[arg(long, default_value_t=1, value_parser=clap::value_parser!(u32).range(1..))]
    epochs: u32,
    #[arg(long, value_parser=clap::value_parser!(i32).range(1..))]
    max_steps: Option<i32>,
    #[arg(long, default_value_t=8, value_parser=clap::value_parser!(u32).range(1..))]
    rank: u32,
    #[arg(long, default_value_t=1e-5, value_parser=positive)]
    learning_rate: f64,
    #[arg(long, default_value_t=0.1, value_parser=positive)]
    beta: f64,
    #[arg(long, default_value_t=1, value_parser=clap::value_parser!(u32).range(1..))]
    gradient_accumulation_steps: u32,
    #[arg(long, default_value_t=1, value_parser=clap::value_parser!(u32).range(1..))]
    batch_size: u32,
    #[arg(long, default_value_t=100, value_parser=clap::value_parser!(u32).range(1..))]
    eval_steps: u32,
    /// Publish the checkpoint with the lowest validation loss.
    #[arg(long, requires = "eval_data")]
    best: bool,
    /// Stop after N evaluations without improvement. Implies --best.
    #[arg(long, requires="eval_data", value_parser=clap::value_parser!(u32).range(1..))]
    patience: Option<u32>,
    #[arg(long, default_value_t=100, value_parser=clap::value_parser!(u32).range(1..))]
    save_steps: u32,
    /// Keep the latest N completed training checkpoints.
    #[arg(long, value_parser=clap::value_parser!(u32).range(1..))]
    save_total_limit: Option<u32>,
    #[arg(long, default_value_t = 42)]
    seed: u32,
    #[arg(long, value_enum, default_value = "cuda")]
    device: Device,
}

#[derive(Args, Serialize)]
struct Evaluate {
    #[command(flatten)]
    #[serde(flatten)]
    model: ModelArgs,
    #[command(flatten)]
    #[serde(flatten)]
    data: DataArgs,
    #[arg(long, alias = "output")]
    out: String,
    /// Local tuned adapter or full checkpoint.
    #[arg(long, conflicts_with = "policy")]
    adapter: Option<String>,
    #[arg(long)]
    policy: Option<String>,
    /// Compare against the starting adapter directory or explicitly select "base".
    #[arg(long, requires = "adapter")]
    reference: Option<String>,
    #[arg(long, default_value_t=0.1, value_parser=positive)]
    beta: f64,
    /// Greedily decode up to this many tokens for base and policy.
    #[arg(long, default_value_t = 0)]
    generate: u32,
    #[arg(long, conflicts_with = "policy")]
    nf4: bool,
    #[arg(long, value_enum, default_value = "cuda")]
    device: Device,
}

#[derive(Subcommand, Serialize)]
#[serde(tag = "action", rename_all = "kebab-case")]
enum Action {
    /// Train a LoRA adapter or full HF policy.
    #[command(name = "hf-train")]
    #[serde(rename = "hf-train")]
    Train(Training),
    /// Compare base and tuned completion scores and optional generated answers.
    #[command(name = "hf-eval")]
    #[serde(rename = "hf-eval")]
    Eval(Evaluate),
    /// Inspect checkpoint architecture and optional dataset diagnostics.
    #[command(name = "hf-inspect")]
    #[serde(rename = "hf-inspect")]
    Inspect {
        /// Estimate weight memory from the model configuration.
        #[arg(long)]
        memory: bool,
        /// Show token IDs and completion masks for a valid pair (zero-based).
        #[arg(long, requires = "data")]
        show_pair: Option<usize>,
        /// Read execution evidence from a completed training run.
        #[arg(long)]
        run_dir: Option<String>,
        #[command(flatten)]
        #[serde(flatten)]
        model: ModelArgs,
        #[arg(long)]
        data: Option<String>,
        #[arg(long, requires = "data")]
        eval_data: Option<String>,
        #[arg(long)]
        raw: bool,
        #[arg(long, default_value_t=1024, value_parser=clap::value_parser!(u32).range(2..))]
        max_length: u32,
    },
    /// Split preference JSONL by connected prompt and source groups.
    #[command(name = "hf-split")]
    #[serde(rename = "hf-split")]
    Split {
        #[command(flatten)]
        #[serde(flatten)]
        model: ModelArgs,
        #[command(flatten)]
        #[serde(flatten)]
        data: DataArgs,
        #[arg(long)]
        out: String,
        #[arg(long, default_value_t=0.2, value_parser=fraction)]
        eval_fraction: f64,
        #[arg(long, default_value_t = 42)]
        seed: u32,
    },
    /// Aggregate blinded human ratings against a generation report.
    #[command(name = "hf-judge")]
    #[serde(rename = "hf-judge")]
    Judge {
        #[arg(long)]
        report: String,
        #[arg(long)]
        ratings: String,
    },
    /// Merge an optional adapter and export via llama.cpp's HF converter.
    #[command(name = "hf-export")]
    #[serde(rename = "hf-export")]
    Export {
        #[command(flatten)]
        #[serde(flatten)]
        model: ModelArgs,
        #[arg(long)]
        adapter: Option<String>,
        #[arg(long)]
        output: String,
        #[arg(long)]
        converter: String,
        #[arg(long, default_value="f16", value_parser=["f32","f16","bf16","q8_0"])]
        outtype: String,
    },
}

#[derive(Parser)]
#[command(name = "rust-dpo")]
struct Options {
    #[command(subcommand)]
    action: Action,
    /// Python interpreter containing the Hugging Face backend.
    #[arg(long, global = true, default_value = "python3")]
    python: String,
}

fn fraction(value: &str) -> Result<f64, String> {
    positive(value).and_then(|n| {
        if n < 1.0 {
            Ok(n)
        } else {
            Err("expected a fraction between zero and one".into())
        }
    })
}

fn positive(value: &str) -> Result<f64, String> {
    value
        .parse::<f64>()
        .ok()
        .filter(|n| n.is_finite() && *n > 0.0)
        .ok_or_else(|| "expected a positive finite number".to_owned())
}

pub fn run(args: &[String]) -> Result<(), Box<dyn Error>> {
    let options =
        Options::parse_from(std::iter::once("rust-dpo").chain(args.iter().map(String::as_str)));
    // Embed the worker so a copied binary can run from any directory.
    let modules = json!({
        "train.py": include_str!("../backend/train.py"),
        "preferences.py": include_str!("../backend/preferences.py"),
        "models.py": include_str!("../backend/models.py"),
        "evaluate.py": include_str!("../backend/evaluate.py"),
        "runs.py": include_str!("../backend/runs.py")
    });
    let bootstrap = r#"import json, sys, tempfile, pathlib
modules, options = json.load(sys.stdin)
with tempfile.TemporaryDirectory() as worker:
    for name, source in modules.items():
        pathlib.Path(worker, name).write_text(source, encoding="utf-8")
    sys.path.insert(0, worker)
    from train import main
    main(options)
"#;
    let mut child = Command::new(&options.python)
        .args(["-u", "-c", bootstrap])
        .stdin(Stdio::piped())
        .spawn()
        .map_err(|error| format!("could not start {}: {error}", options.python))?;
    let sent = serde_json::to_writer(
        child.stdin.take().expect("piped stdin"),
        &(modules, options.action),
    );
    let status = child.wait()?;
    if !status.success() {
        return Err(format!("HF backend exited with {status}").into());
    }
    sent?;
    Ok(())
}
