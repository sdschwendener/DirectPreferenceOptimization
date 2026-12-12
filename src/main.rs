mod huggingface;

use rust_dpo::{Example, Model};
use std::error::Error;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

const USAGE: &str = "Usage:
  rust-dpo sft DATA BASE EPOCHS RATE
  rust-dpo train DATA BASE POLICY EPOCHS RATE BETA [LORA_RANK]
  rust-dpo score POLICY PROMPT COMPLETION
  rust-dpo {hf-train|hf-eval|hf-inspect|hf-split|hf-judge|hf-export} --help";

fn load_examples(path: &str) -> Result<Vec<Example>, Box<dyn Error>> {
    let mut examples = Vec::new();
    for (index, line) in BufReader::new(File::open(path)?).lines().enumerate() {
        let line = line?;
        if !line.trim().is_empty() {
            examples.push(
                serde_json::from_str(&line)
                    .map_err(|error| format!("{path}:{}: {error}", index + 1))?,
            );
        }
    }
    if examples.is_empty() {
        return Err(format!("{path}: expected at least one preference pair").into());
    }
    Ok(examples)
}

fn read_model(path: &str) -> Result<Model, Box<dyn Error>> {
    let model: Model = serde_json::from_reader(BufReader::new(File::open(path)?))?;
    model.validate()?;
    Ok(model)
}

fn write_model(path: &str, model: &Model) -> Result<(), Box<dyn Error>> {
    model.validate()?;
    let mut writer = BufWriter::new(File::options().write(true).create_new(true).open(path)?);
    serde_json::to_writer(&mut writer, model)?;
    writer.flush()?;
    Ok(())
}

fn positive(input: &str, name: &str) -> Result<f64, Box<dyn Error>> {
    let value: f64 = input.parse()?;
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(format!("{name} must be finite and positive").into())
    }
}

fn fit(
    epochs: &str,
    output: &str,
    examples: &[Example],
    mut model: Model,
    mut step: impl FnMut(&mut Model, usize, &Example) -> f64,
) -> Result<(), Box<dyn Error>> {
    let epochs: usize = epochs.parse()?;
    if epochs == 0 {
        return Err("epochs must be positive".into());
    }
    if Path::new(output).try_exists()? {
        return Err(format!("output already exists: {output}").into());
    }
    for epoch in 1..=epochs {
        let loss: f64 = examples
            .iter()
            .enumerate()
            .map(|(index, example)| step(&mut model, index, example))
            .sum::<f64>()
            / examples.len() as f64;
        if !loss.is_finite() {
            return Err("training produced a non-finite loss".into());
        }
        println!("epoch {epoch}: mean training loss {loss:.6}");
    }
    write_model(output, &model)
}

fn run(args: &[String]) -> Result<(), Box<dyn Error>> {
    match args {
        [cmd, ..] if cmd.starts_with("hf-") => huggingface::run(args)?,
        [cmd] if cmd == "--help" || cmd == "-h" => println!("{USAGE}"),
        [cmd, data, base, epochs, rate] if cmd == "sft" => {
            let examples = load_examples(data)?;
            let rate = positive(rate, "rate")?;
            fit(
                epochs,
                base,
                &examples,
                Model::new(),
                |model, _, example| model.supervised_step(example, rate),
            )?;
        }
        [cmd, data, base, output, epochs, rate, beta, ranks @ ..]
            if cmd == "train" && ranks.len() <= 1 =>
        {
            let examples = load_examples(data)?;
            let rate = positive(rate, "rate")?;
            let beta = positive(beta, "beta")?;
            let reference = read_model(base)?;
            if reference.has_lora() {
                return Err("train requires a base checkpoint from sft".into());
            }
            let mut policy = reference.clone();
            if let Some(rank) = ranks.first() {
                policy.enable_lora(rank.parse()?)?;
            }
            let margins: Vec<f64> = examples.iter().map(|pair| reference.margin(pair)).collect();
            fit(
                epochs,
                output,
                &examples,
                policy,
                |model, index, example| model.dpo_step(example, margins[index], beta, rate),
            )?;
        }
        [cmd, model, prompt, completion] if cmd == "score" => {
            println!("{:.9}", read_model(model)?.score(prompt, completion));
        }
        _ => return Err(USAGE.into()),
    }
    Ok(())
}

fn main() -> std::process::ExitCode {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            std::process::ExitCode::FAILURE
        }
    }
}
