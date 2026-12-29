# Direct Preference Optimization

`rust-dpo` is a Rust CLI for fine-tuning Hugging Face language models with
Direct Preference Optimization (DPO). Train a LoRA adapter, compare it with
the base model on held-out prompts, and export the result to GGUF for inference.

## How it works

Use [JSONL](examples/preferences.jsonl) with one prompt, a preferred answer,
and a rejected answer per line.

```json
{"prompt":"2 + 2 = ","chosen":"4","rejected":"5"}
```

DPO scores each answer by summing its token log probabilities. Training aims
to increase the score gap (`chosen − rejected`) relative to a frozen reference model.

The CLI runs a Python backend. Transformers loads the model and tokenizer,
PEFT adds low-rank adapters (LoRA), and TRL computes the DPO loss. By default, only
the adapters change during training.

## Quick start

Start in the repository root on Linux with [Rust](https://rustup.rs/) and Python 3.12.
For GPU training, choose a [PyTorch 2.9.1 CUDA build](https://pytorch.org/get-started/previous-versions/).

```sh
cargo build --locked
python3.12 -m venv .venv
. .venv/bin/activate
# For GPU training, install your CUDA build of PyTorch here.
python -m pip install -r backend/requirements.txt
dpo=target/debug/rust-dpo
```

Run `python backend/smoke_test.py "$dpo"` to train and reload tiny Llama
and Qwen3.5 models on CPU without downloading weights.

### Train and evaluate an adapter

Use a Hugging Face model ID or a local unquantized Safetensors checkpoint.
This one-step example assumes a BF16-capable CUDA GPU and fresh output paths.
`--memory` estimates weight storage only.

```sh
model=Qwen/Qwen3.5-9B
data=examples/preferences.jsonl

"$dpo" hf-inspect --model "$model" --data "$data" --memory
"$dpo" hf-split --model "$model" --data "$data" --out splits
"$dpo" hf-train --model "$model" --data splits/train.jsonl \
  --output adapter --max-steps 1
"$dpo" hf-eval --model "$model" --adapter adapter \
  --data splits/eval.jsonl --out report
```

Load `adapter/` with the same base model. Training metrics and checkpoints
live in `adapter.run/`. In `report/summary.json`, a positive `mean_margin_change`
means the tuned model favored the chosen answers more strongly on average.

The three example pairs check the workflow. Assess quality on a separate,
representative test set. Full-size checkpoints still need GPU validation.

## Other options

| Goal | Command or flag |
| --- | --- |
| Update all language model weights | `hf-train --full`, then `hf-eval --policy DIR`. On CUDA the policy trains in FP32 with BF16 compute, so small updates are kept; the saved model is BF16 |
| Train LoRA on a 4-bit base | Install `bitsandbytes==0.49.2` and use `--nf4` for training and evaluation |
| Select the best checkpoint | `hf-train --eval-data FILE --best`. Add `--patience N` for early stopping |
| Export GGUF | `hf-export` with the llama.cpp converter. GGUF is export-only. |

Run `"$dpo" hf-train --help` for training flags. See the
[model profiles](backend/models.py) and [training specification](docs/training-system-spec.md)
for architecture coverage and test results.

## Rust-only demo

After `cargo build --locked`, try DPO on a tiny byte model without Python or a GPU.
This trains a base model, fits a rank-4 adapter, and scores the answer `4`.

```sh
dpo=target/debug/rust-dpo
run=$(mktemp -d)
"$dpo" sft examples/preferences.jsonl "$run/base.json" 10 0.1
"$dpo" train examples/preferences.jsonl "$run/base.json" "$run/tuned.json" 20 0.1 0.1 4
"$dpo" score "$run/tuned.json" '2 + 2 = ' '4'
```
