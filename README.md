# Direct Preference Optimization in Rust

Run LoRA DPO on Hugging Face Safetensors checkpoints with the Rust CLI and
a Transformers, PEFT, and TRL backend. See [Hugging Face LoRA DPO](#hugging-face-lora-dpo)
for setup and commands for Qwen3.5 and Llama.

The repository also includes a self-contained Rust implementation for
experimenting with the DPO objective on a small causal byte model. It runs on
CPU, supports full-parameter and LoRA updates, and uses JSON checkpoints.

## Rust prototype quick start

Install the Rust toolchain with rustup. Cargo selects the version pinned in
`rust-toolchain.toml`. Run these commands from the repository root:

```sh
cargo test --locked
run="$(mktemp -d)"
cargo run --locked --release -- sft examples/preferences.jsonl "$run/base.json" 10 0.1
cargo run --locked --release -- train examples/preferences.jsonl "$run/base.json" "$run/full.json" 20 0.1 0.1
cargo run --locked --release -- train examples/preferences.jsonl "$run/base.json" "$run/lora.json" 20 0.1 0.1 4
cargo run --locked --release -- score "$run/lora.json" '2 + 2 = ' '4'
```

Each JSONL line specifies one `prompt`, its preferred `chosen` completion, and
its `rejected` completion. Preserve any whitespace at the prompt boundary.
The `sft` command trains on chosen completions to produce a base checkpoint.
The two positional training arguments after the output path are epochs and
learning rate. For DPO, follow them with beta and optionally a LoRA rank from
1 to 32. Each resulting checkpoint can be loaded by `score`, which prints
the completion's conditional log probability. Checkpoint outputs require new
paths. For meaningful evaluation, use preference examples held out from training.

## Objective

For each pair, compute the policy and frozen reference log-probability margins
(chosen minus rejected). The loss is
`softplus(-beta * (policy_margin - reference_margin))`. The implementation sums
completion-token log probabilities, including the end token, masking prompt
tokens from the loss. It caches reference margins before training. LoRA adds
a product of two learned low-rank matrices to the output projection, with
alpha equal to rank and the up projection initialized to zero.

## Hugging Face LoRA DPO

`hf-train` uses Transformers to load unquantized Safetensors, PEFT to train
LoRA adapters, and TRL for the DPO loss. It accepts a Hugging Face repository ID
or a local checkpoint directory with the configuration, tokenizer, and weight
files. Transformers loads both single-file and sharded Safetensors.

Create a Python 3.12 environment and install PyTorch 2.9.1 for your platform
using the [PyTorch install instructions](https://pytorch.org/get-started/locally/).
Use a CUDA build for production training. Then install the backend:

```sh
python3 -m venv .venv
# Install the appropriate PyTorch build into .venv first.
.venv/bin/python -m pip install -r backend/requirements.txt
cargo build --locked
```

Run a one-step check before launching a longer training run. For Llama,
accept the checkpoint's terms on Hugging Face and log in with
`.venv/bin/hf auth login` if using a gated checkpoint directly. Use
`--revision <commit>` to pin a Hub download or pass a local checkpoint path.

```sh
cargo run --locked -- hf-train --python .venv/bin/python \
  --model Qwen/Qwen3.5-9B --data examples/preferences.jsonl \
  --output qwen-adapter --max-steps 1

cargo run --locked -- hf-train --python .venv/bin/python \
  --model meta-llama/Llama-3.2-1B-Instruct --data examples/preferences.jsonl \
  --output llama-adapter --max-steps 1
```

The default is single-GPU BF16 training with gradient checkpointing. Qwen
uses text-only inputs and attaches adapters to language-model projections in
both attention types. The checkpoint's chat template formats the shared prompt history
and each assistant answer. Qwen defaults to non-thinking mode.
Use `--raw` for literal text and preserve a token boundary between the prompt
and completion. The CLI rejects pairs that cannot be split at that boundary or
that exceed `--max-length`. See `hf-train --help` for the remaining switches.
Use `--device cpu` for small smoke checks. The published Qwen checkpoint
requires substantially more memory than the offline test fixtures.
`hf-inspect --model MODEL --memory` estimates BF16 weight bytes and a lower
bound for NF4 without loading weights. CUDA training checks free memory for
one copy of the base, or two for full training and adapter warm starts.
Allow extra memory for gradients, optimizer state, activations and NF4 overhead.

The output directory contains PEFT adapter Safetensors and tokenizer files.
Use the matching base checkpoint and `PeftModel.from_pretrained(base, adapter_path)`
to reload the result. TRL scores the reference with the adapter disabled,
using the same frozen base weights.

### Training and evaluation commands

Use the same Python environment for each command. After activating the virtual
environment, the following example uses the built Rust binary and a local or
Hub checkpoint. Set `model` to the checkpoint you intend to train.

```sh
. .venv/bin/activate
dpo=target/debug/rust-dpo
model=Qwen/Qwen3.5-9B
"$dpo" hf-split --model "$model" --data examples/preferences.jsonl --out splits
"$dpo" hf-inspect --model "$model" --data splits/train.jsonl --eval-data splits/eval.jsonl --show-pair 0
"$dpo" hf-train --model "$model" --data splits/train.jsonl --eval-data splits/eval.jsonl \
  --output adapter --batch-size 1 --eval-steps 1 --save-steps 1 --precompute-reference
"$dpo" hf-eval --model "$model" --adapter adapter --data splits/eval.jsonl --out validation --generate 64
"$dpo" hf-inspect --model "$model" --run-dir adapter.run
```

* **Input.** Each pair takes a string prompt or a shared list of text messages ending
  in a user turn. Chosen and rejected answers take strings or single assistant messages.
  Use `source` for reporting and `group_id` for examples that must stay together.
  Splitting preserves original rows, including extra fields. Preflight counts
  invalid rows, repeated tokenized pairs, opposing labels and split collisions.
  Training rejects invalid rows and overlapping splits. Repeated votes retain their
  multiplicity. Keep final test prompts in a separate file.
* **Evaluation.** `pairs.jsonl` contains token counts, base and policy scores, and
  reference-relative margins. `summary.json` includes mean DPO loss, win and tie
  counts, and results by source and sequence length. `--generate N` also reports
  greedy exact match and truncation. Truncated answers receive zero exact-match
  credit. Label a retention set with its own source.
  For human comparisons, give reviewers `blind.jsonl` and collect one JSONL vote
  per item with its unique `id` and a `winner` of `a`, `b`, or `tie`. Run
  `hf-judge --report validation --ratings votes.jsonl` to compute a paired score
  and a group-bootstrap interval. Keep `answer-key.jsonl` with the evaluator.
* **Training modes.** The default trains attention LoRA adapters. Use `--full`
  for full language-model DPO with an independent reference, then pass the saved
  checkpoint as `hf-eval --policy DIR`. Use `hf-train --adapter DIR` to continue
  from a previous adapter and select `--reference base` or `--reference initial-adapter`
  (the warm-start default). These references are frozen throughout the run.
  For evaluation of a policy trained against the initial adapter, supply
  `hf-eval --adapter POLICY --reference STARTING_ADAPTER` with the same beta and
  quantization settings. Use `--reference base` for a comparison to the original base.
  `--precompute-reference` caches scores in the run directory. `--batch-size`
  and `--gradient-accumulation-steps` control the effective training batch.
* **QLoRA.** Install `bitsandbytes==0.49.2` into the backend environment and
  pass `--nf4` to train or evaluate with a 4-bit frozen base loaded from
  unquantized Safetensors. Use the same quantization mode for comparisons.
* **Validation.** With `--eval-data FILE`, use `--best` to publish the policy
  with the lowest validation loss. `--patience N` also stops after N evaluations
  without improvement. Set `--eval-steps` to the interval between evaluations.
  The best checkpoint is kept in addition to the most recent checkpoints when
  needed. Reserve a separate test split for final evaluation.
* **Recovery.** Training saves `manifest.json`, `metrics.jsonl`, and numbered
  checkpoints in `OUTPUT.run` or `--run-dir DIR`. After interruption, repeat
  the training command with `--resume-from DIR/checkpoint-STEP` using the
  latest completed checkpoint and the original total step budget. Use
  `--save-total-limit N` to keep the newest N checkpoints. Resume requires the
  same training code, matching run identity and intact checkpoint checksums.
  The worker holds a single-writer lock and publishes completed
  checkpoints and the final policy by directory rename. Completed policies and
  reports require fresh output paths. Run locking currently targets POSIX systems.
* **GGUF.** Use `hf-export --model BASE --adapter DIR --converter
  /path/to/llama.cpp/convert_hf_to_gguf.py --output policy.gguf --outtype f16`.
  The worker merges the adapter into a CPU FP32 copy and invokes the upstream
  converter. Allow RAM for the base and scratch disk for the merged Safetensors
  and GGUF. Omit `--adapter` to export a full checkpoint. Supported output types
  are `f32`, `f16`, `bf16`, and `q8_0` for architectures/tokenizers supported by
  the installed converter. GGUF is an inference export format in this CLI.

### Model profiles and verification

`backend/models.py` maps the checkpoint's model type to the Transformers loader,
chat-template options and text LoRA targets. The profiles distinguish fused Phi-3
QKV, Qwen hybrid attention, and DeepSeek/Kimi latent attention. Mixtral and
DeepSeek MoE train attention adapters while their experts and routers stay frozen.
`hf-inspect` reads the configuration without loading weights. Supplying a run
directory checks its recorded base fingerprint or revision and reports the
actual completed training operation. Qualification applies to that checkpoint
and operation. A checkpoint with custom Python can be enabled explicitly using
`--trust-remote-code` on a local copy or a pinned Hub commit.

Run the offline checks with the backend environment’s Python:

```sh
cargo build --locked
python backend/smoke_test.py target/debug/rust-dpo
python backend/workflow_test.py target/debug/rust-dpo
```

With the optional dependencies installed, add `--nf4` to the workflow test to
exercise quantized training and inference. To check GGUF export, install the
converter checkout's Python dependencies and run:

```sh
python backend/gguf_test.py target/debug/rust-dpo /path/to/llama.cpp/convert_hf_to_gguf.py
```

The smoke test exercises sharded Llama and Qwen3.5 checkpoints, adapter reload,
and frozen base parity. The workflow test covers smaller Phi, Phi-3, Gemma,
Mistral, Mixtral, DeepSeek V3 and Kimi Linear checkpoints, held-out metrics,
split leakage, checkpoint replay, cached and uncached reference parity, full
training, and both warm-start references. The GGUF test converts a trained Llama
adapter to F32 and Q8_0 and compares reloaded token IDs and logits on a fixed prompt.
Published 9B/1B checkpoints and GPU performance require separate qualification.
