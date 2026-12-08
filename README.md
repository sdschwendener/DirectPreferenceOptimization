# Direct Preference Optimization in Rust

Train a small causal byte language model on preference pairs using Direct
Preference Optimization (DPO). Update all model weights or use LoRA on the
output projection with the base weights frozen. This CPU implementation uses a
32-dimensional hidden state and is intended for learning and experimentation
with the objective. It uses its own JSON checkpoints and byte tokenizer.

## Quick start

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
