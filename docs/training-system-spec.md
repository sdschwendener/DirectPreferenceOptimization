# Evaluating and extending the DPO trainer

The Rust CLI uses Transformers, PEFT and TRL for checkpoint loading, adapters and optimization. Execution qualification records the checkpoint, training mode and hardware on which a run completed. Quality qualification compares the trained policy to its base on unseen prompts.

## Implementation status

The CLI implements training, validation, grouped splits, dataset preflight, saved-policy evaluation, blinded ratings, run manifests, resume, warm starts, architecture inspection, batching, reference caching, NF4 LoRA, full language-model DPO and GGUF export. [Command reference](../README.md)

| Test | Evidence and scope |
|---|---|
| Text LoRA on small Safetensors | Nine randomly initialized models trained on CPU using the corresponding Transformers classes. Llama and Qwen3.5 used sharded weights. Qwen updated adapters in both its recurrent and full-attention layers. Phi, Phi-3, Gemma, Mistral, Mixtral, DeepSeek V3 and Kimi Linear also changed policy logits and restored base logits when adapters were disabled. |
| Training and evaluation | Tests exercise group leakage, unequal answer lengths, LoRA and full-model reload, generation, blinded ratings, warm-start references and NF4. Replaying from step one reproduced the final tensors exactly on Llama LoRA and on full DPO with a legacy Qwen3.5 checkpoint (49 tensors). |
| Conversion | A tiny trained Llama adapter was merged and converted with llama.cpp commit `0a59041a37667478c8dd35f5b37ed264455372ef`. On one fixed prompt, the Transformers GGUF reader reproduced the token IDs. Maximum absolute logit differences were below 0.00000008 for F32 and 0.0042 for Q8_0. |
| Controlled learning task | The current backend reproduced the held-out win counts in the study below, including all four label-reversal controls. Greedy exact match remained zero. |

The tests run locally without downloading weights. [Architecture smoke test](../backend/smoke_test.py) · [Workflow tests](../backend/workflow_test.py) · [GGUF parity test](../backend/gguf_test.py) · [Controlled probe](../evaluation/preference_probe.py)

Qwen3.5 required three architecture-specific checks. Its conditional-generation checkpoint contains a vision tower and a language backbone. Text LoRA must reach the fused input projection in linear-attention layers and the separate projections in full-attention layers. Older Safetensors can put vision weights under `model.language_model.visual`, so the loader maps that prefix and checks for missing weights. Finally, some saved checkpoints declare a generic tokenizer with its own vocabulary and preprocessing. Loading a family-default tokenizer in its place discarded answer tokens on the fixture. The worker now honors that declaration and passes the same token IDs to preflight, training and evaluation. [Model profiles and loader](../backend/models.py) · [Tokenization](../backend/preferences.py)

**Open qualification work.** Run the two published checkpoints on their own tokenizers and weights, record GPU peak memory and throughput at representative lengths, and measure target-task and retention quality on independent prompts. Family tests qualify the exercised architecture and operation. Additional variants, publisher templates, proprietary checkpoint code and other GGUF converters require their own evidence. The current evaluator provides exact match, preference scores and human ratings. External benchmark suites and automated judges require integration.

## Original baseline study

The evaluation used the working tree based on commit `9435e2d`, including the Hugging Face backend added after that commit. The Rust tests passed (3/3). The checkout contains a native byte-model trainer and a separate HF path. The native `score` reads the byte model’s JSON format. HF training resolves the Hub revision, validates the prompt boundary and sequence length, loads Safetensors, and saves PEFT adapters and a tokenizer. Its trainer receives only a training dataset. It emits step metrics to the console and checks that at least one step completed with finite mean loss. [Rust command dispatch](../src/main.rs) · [HF worker](../backend/train.py) · [Recorded dependencies](../backend/requirements.txt)

### Controlled evaluation

We tested the real Rust → TRL → PEFT → reload path on randomly initialized, two-layer Llama and hybrid Qwen3.5 models. Each training split had eight prompts: four marker tokens paired with two cues. One cue favors “good” over “bad” and the other favors “bad” over “good”. The test split used four different marker tokens with the same two cues. The tokenizer distinguished all 16 prompts. Both alternatives were one token plus EOS, so length alone could not solve the task.

For each architecture and two base initializations (17 and 42), we trained on the intended labels and on their reversal. We scored **all** runs against the original held-out labels. Each ran 32 optimizer steps on CPU FP32 with rank 4, learning rate 0.01, beta 0.1 and the worker’s fixed training seed 42. These deliberately small fixtures and settings test the direction of the update. The test prompts share one rule and are evaluated repeatedly across runs. Treat counts as descriptive, without extrapolating a population win rate.

**Held-out results.** Counts use the same eight prompts per initialization. The margin change is the mean change in chosen-minus-rejected log probability, measured in nats for the intended-label run.

| Fixture | Base seed | Base wins | Intended-label wins | Reversed-label wins | Margin change | Intended-label greedy exact |
|---|---:|---:|---:|---:|---:|---:|
| Llama | 17 | 4/8 | 8/8 | 0/8 | +0.434 | 0/8 |
| Llama | 42 | 4/8 | 7/8 | 0/8 | +0.337 | 0/8 |
| Qwen3.5 | 17 | 4/8 | 8/8 | 0/8 | +0.322 | 0/8 |
| Qwen3.5 | 42 | 4/8 | 8/8 | 0/8 | +0.553 | 0/8 |

The label-reversal control flipped the direction of the mean update in all four comparisons. Base and tuned greedy exact match stayed at zero. For Qwen seed 42, the tuned model ranked the preferred answer higher on 8/8 pairs while only 7/8 margins improved over the base. Raw ranking accuracy, reference-relative accuracy and generation success answer different questions.

As a separate scoring check, a three-token chosen completion and a two-token rejected completion produced TRL mask counts of 3 and 2 on both architectures. The independent scorer and TRL's frozen-reference scorer agreed within 0.000001 nats on the two sequence scores in each case (CPU FP32). This checks the mask and shift on a concrete unequal-length example. Production tokenizer parity is still part of checkpoint qualification.

A raw ranking win means the model assigns the chosen completion a higher summed log probability. A relative win means this margin increased over the reference. The probe scores the answer and EOS after the prompt, using an independent shifted log-softmax calculation. Greedy exact match requires the desired token and EOS to each be the most likely next token over the entire vocabulary. The disabled adapter had to reproduce the original base’s held-out scores within absolute tolerance 0.00001 in every run. [Diagnostic](../evaluation/preference_probe.py) · [Train and held-out measurements](../evaluation/preference_probe_results.jsonl)

Reproduce from the repository root after installing the README dependencies:

```sh
cargo build --locked
python evaluation/preference_probe.py target/debug/rust-dpo > results.jsonl
```

**Coverage limit.** No published target weights or CUDA GPU were available here. Both Hub config requests returned a proxy denial. The publisher lists Qwen3.5-9B, and Meta documents Llama 3.2 1B as a text model with a distinct instruction-tuned variant. Neither publisher’s benchmark scores measure an adapter produced by this repository. Quality, throughput and peak VRAM for those two real checkpoints remain open measurements. [Qwen release](https://github.com/QwenLM/Qwen3.5/blob/2ea10dc725823bf7c3e21ce8557cbe15245132ae/README.md) · [Meta model card](https://github.com/meta-llama/llama-models/blob/0e0b8c519242d5833d8c11bffc1232b77ad7f301/models/llama3_2/MODEL_CARD.md)

## Gaps identified in the original baseline

| Priority | What the current system does | Missing capability and consequence |
|---|---|---|
| First | Optimizes the pairwise loss and reports training-batch metrics. | An HF base-vs-adapter evaluator, fixed validation/test splits and a generation comparison. Training loss cannot establish improved responses. |
| First | Reads three nonblank strings per row and detects identical tokenized alternatives. A live probe accepted an exact duplicate and a contrary label for the same pair (3/3 rows). A user-message array was rejected. | Dataset provenance, group-aware splits, conflict/duplicate counts, structured conversations and an inspectable completion mask. Repeated prompts can inflate results and contradictory votes can cancel. Preserve repeated independent annotations explicitly when intended. |
| First | Resolves a base revision and stores a separate adapter. Uses a temporary trainer directory and disables checkpoint saving. | Durable metrics, a run manifest and resumable optimizer/scheduler/RNG state. An interrupted run currently loses training progress. Failure during final output writing can leave an incomplete directory. |
| Next | Uses one pair per device step, optional gradient accumulation, and a single-device BF16 or CPU FP32 path. Text-only Qwen disables thinking in its chat template. | Measured memory and tokens/s for the target hardware, coverage across realistic lengths, explicit template-mode provenance and verified checkpoints. Fixture results cannot provide a GPU budget. |
| Later | Selects three model-type entries with family-specific LoRA targets. The HF path uses an unquantized base and always creates a fresh adapter. | Qualification by revision and operation, warm-start/reference semantics, and optional memory-saving modes. The Rust prototype’s full-weight training does not establish HF full fine-tuning support. |

The original DPO implementation distinguishes policy and reference completion scores and calculates a reward margin from their **difference of differences**. Its workflow includes evaluation on held-out examples and optional sampling. TRL exposes conversational preference formats and logs reward accuracy. Those upstream capabilities make evaluation and multi-turn inputs feasible without implementing a second optimizer. [DPO authors’ objective](https://github.com/eric-mitchell/direct-preference-optimization/blob/f8b8c0f49dc92a430bae41585f9d467d3618fe2f/trainers.py#L45-L115) · [Authors’ workflow](https://github.com/eric-mitchell/direct-preference-optimization/blob/f8b8c0f49dc92a430bae41585f9d467d3618fe2f/README.md) · [TRL 1.0 DPO documentation](https://github.com/huggingface/trl/blob/v1.0.0/docs/source/dpo_trainer.md)

PEFT specifies the base identity and adapter files needed for inference. Transformers supports restoring trainer state from a checkpoint. An inference reload and a faithful training restart therefore require different acceptance tests. [PEFT checkpoint format](https://github.com/huggingface/peft/blob/v0.18.1/docs/source/developer_guides/checkpoint.md) · [Transformers Trainer](https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/trainer.py)

## Development path and proposed specification

### 1. Establish the evaluation contract

**Deliverable.** Add `hf-eval --model BASE [--adapter DIR] --data FILE --out DIR` and `hf-train --eval-data FILE`. The standalone command must evaluate a saved adapter in a fresh process, on the same inputs as its base. Keep final test data outside training and checkpoint selection. Add a data preflight that accepts the existing string triples and a shared list of chat messages with two assistant continuations. Record the rendering mode and validate each prefix against both complete dialogues, including special tokens. Report length percentiles, invalid rows, repeated pairs and opposing labels. Split by prompt/conversation or source group before sampling. Use stable IDs and report cross-split collisions.

**Metric contract.** Let `s(m,a)` be the sum of next-token log probabilities for answer tokens, including the terminator produced by the selected template. Exclude prompt and padding. Let `M(m) = s(m,chosen) − s(m,rejected)` and `D = M(policy) − M(reference)`. Write per-pair scores, token counts, group IDs and tie flags to JSONL. Write counts, mean `softplus(−beta × D)`, raw ranking accuracy, relative win rate, mean chosen and rejected score changes, and base/tuned results by source and length to summary JSON. State tie handling and denominators. Pairwise DPO is unnormalized by length. Length-normalized diagnostics may be added under separate names.

**Acceptance.** Test raw and templated data, unequal lengths, padding, EOS, multi-turn history and a label swap. Compare scores and masks against pinned TRL on a hand-inspected fixture for each loader. With an unchanged policy, the relative margins are zero, DPO loss is ln(2) and every pair is a relative tie. Reversing one evaluation pair negates both margins. The same split ID cannot occur in train and test. Reuse the offline probe in CI to catch changes to the sign of the update and verify reload.

### 2. Qualify the published checkpoints and measure usefulness

**Execution gate.** Start with `meta-llama/Llama-3.2-1B-Instruct`, then `Qwen/Qwen3.5-9B`. Pin model and tokenizer revisions. Use the actual publisher chat template, single-GPU BF16 and a text-only preference set. Run the first batch against an independently calculated completion mask/score, train, reload in a fresh process and compare logits before and after reload at a measured dtype-appropriate tolerance. Confirm that trainable tensors are the intended LoRA projections, including Qwen’s two attention types, and that disabling the adapter restores the reference. Record hardware, peak allocated and reserved memory, tokens/s and tested context lengths. On an OOM record the failed length and batch configuration. Keep the passed and failed combinations in the compatibility record.

**Quality gate.** Pick an intended use case and rubric before fitting. Assemble representative preference pairs with source IDs and a separate set of prompts for generation. Use validation to select beta, learning rate and stopping step under a fixed trial budget. Freeze the selected adapter before evaluating the final test set. Compare the base instruction model and tuned model using the same template, decoding settings and token budget. Include an existing SFT baseline when the training pipeline has one. Keep Qwen thinking mode identical for each paired comparison.

Report blinded wins, ties and losses for generated answers, the score `(wins + 0.5 × ties) / N`, paired prompt-group bootstrap intervals, output lengths and truncation rates. Randomize presentation order, repeat a subset with sides swapped, and have a human audit judge disagreements. For deterministic tasks use a task verifier, such as exact field validity or unit tests. Run at least one relevant retention task under a pinned task definition with the same prompts and settings for both models. Prespecify a meaningful improvement and acceptable retention loss with the dataset owner before collecting test results. Call the result inconclusive if uncertainty spans the acceptance boundary. AlpacaEval documents length and order effects in judged comparisons. The LM Evaluation Harness provides repeatable task and few-shot settings. [AlpacaEval methodology](https://github.com/tatsu-lab/alpaca_eval/blob/cd543a149df89434d8a54582c0151c0b945c3d20/README.md) · [LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness/blob/4490c7bfd2444febf50103c5b607927ae80ea80b/README.md)

### 3. Make longer runs recoverable and comparable

This work can start alongside checkpoint qualification and should land before expensive sweeps. Add a durable run directory with versioned `manifest.json`, append-only step/eval metrics, periodic training checkpoints and a separately reloadable final adapter. Record resolved revision or local weight hashes, tokenizer/template fingerprint, dataset and split fingerprints, model type, exact target modules, reference identity, backend versions, seed, beta, optimizer settings, dtype and hardware. Surface train/eval batch sizes, evaluation cadence, save cadence and `--resume-from`. Preserve the fixed reference if continuing training from an adapter; make the choice between the original base and the initial adapted policy explicit.

**Acceptance.** Interrupt after a completed checkpoint and resume with the same step budget. On a deterministic CPU fixture, compare step count, learning-rate sequence, final evaluation scores and parameters with an uninterrupted run. Validate run identity on resume, publish checkpoints atomically, and exercise an interrupted final save. A fresh process must regenerate the summary from the saved artifacts without accessing a mutable Hub branch.

### 4. Extend model coverage and efficiency from measured bottlenecks

Add `hf-inspect` backed by versioned compatibility records keyed by model type, checkpoint revision, modality, dtype, backend and operation. Separate detected configurations, fixture-tested architectures and published-checkpoint runs. Reuse existing profiles for distills when the underlying architecture matches. For Microsoft Phi, Google Gemma, Mistral, DeepSeek and Moonshot Kimi, start each distinct architecture with loader and tokenizer checks, target-module coverage, an update, reference parity and reload. Mixture-of-experts variants also need checks for expert routing and which trainable expert projections actually receive gradients. Keep passed capabilities scoped to their tested modality and mode.

Use measured 9B VRAM and time per step to choose the next optimization. Options include cached reference scores keyed by reference, data and preprocessing fingerprints, configurable batching, or NF4 QLoRA. Test cached/uncached score parity and invalidate on a template or reference change. For QLoRA compare memory, throughput, stable gradients and quality against the BF16 baseline on identical data. QLoRA’s published results demonstrate a mechanism for training adapters through a frozen quantized base. They do not establish memory or quality for Qwen3.5 DPO. [QLoRA authors’ implementation](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/README.md) · [TRL reference-score options and restrictions](https://github.com/huggingface/trl/blob/v1.0.0/docs/source/dpo_trainer.md)

Treat full-parameter HF DPO and GGUF export as separate operations with their own evidence. Full training needs an independently frozen reference or verified precomputed scores. For GGUF, qualify the merged HF model first, convert only supported architectures, then compare tokenizer IDs, completion scores and target-task quality before and after conversion and quantization. Direct quantized GGUF training would need a training-capable backend. [llama.cpp HF converter](https://github.com/ggml-org/llama.cpp/blob/0a59041a37667478c8dd35f5b37ed264455372ef/convert_hf_to_gguf.py)

**First release criterion.** Ship a revision-specific compatibility report and a base-versus-adapter quality report for each of the two milestone checkpoints. A working trainer may earn an execution pass even when a particular adapter has inconclusive or negative quality results. Report those outcomes independently.
