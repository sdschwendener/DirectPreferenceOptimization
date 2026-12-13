"""Exercise trainer state, dataset boundaries, generation and profile coverage offline."""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from peft import PeftModel
from preferences import encode
from safetensors.torch import load_file
from smoke_test import checkpoints, make_tokenizer
from tokenizers.processors import TemplateProcessing
from transformers import AutoConfig, AutoModelForCausalLM


def family_checkpoints():
    common = {
        "vocab_size": 32,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 128,
        "pad_token_id": 1,
        "bos_token_id": 0,
        "eos_token_id": 2,
    }
    configs = {
        "phi": {"partial_rotary_factor": 0.5},
        "phi3": {"original_max_position_embeddings": 128},
        "gemma": {"head_dim": 8},
        "mistral": {},
        "mixtral": {"num_local_experts": 2, "num_experts_per_tok": 1},
        # MLA expands KV into one head per query head before entering SDPA.
        "deepseek_v3": {
            "num_key_value_heads": 4,
            "q_lora_rank": None,
            "kv_lora_rank": 8,
            "qk_nope_head_dim": 4,
            "qk_rope_head_dim": 4,
            "v_head_dim": 8,
            "n_routed_experts": 2,
            "n_shared_experts": 1,
            "num_experts_per_tok": 1,
            "n_group": 1,
            "topk_group": 1,
            "first_k_dense_replace": 1,
            "moe_intermediate_size": 16,
        },
    }
    configs["kimi_linear"] = {
        "num_key_value_heads": 4,
        "linear_head_dim": 8,
        "linear_num_heads": 4,
        "kv_lora_rank": 8,
        "qk_rope_head_dim": 4,
        "qk_nope_head_dim": 4,
        "v_head_dim": 8,
        "num_local_experts": 2,
        "num_experts_per_tok": 1,
        "moe_intermediate_size": 16,
        "layer_types": ["linear_attention", "full_attention"],
        "mlp_layer_types": ["dense", "sparse"],
    }
    for family, overrides in configs.items():
        yield (
            family,
            AutoModelForCausalLM.from_config(
                AutoConfig.for_model(family, **(common | overrides))
            ),
        )


def exercise(root, binary, nf4=False):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    tok = make_tokenizer()
    tok.add_tokens(["one", "two", "three"])
    auto_eos = make_tokenizer()
    auto_eos.backend_tokenizer.post_processor = TemplateProcessing(
        single="$A [EOS]", special_tokens=[("[EOS]", auto_eos.eos_token_id)]
    )
    raw_row = {"prompt": "question ", "chosen": "good", "rejected": "bad[EOS]"}
    encoded = encode(raw_row, auto_eos, None, True, 32)
    for field, word in (
        ("prompt_ids", "question"),
        ("chosen_ids", "good"),
        ("rejected_ids", "bad"),
    ):
        expected = [auto_eos.convert_tokens_to_ids(word)]
        if field != "prompt_ids":
            expected.append(auto_eos.eos_token_id)
        assert encoded[field] == expected

    def cli(label, *args, fails=False):
        run = subprocess.run(
            [str(binary), *map(str, args), "--python", sys.executable],
            env=dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1"),
            capture_output=True,
            check=False,
            text=True,
        )
        if bool(run.returncode) != fails:
            raise AssertionError(
                f"{label} failed: {run.stdout[-1000:]}\n{run.stderr[-2000:]}"
            )
        print(label, flush=True)
        return run.stdout

    def data(name, rows):
        path = root / (name + ".jsonl")
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return path

    row = {
        "prompt": "one question",
        "chosen": "good",
        "rejected": "bad",
        "source": "target",
    }
    training = data(
        "train",
        [
            row,
            dict(row, prompt="two", chosen="bad", rejected="good question"),
            dict(row, prompt="one two"),
        ],
    )
    validation = data(
        "validation",
        [
            dict(row, prompt="three"),
            dict(
                row,
                source="retention",
                prompt=[
                    {"role": "user", "content": "two"},
                    {"role": "assistant", "content": "good"},
                    {"role": "user", "content": "one"},
                ],
            ),
        ],
    )
    dirty = data(
        "dirty",
        [row, row, dict(row, chosen="bad", rejected="good"), dict(row, chosen="bad")],
    )

    def save(name, model):
        model.save_pretrained(root / name, max_shard_size="40KB")
        tok.save_pretrained(root / name)

    def train(family, name, *extra, pairs=training):
        cli(
            name,
            "hf-train",
            "--model",
            root / family,
            "--output",
            root / name,
            "--device",
            "cpu",
            "--data",
            pairs,
            "--learning-rate",
            "0.01",
            "--max-steps",
            "3",
            "--save-steps",
            "1",
            *extra,
        )

    for name, model in family_checkpoints():
        save(name, model)
        train(name, name + "-lora", "--batch-size", "2")
        weights = load_file(root / (name + "-lora") / "adapter_model.safetensors")
        assert any("lora_B" in k and v.count_nonzero() for k, v in weights.items()), (
            name
        )
        # Reload over a separate copy and verify the reference and the policy.
        tuned = PeftModel.from_pretrained(
            AutoModelForCausalLM.from_pretrained(root / name), root / (name + "-lora")
        ).eval()
        inputs = tok("one question good", return_tensors="pt").input_ids
        with torch.inference_mode():
            base_logits = model.eval()(input_ids=inputs).logits
            with tuned.disable_adapter():
                torch.testing.assert_close(tuned(input_ids=inputs).logits, base_logits)
            assert not torch.equal(tuned(input_ids=inputs).logits, base_logits), name

    split = root / "split"
    cli(
        "grouped split",
        "hf-split",
        "--model",
        root / "phi",
        "--data",
        training,
        "--out",
        split,
    )
    assert len((split / "train.jsonl").read_text().splitlines()) == 2
    assert len((split / "eval.jsonl").read_text().splitlines()) == 1

    for name, model, _ in checkpoints():
        save(name, model)
    cmd = [
        "--batch-size",
        "3",
        "--eval-steps",
        "1",
        "--eval-data",
        validation,
        "--precompute-reference",
    ]
    train("llama", "adapter", *cmd)
    inspect = json.loads(
        cli(
            "preflight",
            "hf-inspect",
            "--memory",
            "--model",
            root / "llama",
            "--data",
            dirty,
            "--eval-data",
            training,
            "--run-dir",
            root / "adapter.run",
        )
    )
    assert (
        inspect["data"]["duplicate_rows"] == inspect["data"]["conflicting_pairs"] == 1
    )
    assert len(inspect["data"]["invalid"]) == 1 and inspect["overlap"]["prompt_id"] == 1
    assert inspect["execution"]["steps"] == 3
    assert inspect["weight_memory"]["bf16_bytes"] == 20640 * 2
    assert (root / "adapter.run/metrics.jsonl").read_text().count('"eval_loss"') == 3
    cli(
        "split leakage",
        "hf-train",
        "--model",
        root / "llama",
        "--data",
        training,
        "--eval-data",
        training,
        "--output",
        root / "bad",
        fails=True,
    )

    # Replay the state available at the first completed checkpoint in a fresh process.
    def check_replay(family, name, filename, flags):
        run = root / (name + ".run")
        replay = root / (name + "-replay.run")
        replay.mkdir()
        for item in run.iterdir():
            if item.is_file():
                shutil.copy(item, replay / item.name)
        shutil.copytree(run / "checkpoint-1", replay / "checkpoint-1")
        train(
            family, name + "-replay", *flags, "--resume-from", replay / "checkpoint-1"
        )
        original = load_file(root / name / filename)
        restored = load_file(root / (name + "-replay") / filename)
        losses = [
            json.loads((p / "execution.json").read_text())["metrics"]["train_loss"]
            for p in (run, replay)
        ]
        assert losses[0] == losses[1]
        metrics = json.loads((replay / "execution.json").read_text())["metrics"]
        assert math.isclose(
            metrics["train_steps_per_second"] * metrics["train_runtime"], 2
        )
        assert original.keys() == restored.keys()
        for key in original:
            torch.testing.assert_close(original[key], restored[key], atol=0, rtol=0)
        return original

    original = check_replay("llama", "adapter", "adapter_model.safetensors", cmd)
    # Opposing validation preferences should select step 1 and stop at step 2.
    opposite = dict(row, prompt="three question", chosen="bad", rejected="good")
    train(
        "llama",
        "early",
        "--eval-data",
        data("opposite", [opposite]),
        "--eval-steps",
        "1",
        "--patience",
        "1",
        "--save-total-limit",
        "1",
        pairs=data("single", [row]),
    )
    run = root / "early.run"
    result = json.loads((run / "execution.json").read_text())
    assert (result["best_step"], result["steps"]) == (1, 2)
    filename = "adapter_model.safetensors"
    selected = load_file(root / "early" / filename)
    torch.testing.assert_close(selected, load_file(run / "checkpoint-1" / filename))
    assert (run / "checkpoint-2" / filename).exists()
    # Two microbatches of 2 and 1 pairs must match a batch of 3.
    train(
        "llama",
        "uncached",
        "--batch-size",
        "2",
        "--gradient-accumulation-steps",
        "2",
        "--save-total-limit",
        "1",
    )
    assert [p.name for p in (root / "uncached.run").glob("checkpoint-*")] == [
        "checkpoint-3"
    ]
    uncached = load_file(root / "uncached" / "adapter_model.safetensors")
    for key in original:
        torch.testing.assert_close(original[key], uncached[key], atol=1e-6, rtol=1e-5)
    if nf4:
        train(
            "llama",
            "quantized-adapter",
            "--nf4",
            "--precompute-reference",
            "--eval-data",
            validation,
        )
        cli(
            "nf4 reload and inference",
            "hf-eval",
            "--nf4",
            "--model",
            root / "llama",
            "--device",
            "cpu",
            "--adapter",
            root / "quantized-adapter",
            "--data",
            validation,
            "--out",
            root / "nf4-report",
            "--generate",
            "2",
        )
        assert (
            json.loads((root / "nf4-report" / "summary.json").read_text())["pairs"] == 2
        )

    for ref in ("base", "initial-adapter"):
        train("llama", "warm-" + ref, "--adapter", root / "adapter", "--reference", ref)
    train("qwen3_5", "full", "--full", "--precompute-reference")
    check_replay(
        "qwen3_5", "full", "model.safetensors", ["--full", "--precompute-reference"]
    )
    for label, family, flags in [
        ("base", "llama", []),
        ("lora", "llama", ["--adapter", root / "adapter"]),
        (
            "warm",
            "llama",
            [
                "--adapter",
                root / "warm-initial-adapter",
                "--reference",
                root / "adapter",
            ],
        ),
        ("full", "qwen3_5", ["--policy", root / "full"]),
    ]:
        out = root / ("report-" + label)
        cli(
            "eval-" + label,
            "hf-eval",
            "--model",
            root / family,
            "--out",
            out,
            "--device",
            "cpu",
            "--data",
            validation,
            "--generate",
            "2",
            *flags,
        )
        report = json.loads((out / "summary.json").read_text())
        assert "retention" in report["by_source"] and report["pairs"] == 2
        if label == "base":
            assert report["margin_change"]["tie"] == 2 and math.isclose(
                report["mean_loss"], math.log(2)
            )
        if label == "warm":
            assert (
                report["reference"]
                == json.loads((root / "report-lora/summary.json").read_text())["policy"]
            )
            cli(
                "wrong report",
                "hf-judge",
                "--report",
                out,
                "--ratings",
                root / "votes.jsonl",
                fails=True,
            )
        items = (out / "blind.jsonl").read_text().splitlines()
        ratings = data(
            "votes", [{"id": json.loads(item)["id"], "winner": "tie"} for item in items]
        )
        judged = json.loads(
            cli("judge-" + label, "hf-judge", "--report", out, "--ratings", ratings)
        )
        assert judged["ties"] == 2 and judged["score"] == 0.5


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument(
        "--nf4", action="store_true", help="exercise the optional bitsandbytes backend"
    )
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        exercise(Path(tmp), args.binary.resolve(), args.nf4)
