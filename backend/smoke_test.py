"""Run the Rust CLI on offline tiny Llama and Qwen3.5 Safetensors checkpoints."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import torch
from models import Checkpoint
from peft import PeftModel
from safetensors.torch import load_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
    Qwen3_5Config,
    Qwen3_5ForConditionalGeneration,
)


def make_tokenizer():
    tokens = ["[UNK]", "[PAD]", "[EOS]", "user", "assistant", "question", "good", "bad"]
    tokenizer = Tokenizer(
        WordLevel(dict(zip(tokens, range(len(tokens)))), unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        pad_token="[PAD]",
        eos_token="[EOS]",
        chat_template=(
            "{% for m in messages %}{{ m.role }} {{ m.content }} "
            "{% if m.role == 'assistant' %}{{ eos_token }}{% endif %}{% endfor %}"
            "{% if add_generation_prompt %}assistant {% endif %}"
        ),
    )


def checkpoints():
    text = {
        "vocab_size": 32,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "eos_token_id": 2,
        "pad_token_id": 1,
    }
    yield "llama", LlamaForCausalLM(LlamaConfig(**text)), AutoModelForCausalLM
    qwen = Qwen3_5Config(
        text_config=dict(
            **text,
            layer_types=["linear_attention", "full_attention"],
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
        ),
        vision_config={
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "out_hidden_size": 32,
            "num_position_embeddings": 16,
        },
    )
    yield "qwen3_5", Qwen3_5ForConditionalGeneration(qwen), AutoModelForImageTextToText


def main(binary):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    tokenizer = make_tokenizer()
    env = dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1")
    with TemporaryDirectory() as directory:
        root = Path(directory)
        data = root / "preferences.jsonl"
        data.write_text(
            json.dumps({"prompt": "question", "chosen": "good", "rejected": "bad"})
            + "\n"
        )
        inputs = tokenizer("user question assistant good", return_tensors="pt")
        for name, model, loader in checkpoints():
            base, output = root / name, root / f"{name}-adapter"
            model.save_pretrained(base, max_shard_size="40KB")
            tokenizer.save_pretrained(base)
            assert (base / "model.safetensors.index.json").is_file()
            subprocess.run(
                [
                    binary,
                    "hf-train",
                    "--model",
                    str(base),
                    "--data",
                    str(data),
                    "--output",
                    str(output),
                    "--python",
                    sys.executable,
                    "--device",
                    "cpu",
                    "--max-steps",
                    "1",
                    "--rank",
                    "2",
                    "--learning-rate",
                    "0.01",
                ],
                check=True,
                env=env,
            )
            weights = load_file(output / "adapter_model.safetensors")
            updated = [
                key
                for key, value in weights.items()
                if "lora_B" in key and torch.count_nonzero(value)
            ]
            assert updated and not any("visual" in key for key in weights)
            if name == "qwen3_5":
                assert any("linear_attn" in key for key in updated)
                assert any("self_attn" in key for key in updated)
                legacy = root / "legacy-qwen"
                legacy_weights = {
                    key.replace("model.visual.", "model.language_model.visual."): weight
                    for key, weight in model.state_dict().items()
                }
                model.save_pretrained(
                    legacy, state_dict=legacy_weights, save_original_format=False
                )
                restored = Checkpoint(str(legacy)).load("cpu").state_dict()
                # Full training must keep float32 weights on CUDA. Loading does not
                # move weights to the device, so a CPU-only machine can check this.
                with (
                    mock.patch("torch.cuda.is_available", return_value=True),
                    mock.patch("torch.cuda.is_bf16_supported", return_value=True),
                ):
                    lora = Checkpoint(str(base)).load("cuda")
                    full = Checkpoint(str(base)).load("cuda", master=True)
                assert {p.dtype for p in lora.parameters()} == {torch.bfloat16}
                assert {p.dtype for p in full.parameters()} == {torch.float32}
                for key, weight in model.state_dict().items():
                    torch.testing.assert_close(restored[key], weight, atol=0, rtol=0)
            reloaded = PeftModel.from_pretrained(
                loader.from_pretrained(base, use_safetensors=True), output
            ).eval()
            with torch.no_grad():
                original = model.eval()(**inputs).logits
                tuned = reloaded(**inputs).logits
                with reloaded.disable_adapter():
                    torch.testing.assert_close(reloaded(**inputs).logits, original)
                assert not torch.equal(tuned, original)
            print(
                f"{name}: verified DPO update, frozen reference and PEFT reload",
                flush=True,
            )


if __name__ == "__main__":
    main(sys.argv[1])
