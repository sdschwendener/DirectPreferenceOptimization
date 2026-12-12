"""Train and export a tiny Llama with a supplied llama.cpp converter."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from peft import PeftModel
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
)


def run(binary, converter, root):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    base, adapter = root / "base", root / "adapter"
    vocab = ["<unk>", "<s>", "</s>", "<pad>", "▁", *"abcdefghijklmnopqrstuvwxyz"]
    tokenizer = Tokenizer(
        models.BPE(
            vocab={v: i for i, v in enumerate(vocab)},
            merges=[],
            unk_token="<unk>",
            byte_fallback=True,
        )
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace()
    tokenizer.decoder = decoders.Sequence(
        [decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()]
    )
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="<pad>",
    )
    tok.save_pretrained(base)
    LlamaForCausalLM(
        LlamaConfig(
            vocab_size=len(tok),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
        )
    ).save_pretrained(base)
    data = root / "train.jsonl"
    data.write_text('{"prompt":"question","chosen":" good","rejected":" bad"}\n')

    def cli(action, *args):
        subprocess.run(
            [binary, action, "--python", sys.executable, "--model", base, *args],
            env=dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1"),
            check=True,
        )

    cli(
        "hf-train",
        "--data",
        data,
        "--output",
        adapter,
        "--device",
        "cpu",
        "--max-steps",
        "2",
        "--learning-rate",
        "0.01",
        "--raw",
    )
    model = PeftModel.from_pretrained(
        AutoModelForCausalLM.from_pretrained(base), adapter
    ).eval()
    text = "some good question"
    ids = tok(text, return_tensors="pt").input_ids
    with torch.inference_mode():
        expected = model(input_ids=ids).logits
        with model.disable_adapter():
            assert not torch.equal(expected, model(input_ids=ids).logits)
    for precision, tolerance in (("f32", 1e-5), ("q8_0", 0.01)):
        gguf = root / (precision + ".gguf")
        cli(
            "hf-export",
            "--adapter",
            adapter,
            "--outtype",
            precision,
            "--converter",
            converter,
            "--output",
            gguf,
        )
        converted_tok = AutoTokenizer.from_pretrained(root, gguf_file=gguf.name)
        torch.testing.assert_close(
            converted_tok(text, return_tensors="pt").input_ids, ids
        )
        reloaded = AutoModelForCausalLM.from_pretrained(
            root, gguf_file=gguf.name
        ).eval()
        with torch.inference_mode():
            actual = reloaded(input_ids=ids).logits
        torch.testing.assert_close(expected, actual, rtol=0, atol=tolerance)
        print(
            f"{precision} max absolute logit difference: {(actual - expected).abs().max().item():.8g}",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("converter", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        run(args.binary.resolve(), args.converter.resolve(), Path(tmp))
