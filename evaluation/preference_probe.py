"""Offline DPO diagnostic. Run with the backend Python and pass the built Rust binary."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch
from peft import PeftModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from smoke_test import checkpoints, make_tokenizer


def pairs(markers):
    return [
        {"prompt": f"{marker} {cue}", "chosen": chosen, "rejected": rejected}
        for marker in markers
        for cue, chosen, rejected in [("left", "good", "bad"), ("right", "bad", "good")]
    ]


@torch.inference_mode()
def measure(model, tokenizer, examples):
    model.eval()
    scores, exact = [], []
    for row in examples:
        context = [{"role": "user", "content": row["prompt"]}]
        prefix = tokenizer.apply_chat_template(context, add_generation_prompt=True)["input_ids"]
        answer_scores = []
        for field in ("chosen", "rejected"):
            messages = context + [{"role": "assistant", "content": row[field]}]
            ids = tokenizer.apply_chat_template(messages)["input_ids"]
            assert ids[:len(prefix)] == prefix
            tokens = torch.tensor([ids])
            logits = model(input_ids=tokens, use_cache=False).logits[0, len(prefix)-1:-1].float()
            labels = tokens[0, len(prefix):]
            answer_scores.append(logits.log_softmax(-1).gather(1, labels[:, None]).sum().item())
            if field == "chosen":
                # Greedy exactly matches the entire answer iff each gold-prefix argmax agrees.
                exact.append(torch.equal(logits.argmax(-1), labels))
        scores.append(answer_scores)
    return torch.tensor(scores, dtype=torch.float64), sum(exact)


def summarize(policy_result, base_result):
    policy, exact = policy_result
    base, base_exact = base_result
    margin = policy[:, 0] - policy[:, 1]
    base_margin = base[:, 0] - base[:, 1]
    delta = margin - base_margin
    return dict(n=len(delta), base_wins=int((base_margin > 0).sum()),
                policy_wins=int((margin > 0).sum()), relative_wins=int((delta > 0).sum()),
                base_exact=base_exact, policy_exact=exact,
                chosen_delta=float((policy[:, 0] - base[:, 0]).mean()),
                rejected_delta=float((policy[:, 1] - base[:, 1]).mean()),
                margin_delta=float(delta.mean()),
                dpo_loss=float(torch.nn.functional.softplus(-0.1 * delta).mean()))


def main(binary):
    torch.set_num_threads(1)
    train = pairs(["id0", "id1", "id2", "id3"])
    test = pairs(["id4", "id5", "id6", "id7"])
    tokenizer = make_tokenizer()
    tokenizer.add_tokens(["left", "right", *(f"id{i}" for i in range(8))])
    assert len({tuple(tokenizer(row["prompt"]).input_ids) for row in train + test}) == 16
    splits = {"train": train, "held_out": test}
    env = dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for seed in (17, 42):
            torch.manual_seed(seed)
            for name, model, loader in checkpoints():
                base = root / f"{name}-{seed}"
                model.save_pretrained(base, max_shard_size="40KB")
                tokenizer.save_pretrained(base)
                baseline = {s: measure(model, tokenizer, rows) for s, rows in splits.items()}
                for control in ("original", "reversed"):
                    fitted = train if control == "original" else [
                        dict(prompt=r["prompt"], chosen=r["rejected"], rejected=r["chosen"]) for r in train
                    ]
                    data = root / "train.jsonl"
                    data.write_text("".join(json.dumps(row) + "\n" for row in fitted))
                    output = root / f"{name}-{seed}-{control}"
                    subprocess.run(
                        [binary, "hf-train", "--model", str(base), "--output", str(output),
                         "--data", str(data), "--device", "cpu", "--python", sys.executable,
                         "--rank", "4", "--learning-rate", "0.01", "--beta", "0.1",
                         "--max-steps", "32"],
                        check=True, stdout=sys.stderr, env=env,
                    )
                    adapter = PeftModel.from_pretrained(loader.from_pretrained(base), output)
                    with adapter.disable_adapter():
                        frozen, _ = measure(adapter, tokenizer, test)
                        torch.testing.assert_close(frozen, baseline["held_out"][0], rtol=0, atol=1e-5)
                    result = {s: summarize(measure(adapter, tokenizer, rows), baseline[s])
                              for s, rows in splits.items()}
                    direction = 1 if control == "original" else -1
                    assert direction * result["held_out"]["margin_delta"] > 0
                    print(json.dumps(dict(model=name, seed=seed, labels=control, **result)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    main(parser.parse_args().binary)
