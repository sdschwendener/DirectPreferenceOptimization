"""Evaluate a fixed set of prompts against both the base and a saved policy."""

import gc
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from uuid import uuid4

import torch
from models import Checkpoint, adapter_digest
from preferences import encode
from runs import publish_directory, write_json


@torch.inference_mode()
def score_rows(model, tok, rows, device, budget):
    if not getattr(model, "is_loaded_in_4bit", False):
        model.to(device)
    model.eval()
    scores = []
    for row in rows:
        prefix = row["prompt_ids"]
        result = {}
        for field in ("chosen", "rejected"):
            ids = torch.tensor([prefix + row[field + "_ids"]], device=device)
            logits = (
                model(input_ids=ids, use_cache=False)
                .logits[0, len(prefix) - 1 : -1]
                .float()
            )
            labels = ids[0, len(prefix) :]
            score = logits.log_softmax(-1).gather(1, labels[:, None]).sum().item()
            if not math.isfinite(score):
                raise ValueError(f"non-finite completion score for {row['pair_id']}")
            result[field] = score
        if budget:
            tokens = torch.tensor([prefix], device=device)
            output = model.generate(
                input_ids=tokens,
                attention_mask=torch.ones_like(tokens),
                do_sample=False,
                num_beams=1,
                max_new_tokens=budget,
                pad_token_id=tok.pad_token_id,
            )
            new_ids = output[0, len(prefix) :].tolist()
            text = tok.decode(new_ids, skip_special_tokens=True)
            eos = model.generation_config.eos_token_id
            stop_ids = eos if isinstance(eos, list) else [eos]
            truncated = len(new_ids) == budget and new_ids[-1] not in stop_ids
            result.update(
                text=text,
                generated_tokens=len(new_ids),
                truncated=truncated,
                exact=not truncated and text.strip() == row["chosen"].strip(),
            )
        scores.append(result)
    return scores


def outcome(value):
    return "tie" if value == 0 else ("win" if value > 0 else "loss")


def group_interval(groups):
    rng = random.Random(42)
    units = [(sum(values), len(values)) for values in groups.values()]
    samples = []
    for _ in range(1000):
        draw = rng.choices(units, k=len(units))
        sums, counts = zip(*draw)
        samples.append(sum(sums) / sum(counts))
    samples.sort()
    return [samples[24], samples[974]]


def summarize(rows):
    result = {"pairs": len(rows)}
    for key in ("base_margin", "policy_margin", "margin_change"):
        values = [r[key] for r in rows]
        result[key] = {
            k: sum(outcome(v) == k for v in values) for k in ("win", "tie", "loss")
        }
        result[key]["strict_win_rate"] = result[key]["win"] / len(rows)
    for key in ("loss", "margin_change", "chosen_change", "rejected_change"):
        result["mean_" + key] = statistics.mean(r[key] for r in rows)
    if "text" in rows[0]["policy"]:
        groups = defaultdict(list)
        for r in rows:
            groups[r["group_id"]].append(
                int(r["policy"]["exact"]) - int(r["base"]["exact"])
            )
        result["exact_match_change_ci95"] = group_interval(groups)
        for model in ("base", "policy"):
            result[model + "_generation"] = {
                key: statistics.mean(r[model][key] for r in rows)
                for key in ("exact", "generated_tokens", "truncated")
            }
    return result


def judge(opts):
    def indexed(path):
        items = {}
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            if entry["id"] in items:
                raise ValueError(f"duplicate judgment ID {entry['id']}")
            items[entry["id"]] = entry
        return items

    key = indexed(Path(opts["report"]) / "answer-key.jsonl")
    ratings = indexed(opts["ratings"])
    if not key or ratings.keys() != key.keys():
        raise ValueError("ratings must cover every blinded item exactly once")
    groups = defaultdict(list)
    outcomes = []
    for i, item in key.items():
        vote = ratings[i]["winner"]
        if vote not in ("a", "b", "tie"):
            raise ValueError("winner must be a, b or tie")
        points = 0.5 if vote == "tie" else float(vote == item["policy_side"])
        groups[item["group_id"]].append(points)
        outcomes.append(points)
    print(
        json.dumps(
            {
                "wins": outcomes.count(1),
                "ties": outcomes.count(0.5),
                "losses": outcomes.count(0),
                "score": statistics.mean(outcomes),
                "ci95": group_interval(groups),
            }
        )
    )


def evaluate(opts, base, tok, prefs):
    rows, device, budget = prefs.rows, opts["device"], opts["generate"]
    reference = policy = base.identity()
    initial = opts.get("reference")
    if opts["adapter"] and initial != "base":
        recorded = Path(opts["adapter"]) / "reference.json"
        if initial:
            reference = {"base": policy, "adapter_digest": adapter_digest(initial)}
        if recorded.exists() and reference.get("adapter_digest") != json.loads(
            recorded.read_text()
        ):
            raise ValueError(
                "pass --reference with the starting adapter directory or 'base'"
            )
    with publish_directory(opts["out"]) as stage:
        model = base.load(device, opts["nf4"])
        if initial and initial != "base":
            model = base.attach(model, initial)
        original = score_rows(model, tok, rows, device, budget)
        if opts["policy"] or (initial and initial != "base"):
            del model
            gc.collect()
        if opts["policy"]:
            tuned = Checkpoint(opts["policy"], trust=opts["trust_remote_code"])
            tokenizer = tuned.tokenizer()
            if (
                tuned.config.model_type != base.config.model_type
                or tokenizer.get_vocab() != tok.get_vocab()
                or tokenizer.special_tokens_map != tok.special_tokens_map
                or any(
                    encode(
                        r["original"],
                        tokenizer,
                        tuned.profile,
                        opts["raw"],
                        opts["max_length"],
                    )["pair_id"]
                    != r["pair_id"]
                    for r in rows
                )
            ):
                raise ValueError(
                    "full policy must match reference architecture and tokenization"
                )
            model = tuned.load(device)
            policy = tuned.identity()
        elif opts["adapter"]:
            if initial and initial != "base":
                model = base.load(device, opts["nf4"])
            model = base.attach(model, opts["adapter"])
            policy = {"base": policy, "adapter_digest": adapter_digest(opts["adapter"])}
        adapted = (
            score_rows(model, tok, rows, device, budget)
            if opts["adapter"] or opts["policy"]
            else original
        )
        results, blind, key = [], [], []
        rng = random.SystemRandom()
        for r, b, p in zip(rows, original, adapted):
            bm, pm = b["chosen"] - b["rejected"], p["chosen"] - p["rejected"]
            delta = pm - bm
            z = -opts["beta"] * delta
            item = {k: r[k] for k in ("pair_id", "prompt_id", "group_id", "source")}
            n = len(r["prompt_ids"]) + max(len(r["chosen_ids"]), len(r["rejected_ids"]))
            item.update(
                base=b,
                policy=p,
                prompt_tokens=len(r["prompt_ids"]),
                chosen_tokens=len(r["chosen_ids"]),
                rejected_tokens=len(r["rejected_ids"]),
                length_bucket="<=128"
                if n <= 128
                else ("129-512" if n <= 512 else ">512"),
                base_margin=bm,
                policy_margin=pm,
                margin_change=delta,
                relative_outcome=outcome(delta),
                policy_outcome=outcome(pm),
                chosen_change=p["chosen"] - b["chosen"],
                rejected_change=p["rejected"] - b["rejected"],
                loss=max(z, 0) + math.log1p(math.exp(-abs(z))),
            )
            results.append(item)
            if budget:
                flip = rng.choice((True, False))
                item_id = uuid4().hex
                blind.append(
                    {
                        "id": item_id,
                        "prompt": r["prompt"],
                        "a": (p if flip else b)["text"],
                        "b": (b if flip else p)["text"],
                    }
                )
                key.append(
                    {
                        "id": item_id,
                        "policy_side": "a" if flip else "b",
                        "group_id": r["group_id"],
                    }
                )
        summary = summarize(results)
        for field in ("source", "length_bucket"):
            groups = defaultdict(list)
            for row in results:
                groups[row[field]].append(row)
            summary["by_" + field] = {
                name: summarize(group) for name, group in groups.items()
            }
        summary.update(
            schema_version=1,
            reference=reference,
            policy=policy,
            data=prefs.fingerprint(),
            options=opts,
            ties="exact equality; strict win rates include ties in the denominator",
        )
        write_json(stage / "summary.json", summary)
        for name, items in (("pairs", results), ("blind", blind), ("answer-key", key)):
            if items:
                with (stage / (name + ".jsonl")).open("w", encoding="utf-8") as out:
                    for item in items:
                        print(json.dumps(item, allow_nan=False), file=out)
